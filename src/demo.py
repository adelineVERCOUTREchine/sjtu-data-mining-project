"""Lancer avec python -m streamlit run src/demo.py."""

from pathlib import Path

import streamlit as st

from ui_terms import expanded

if __name__ == "__main__":
    st.set_page_config(page_title="Anime recommendations", page_icon="🎬", layout="wide",
                       initial_sidebar_state="expanded")
    # Appliquer le style avant le chargement des bibliothèques et des modèles.
    st.html(Path(__file__).with_name("loading_screen.css"))
    st.html("""
    <style>
    .st-key-adviser_launcher {
        position: sticky;
        top: 0;
        z-index: 2;
        background: var(--secondary-background-color, inherit);
    }
    </style>
    """)

import numpy as np
import pandas as pd
import json

import config
import demo_methods
import mal_profile as mal
import ease_map
import anime_chat
from demo_maps import charger_carte, charger_modele, charger_series


@st.cache_resource
def callbacks():
    return mal.OAuthCallbacks()


@st.fragment(run_every=2)
def attendre_mal():
    state, verifier, url = st.session_state.mal_login
    try:
        reply = callbacks().take(state)
        if reply is None:
            st.link_button("Authorize on MyAnimeList ↗", url)
            st.caption("Keep this tab open. Your recommendations will appear here after authorization.")
            if st.button("Cancel sign-in"):
                callbacks().cancel(state)
                del st.session_state.mal_login
                st.rerun()
            return
        code, refused = reply
        if refused or not code:
            raise mal.ProfileError("Sign-in was cancelled. You can reconnect or import a list.")
        with st.spinner("Loading your anime list…"):
            st.session_state.mal_entries = mal.import_account(code, verifier)
    except mal.ProfileError as exc:
        st.session_state.mal_error = str(exc)
    del st.session_state.mal_login
    st.rerun()


def choisir_liste(catalogue):
    if "mal_error" in st.session_state:
        st.error(st.session_state.pop("mal_error"))
    if "mal_entries" not in st.session_state:
        if "mal_login" in st.session_state:
            attendre_mal()
            return [], [], {}
        st.link_button("Connect my MyAnimeList account", "https://myanimelist.net/panel.php?go=export",
                       type="primary", help="Download your anime list, then import the XML file here.")
        if config.MAL_CLIENT_ID:
            with st.form("mal_public"):
                pseudo = st.text_input("Or import a public list by username")
                envoyer = st.form_submit_button("Load public list")
            if envoyer and pseudo.strip():
                try:
                    with st.spinner("Loading public anime list…"):
                        st.session_state.mal_entries = mal.download_list(username=pseudo)
                    st.rerun()
                except mal.ProfileError as exc:
                    st.error(str(exc))
        fichier = st.file_uploader("Import a MyAnimeList anime export (.xml or .xml.gz)", type=["xml", "gz"])
        if fichier is not None:
            try:
                st.session_state.mal_entries = mal.read_export(fichier.getvalue())
                st.rerun()
            except mal.ProfileError as exc:
                st.error(str(exc))
        return [], [], {}
    entries = st.session_state.mal_entries
    selection, vues, preferences, seuil = mal.rated_series_profile(entries, catalogue)
    st.caption(f"{len(entries):,} list entries · {len(preferences):,} series used for your profile · "
               f"{len(vues):,} previously watched series excluded")
    if seuil is not None:
        st.caption(f"Recommendations use series rated at or above your personal cutoff "
                   f"(about {seuil:.1f}/10). Ratings are averaged across seasons; higher ratings carry more weight.")
    if st.button("Forget this list"):
        del st.session_state.mal_entries
        st.rerun()
    if not selection:
        st.info("No eligible titles in this catalogue. Try choosing favourites manually.")
    return selection, vues, preferences


@st.cache_resource
def moteur_recherche(fichier, modification):
    return anime_chat.SearchCatalogue(fichier)


@st.dialog("Anime Advisor", width="large")
def panneau_conseil(catalogue, poids, source, selection, exclusions, vus, preferences, profile, filters):
    history = st.session_state.setdefault("adviser_history", [])
    if not history:
        st.write("Find anime that fit your tastes and see why each one might appeal to you. "
                 "Tell me what you liked about a series or what you're in the mood for.")
        st.caption('Try asking: “I loved the mind games in Death Note. What’s a lesser-known thriller I can finish in 12 episodes or fewer?”')
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    session_key = ""
    if not anime_chat.settings()[1]:
        session_key = st.text_input("ArcBench API key", type="password", key="adviser_key",
                                    help="For this session. You can also set ARCBENCH_API_KEY in .env.")
    question = st.chat_input("What would you like to watch?", max_chars=8000,
                             disabled=not (session_key or anime_chat.settings()[1]))
    if not question:
        return
    with st.chat_message("user"):
        st.write(question)
    eligible = {int(catalogue.ids[i]) for g, i in catalogue.entrees.items() if g not in exclusions}
    groupes_vus = {catalogue.groupe(ident) for ident in vus}
    inedits = {int(catalogue.ids[i]) for g, i in catalogue.entrees.items() if g not in groupes_vus}
    ranks = {}
    with st.spinner("Finding titles for your request…"):
        for name in demo_methods.available_methods():
            if not selection:
                break
            matrix = poids
            if name != "EASE":
                bundle = charger_carte(name, poids, catalogue, config.MODELS_DIR / "ease_demo.npz",
                                       config.CONTENT_DIR / "series.csv", source)
                if bundle is None:
                    continue
                matrix = bundle[0]
            matches = catalogue.recommander(matrix, selection, exclusions, limite=len(catalogue.entrees),
                                            preferences=preferences)
            ranks[name] = {int(catalogue.ids[i]): rank for rank, (i, _) in enumerate(matches, 1)}
        results = pd.read_csv(config.RESULTS_DIR / "recommandation" / "resultats.csv")
        metrics = {}
        for _, row in results[results.split == "val"].iterrows():
            if str(json.loads(row.params).get("donnees")) == str(source):
                name = demo_methods.RUN_LABELS.get(row.methode.removesuffix(" (kaggle)"))
                if name:
                    metrics[name] = round(row["ndcg@10"], 3)
        try:
            answer = anime_chat.advise(moteur_recherche(config.ANIME_CSV, config.ANIME_CSV.stat().st_mtime_ns),
                                       eligible, ranks, profile, filters, metrics, history, question, session_key,
                                       fallback_pool=inedits, rewatch_pool={int(catalogue.ids[i]) for i in catalogue.entrees.values()})
        except anime_chat.ChatError as exc:
            st.error(str(exc))
            return
    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    with st.chat_message("assistant"):
        st.markdown(answer)


def afficher():
    if "code" in st.query_params or "error" in st.query_params:
        accepted = callbacks().receive(st.query_params.get("state", ""), st.query_params.get("code", ""),
                                       st.query_params.get("error", ""))
        st.query_params.clear()
        if accepted:
            st.info("Return to the original recommendations tab. You can close this tab.")
        else:
            st.error("This sign-in request expired or was already used. Reconnect in the original tab.")
        return
    titres_pages = ["More Like My Favourites", "MyAnimeList Recommendations", "Results", "Credits"]
    onglet_favoris, onglet_mal, resultats, credits = st.tabs(titres_pages, key="recommendation_page", on_change="rerun")
    page = st.session_state.recommendation_page
    precedente = st.session_state.get("last_sidebar_page")
    st.session_state.last_sidebar_page = page
    if resultats.open or credits.open:
        def ouvrir_conseiller():
            st.session_state.recommendation_page = st.session_state.get("previous_recommendation_page", titres_pages[0])
            st.session_state.open_adviser = True
        if credits.open:
            from credits_page import afficher as afficher_credits
            with credits:
                afficher_credits()
        else:
            import results_page
            with st.sidebar.container(key="adviser_launcher"):
                st.button("Anime Advisor", key="results_adviser", type="primary", on_click=ouvrir_conseiller)
            if precedente != page:
                regler_barre_laterale(replier=True)
            with resultats:
                results_page.afficher()
        return
    depuis_mal = onglet_mal.open
    st.session_state.previous_recommendation_page = titres_pages[int(depuis_mal)]
    with onglet_mal if depuis_mal else onglet_favoris:
        st.title(titres_pages[1] if depuis_mal else titres_pages[0])
        afficher_recommandations(depuis_mal)
    if precedente in ("Results", "Credits"):
        regler_barre_laterale(replier=False)


def regler_barre_laterale(replier):
    # Apply the transition after the destination's sidebar has mounted.
    st.html(f"""<script>(() => {{
        const collapsed = {str(replier).lower()};
        const deadline = performance.now() + 2000;
        function syncSidebar() {{
            const sidebar = document.querySelector('[data-testid="stSidebar"]');
            if (sidebar && sidebar.dataset.collapsed === String(collapsed)) return;
            const selector = collapsed ? '[data-testid="stSidebarCollapseButton"] button'
                                       : '[data-testid="stExpandSidebarButton"]';
            const button = document.querySelector(selector);
            if (sidebar && button) button.click();
            else if (performance.now() < deadline) requestAnimationFrame(syncSidebar);
        }}
        requestAnimationFrame(syncSidebar);
    }})();</script>""", unsafe_allow_javascript=True)


def afficher_recommandations(depuis_mal):
    from demo_catalogue import charger_audiences, charger_notes

    chemin = config.MODELS_DIR / "ease_demo.npz"
    if not chemin.is_file():
        st.error("The local model is missing. Follow the model export instructions in the README.")
        st.stop()
    poids, ids, titres, source = charger_modele(chemin, chemin.stat().st_mtime_ns)
    fichier_series = config.CONTENT_DIR / "series.csv"
    catalogue = charger_series(ids, fichier_series, fichier_series.stat().st_mtime_ns)
    st.caption(f"MyAnimeList {source} · {len(catalogue.entrees):,} series and standalone titles")
    doublons = pd.Index(titres).duplicated(keep=False)
    etiquettes = [f"{titre} (MAL {ident})" if double else titre
                  for titre, ident, double in zip(titres, ids, doublons)]
    if depuis_mal:
        selection, exclus, preferences = choisir_liste(catalogue)
    else:
        if "favourite_selection" not in st.session_state:
            st.session_state.favourite_selection = st.session_state.get("saved_favourites", [])
        selection = st.multiselect("Choose up to three series or standalone anime you enjoyed",
                                   sorted(catalogue.entrees.values(), key=lambda i: etiquettes[i].casefold()),
                                   format_func=etiquettes.__getitem__, max_selections=3,
                                   key="favourite_selection", placeholder="Search for a title")
        st.session_state.saved_favourites = selection
        exclus = ids[selection]
        preferences = None
        if not selection:
            st.info("Choose your first title to see ten recommendations.")
    audiences = charger_audiences(catalogue, tuple(catalogue.entrees), fichier_series.stat().st_mtime_ns,
                                  config.ANIME_CSV.stat().st_mtime_ns)
    with st.sidebar.container(key="adviser_launcher"):
        ouvrir_chat = st.button("Anime Advisor", type="primary")
    ouvrir_chat = st.session_state.pop("open_adviser", False) or ouvrir_chat
    st.sidebar.header("Recommendation settings")
    reglages = st.session_state.setdefault("recommendation_settings", {})
    originalite = st.sidebar.slider(
        "Originality · popular series to exclude", 0, 95, value=reglages.get("originality", 25) if audiences else 0,
        step=5, format="%d%%", disabled=not audiences, key="originality")
    st.sidebar.caption("Popularity is the MAL member count of a series’ most-followed entry. "
                       "At 0%, popularity has no effect. At 75%, methods choose from roughly "
                       "the least popular quarter of series with a known audience.")
    exclusions_classement = set(exclus)
    if originalite and audiences:
        plafond = np.percentile(list(audiences.values()), 100 - originalite)
        exclusions_classement.update(g for g in catalogue.entrees
                                     if g not in audiences or audiences[g] > plafond)
        st.sidebar.caption(f"At {originalite}%, series with up to {int(plafond):,} MAL members qualify.")
    notes = charger_notes(config.ANIME_CSV, config.ANIME_CSV.stat().st_mtime_ns)
    note_min = st.sidebar.slider(
        "Minimum community rating", 0.0, 10.0, reglages.get("min_rating", 0.0), step=0.1, format="%.1f / 10", key="min_rating",
        help="Uses the community score of the entry shown in the results. "
             "At 0 the filter is off. Above 0, unrated entries are excluded.")
    if note_min:
        exclusions_classement.update(g for g, i in catalogue.entrees.items()
                                     if notes.get(ids[i], 0) < note_min)
    st.subheader("Compare recommendation maps")
    disponibles = demo_methods.available_methods()
    if depuis_mal:
        st.write("Each method starts from series in your MAL list. When ratings are available, "
                 "series that meet your personal cutoff contribute, and higher ratings carry more weight.")
    else:
        st.write("Each method starts from the favourites you choose. Each favourite has equal weight, "
                 "but the methods look for different connections.")
    par_defaut = ["EASE", "Hybrid Ranker"] if "Hybrid Ranker" in disponibles else disponibles[:2]
    par_defaut = [nom for nom in reglages.get("methods_displayed", par_defaut) if nom in disponibles]
    choix = st.sidebar.multiselect("Methods to display", disponibles, default=par_defaut, max_selections=2,
                                   key="methods_displayed")
    reglages.update(originality=originalite, min_rating=note_min, methods_displayed=choix)
    entries = st.session_state.get("mal_entries", {}) if depuis_mal else {}
    identite = (depuis_mal, tuple(selection), tuple(sorted(entries.items())))
    if identite != st.session_state.get("adviser_profile"):
        st.session_state.adviser_profile = identite
        st.session_state.adviser_history = []
    if ouvrir_chat:
        profile = {"profile_size": len(entries) or len(selection),
                   "favourites": [etiquettes[i] for i in selection[:30]]}
        if entries:
            ratings = []
            for ident, (status, score) in entries.items():
                groupe = catalogue.groupe(ident)
                if groupe in catalogue.entrees and status in mal.WATCHED:
                    ratings.append((score, etiquettes[catalogue.entrees[groupe]], status))
            rated = sorted(set(r for r in ratings if r[0]))
            profile["highest_ratings"] = rated[-15:][::-1]
            profile["lowest_ratings"] = rated[:15]
            profile["dropped"] = sorted({title for _, title, status in ratings if status == "dropped"})[:20]
        panneau_conseil(catalogue, poids, source, selection, exclusions_classement, exclus, preferences,
                        profile, {"originality_percent": originalite, "minimum_community_rating": note_min,
                                  "displayed_methods_left_to_right": choix})
    if not choix:
        st.info("Choose one or two methods to explore their maps.")
        return
    st.caption("Blue diamonds mark your history or favourites. Numbered orange circles mark each "
               "method’s own top picks. Hover for titles and scroll to zoom. Compare the neighbours "
               "around a series. Nearby points show similar series for that method. The numbers give "
               "the recommendation order calculated before the map is drawn.")
    fond = st.checkbox("Show the rest of the catalogue", value=reglages.get("catalogue_background", True),
                       key="catalogue_background")
    reglages["catalogue_background"] = fond
    classements = []
    for nom, colonne in zip(choix, st.columns(len(choix))):
        with colonne:
            st.subheader(expanded(nom))
            modele = charger_carte(nom, poids, catalogue, chemin, fichier_series, source)
            if modele is None:
                st.warning("This map uses another catalogue. Rebuild it with scripts/prepare_comparison_maps.py.")
                continue
            matrice, groupes, coords = modele
            recommandations = catalogue.recommander(matrice, selection, exclusions_classement,
                                                     preferences=preferences) if selection else []
            points = ease_map.donnees_carte(catalogue, groupes, coords, etiquettes, exclus, recommandations)
            raison_label = demo_methods.contribution_label(nom)
            st.altair_chart(ease_map.graphique(points, fond, raison_label), theme=None, key=f"map_{nom}")
            st.write(demo_methods.DESCRIPTIONS[nom])
            if recommandations:
                meilleurs, raisons = zip(*recommandations)
                classements.append(set(meilleurs))
                tableau = pd.DataFrame({"Rank": range(1, len(meilleurs) + 1),
                                        "Recommended anime": [etiquettes[i] for i in meilleurs],
                                        "MAL members": [audiences.get(catalogue.series[i]) for i in meilleurs],
                                        "Community rating / 10": [notes.get(ids[i]) for i in meilleurs],
                                        raison_label: [etiquettes[i] for i in raisons]})
                st.dataframe(tableau, hide_index=True)
            elif selection:
                st.info("No unseen series matched these settings. Try lowering the minimum rating or originality."
                        if originalite or note_min else "No unseen series received a positive score for this profile.")
    if len(classements) == 2:
        commun = len(classements[0] & classements[1])
        st.caption(f"Shared recommendations: {commun} of {len(classements[0])}.")


if __name__ == "__main__":
    afficher()
else:
    from starlette.middleware import Middleware
    from loading_screen import LoadingScreen

    app = st.App(__file__, middleware=[Middleware(LoadingScreen)])
