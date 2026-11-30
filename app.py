"""
Tableau de bord de prévision du rendement et du cours de l'action Sonatel (BRVM).

Mémoire de Master 2 Data Science et IA (ISI) – Djelia Ndiaye.
Ce tableau de bord est le module 6 (« Présentation », fonctionnalité F5) du système data science.
Il lit les fichiers produits par le notebook Colab et calcule la prévision de la prochaine séance.

Lancer :  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from scipy import stats

# ----------------------------------------------------------------------------- réglages
DOSSIER = Path(__file__).parent / "donnees"
BLEU, ORANGE, VERT, ROUGE, GRIS = "#1F3864", "#E07B39", "#2E8B57", "#C0392B", "#6B7280"
REGLAGE_XGB = {"max_depth": 2, "n_estimators": 100, "learning_rate": 0.03}   # retenu sur la validation (chapitre 3)
VARIABLES = [f"r_lag{k}" for k in range(5)] + ["moy5", "moy20", "ect5", "ect20", "log_montant", "div_demain"]
NIVEAU, FENETRE = 0.90, 250
NOMS = {
    "M0 Naïf": "Naïf : demain = aujourd’hui",
    "M1 ARIMA": "Statistique : ARIMA(3,0,3)",
    "M2 XGBoost": "Machine learning : XGBoost",
    "M3 LSTM": "Machine learning : réseau LSTM",
    "M4 ARIMA+XGBoost (séquentiel)": "Hybride séquentiel : ARIMA corrigé par XGBoost",
    "M5 ARIMA+LSTM (séquentiel)": "Hybride séquentiel : ARIMA corrigé par le LSTM",
    "M6 Moyenne pondérée (parallèle)": "Hybride parallèle : moyenne pondérée",
    "M7 Empilement": "Hybride par empilement : régression ridge",
}

st.set_page_config(page_title="Prévision Sonatel – BRVM", page_icon="📈", layout="wide")
st.markdown(f"""
<style>
h1, h2, h3 {{ color: {BLEU}; }}
div[data-testid="stMetricValue"] {{ color: {BLEU}; }}
.boite {{ background:#F3F6F9; border-left: 5px solid {ORANGE}; padding: 0.8rem 1rem; border-radius: 6px; margin: 0.4rem 0 1rem 0; }}
.boite-bleue {{ background:{BLEU}; color:white; padding: 0.9rem 1.1rem; border-radius: 8px; margin-bottom: 1rem; }}
.petit {{ color:{GRIS}; font-size: 0.85rem; }}
</style>""", unsafe_allow_html=True)


def boite(texte, bleue=False):
    st.markdown(f'<div class="{"boite-bleue" if bleue else "boite"}">{texte}</div>', unsafe_allow_html=True)


def fcfa(x):
    return f"{x:,.0f} FCFA".replace(",", " ")


def pct(x, d=2):
    return f"{x:+.{d}f} %".replace(".", ",")


# ----------------------------------------------------------------------------- données
@st.cache_data
def charger(serie_televersee=None):
    if serie_televersee is not None:
        serie = pd.read_csv(serie_televersee, parse_dates=["date"]).set_index("date")
    else:
        serie = pd.read_csv(DOSSIER / "serie_sonatel_corrigee.csv", parse_dates=["date"]).set_index("date")
    prev = pd.read_csv(DOSSIER / "previsions_test.csv", parse_dates=["date_cible"])
    prev["vrai"] = prev["cours_vrai"] / prev["cours_t"] - 1
    prev["pred"] = prev["cours_prevu"] / prev["cours_t"] - 1
    res = pd.read_csv(DOSSIER / "resultats_test.csv", index_col=0)
    trim = pd.read_csv(DOSSIER / "resultats_trimestres.csv", index_col=0)
    agit = pd.read_csv(DOSSIER / "resultats_calme_agite.csv", index_col=0)
    journal = pd.read_csv(DOSSIER / "journal_des_corrections.csv")
    return serie, prev, res, trim, agit, journal


def variables(serie):
    """Les variables connues le soir de chaque séance (mêmes règles que le notebook, étape 4)."""
    df = pd.DataFrame(index=serie.index)
    for k in range(5):
        df[f"r_lag{k}"] = serie["r"].shift(k)
    df["moy5"], df["moy20"] = serie["r"].rolling(5).mean(), serie["r"].rolling(20).mean()
    df["ect5"], df["ect20"] = serie["r"].rolling(5).std(), serie["r"].rolling(20).std()
    df["log_montant"] = np.log1p(serie["volume_fcfa"])
    df["div_demain"] = serie["dividende"].shift(-1)
    df["y"] = serie["r"].shift(-1)
    return df


@st.cache_data
def prevoir_prochaine_seance(serie, dividende_annonce, erreurs_passees):
    """Ré-entraîne XGBoost (M2) sur toutes les séances et prévoit la séance qui suit la dernière donnée."""
    df = variables(serie)
    apprentissage = df.dropna()
    X, y = apprentissage[VARIABLES].values, apprentissage["y"].values
    coupe = int(len(X) * 0.9)
    m = xgb.XGBRegressor(**REGLAGE_XGB, subsample=0.8, objective="reg:squarederror",
                         random_state=42, n_jobs=2, early_stopping_rounds=20)
    m.fit(X[:coupe], y[:coupe], eval_set=[(X[coupe:], y[coupe:])], verbose=False)
    x = df[VARIABLES].iloc[[-1]].copy()
    x["div_demain"] = 1.0 if dividende_annonce else 0.0
    r = float(m.predict(x.values)[0])
    e = np.asarray(erreurs_passees)[-FENETRE:]
    q = (1 - NIVEAU) / 2
    return r, r + np.quantile(e, q), r + np.quantile(e, 1 - q)


def test_dm(e1, e2, perte="abs"):
    """Diebold-Mariano à horizon 1, avec la correction de Harvey et al. (1997)."""
    d = (np.abs(e1) - np.abs(e2)) if perte == "abs" else (e1 ** 2 - e2 ** 2)
    n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return 2 * stats.t.sf(abs(s), df=n - 1)


# ----------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown(f"<h2 style='margin-bottom:0'>📈 Sonatel · BRVM</h2>", unsafe_allow_html=True)
    st.caption("Prévision du rendement et du cours de l’action Sonatel (SNTS)")
    page = st.radio("Je suis…", ["🏠 Accueil", "💼 Actionnaire", "🏛️ Analyste de la BRVM",
                                 "📊 Analyste financier", "🔬 Chercheur"], label_visibility="visible")
    st.divider()
    with st.expander("Mettre à jour les données"):
        st.caption("Téléversez la série corrigée produite par le notebook Colab "
                   "(services/analyste_brvm_serie_corrigee.csv) pour recalculer la prévision.")
        fichier = st.file_uploader("Série corrigée (CSV)", type="csv")
    st.divider()
    st.caption("Mémoire de Master 2 Data Science et IA – ISI · Djelia Ndiaye")
    st.caption("Cette application n’est pas un conseil d’achat ou de vente.")

serie, PREV, RES, TRIM, AGIT, JOURNAL = charger(fichier)
MODELES = list(RES.index)
DEBUT_TEST, FIN_TEST = PREV["date_cible"].min(), PREV["date_cible"].max()
derniere_date, dernier_cours = serie.index[-1], float(serie["cloture"].iloc[-1])


def previsions(nom):
    return PREV[PREV["modele"] == nom].set_index("date_cible")


# ============================================================================= ACCUEIL
if page.startswith("🏠"):
    st.title("Prévoir le rendement et le cours de l’action Sonatel")
    st.markdown("**Conception et évaluation d’approches hybrides combinant modèles statistiques et machine "
                "learning pour une prédiction robuste du rendement et du cours de l’action Sonatel à la BRVM**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Capitalisation BRVM, Mds FCFA (6/11/2026)", "20 421")
    c2.metric("Sociétés cotées (8 pays de l’UEMOA)", "47")
    c3.metric("Sonatel, Mds FCFA (≈ 19,6 % du marché)", "≈ 4 000")
    c4.metric(f"Dernier cours Sonatel ({derniere_date:%d/%m/%Y})", fcfa(dernier_cours))

    st.subheader("Le problème, en clair")
    boite("Après chaque séance, les actionnaires, les SGI, les analystes et les chercheurs veulent savoir ce que "
          "pourrait valoir l’action Sonatel <b>à la séance suivante</b>, et <b>avec quelle marge d’erreur</b>. "
          "Aujourd’hui, la BRVM ne publie pas de prévisions : les SGI donnent un cours cible à plusieurs mois, "
          "les investisseurs lisent des graphiques et les chercheurs utilisent des modèles statistiques. "
          "Chacun obtient <b>un seul chiffre, sans marge d’erreur</b>.")

    st.subheader("Ce que l’application apporte à chaque acteur")
    a, b, c, d = st.columns(4)
    with a:
        st.markdown("#### 💼 Actionnaire")
        st.write("Le cours prévu pour la prochaine séance, le sens (hausse ou baisse) et une fourchette à 90 %.")
    with b:
        st.markdown("#### 🏛️ Analyste de la BRVM")
        st.write("La série corrigée et documentée, ses graphiques et le journal des corrections.")
    with c:
        st.markdown("#### 📊 Analyste financier")
        st.write("Les 8 modèles comparés au même endroit, avec la même règle.")
    with d:
        st.markdown("#### 🔬 Chercheur")
        st.write("La méthode, les tests statistiques et toutes les données à télécharger.")

    st.subheader("Comment fonctionne le système")
    st.markdown(
        "1. **Données** publiques de la BRVM (dépôt GitHub *blakro/brvm*) · "
        "2. **Préparation** : jours recopiés retirés, fractionnement corrigé, dividendes signalés · "
        "3. **Exploration** · 4. **Huit modèles** : naïf, ARIMA, XGBoost, LSTM et quatre hybrides · "
        "5. **Fourchette à 90 %** à partir des 250 dernières erreurs · "
        "6. **Évaluation pas à pas** sur 459 séances de test (janvier 2025 – novembre 2026) · "
        "7. **Publication** de la prévision.")
    boite("<b>Ce qu’il faut savoir :</b> sur le test, aucun modèle ne bat nettement le modèle naïf "
          "(« demain = aujourd’hui ») : à l’échelle d’une séance, le cours de Sonatel se comporte presque comme une "
          "marche aléatoire. L’application donne donc surtout une <b>marge d’erreur réaliste</b>, pas une certitude.")

# ============================================================================= ACTIONNAIRE
elif page.startswith("💼"):
    st.title("💼 Ma prévision pour la prochaine séance")
    st.caption("Fonctionnalités F4 et F5 · Modèle publié : XGBoost (M2), le modèle seul qui s’est le moins trompé sur le test, hors naïf.")

    dividende = st.toggle("Un dividende est annoncé pour la prochaine séance", value=False,
                          help="Le jour du détachement, le cours baisse en général d’environ le montant versé.")
    err_m2 = previsions("M2 XGBoost").eval("vrai - pred").values
    with st.spinner("Le modèle se ré-entraîne sur toutes les séances…"):
        r, r_bas, r_haut = prevoir_prochaine_seance(serie, dividende, err_m2)
    cours_prevu = dernier_cours * (1 + r)
    bas, haut = dernier_cours * (1 + r_bas), dernier_cours * (1 + r_haut)
    sens = "hausse" if r > 0 else ("baisse" if r < 0 else "stable")

    boite(f"Après la séance du <b>{derniere_date:%d/%m/%Y}</b>, le système prévoit un cours de "
          f"<b>{fcfa(cours_prevu)}</b> pour la prochaine séance, avec 90 % de chances (en principe) qu’il soit "
          f"entre <b>{fcfa(bas)}</b> et <b>{fcfa(haut)}</b>.", bleue=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Dernier cours ({derniere_date:%d/%m/%Y})", fcfa(dernier_cours))
    c2.metric("Rendement prévu", pct(r * 100), sens, delta_color="normal" if r else "off")
    c3.metric("Cours prévu", fcfa(cours_prevu), f"{cours_prevu - dernier_cours:+.0f} FCFA")
    c4.metric("Fourchette à 90 % (FCFA)", f"{bas:,.0f} – {haut:,.0f}".replace(",", " "))

    st.subheader("Comment lire ce résultat")
    st.markdown(
        f"- **Cours prévu** = dernier cours × (1 + rendement prévu) = {fcfa(dernier_cours)} × (1 {pct(r * 100)}) "
        f"≈ **{fcfa(cours_prevu)}**.\n"
        f"- **La fourchette** vient des erreurs que le modèle a faites sur les 250 dernières séances du test. "
        f"Attention : sur le test, elle a contenu le vrai cours dans environ "
        f"**{RES.loc['M2 XGBoost', 'Couverture 90 % (%)']:.0f} %** des cas, un peu moins que les 90 % annoncés.\n"
        f"- **Le modèle naïf** dirait simplement {fcfa(dernier_cours)}. L’écart avec la prévision est faible : "
        "c’est normal, la part prévisible d’une séance est petite.")

    st.subheader("Les 60 dernières séances du test : prévu, réel et fourchette")
    t = previsions("M2 XGBoost").iloc[-60:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(t.index) + list(t.index[::-1]), y=list(t["cours_haut"]) + list(t["cours_bas"][::-1]),
                             fill="toself", fillcolor="rgba(224,123,57,0.18)", line=dict(width=0), name="fourchette à 90 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.index, y=t["cours_vrai"], name="cours réel", line=dict(color="black", width=2)))
    fig.add_trace(go.Scatter(x=t.index, y=t["cours_prevu"], name="cours prévu", line=dict(color=BLEU, dash="dash")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="FCFA",
                      legend=dict(orientation="h", y=1.08), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#E5E7EB")
    st.plotly_chart(fig, width="stretch")
    dedans = ((t["cours_vrai"] >= t["cours_bas"]) & (t["cours_vrai"] <= t["cours_haut"])).mean() * 100
    st.caption(f"Sur ces 60 séances, le vrai cours est resté dans la fourchette {dedans:.0f} % du temps.")

    fiche = (f"FICHE DE PRÉVISION – SONATEL (SNTS)\nAprès la séance du {derniere_date:%d/%m/%Y}\n"
             f"Dernier cours connu : {dernier_cours:.0f} FCFA\nRendement prévu : {r * 100:+.2f} %\n"
             f"Cours prévu : {cours_prevu:.0f} FCFA\nFourchette à 90 % : {bas:.0f} – {haut:.0f} FCFA\n"
             f"Modèle : XGBoost (M2)\nCette prévision n'est pas un conseil d'achat ou de vente.\n")
    st.download_button("📄 Télécharger ma fiche de prévision", fiche, "fiche_prevision_sonatel.txt")
    st.warning("Cette prévision est une aide à la décision. Ce n’est pas un conseil d’achat ou de vente.")

# ============================================================================= ANALYSTE BRVM
elif page.startswith("🏛️"):
    st.title("🏛️ La série Sonatel, corrigée et documentée")
    st.caption("Fonctionnalités F1 et F2 · Modules 1 (préparation) et 2 (exploration)")

    r = serie["r"] * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Rendements calculés ({serie.index[0]:%Y}-{derniere_date:%Y})", f"{len(serie):,}".replace(",", " "))
    c2.metric("Rendement moyen", pct(r.mean(), 3))
    c3.metric("Écart-type du rendement", f"{r.std():.2f} %".replace(".", ","))
    c4.metric("Valeur échangée (médiane)", f"{serie['volume_fcfa'].median() / 1e6:,.0f} M FCFA".replace(",", " "))

    debut, fin = st.select_slider("Période affichée", options=list(serie.index.year.unique()),
                                  value=(serie.index.year.min(), serie.index.year.max()))
    s = serie[(serie.index.year >= debut) & (serie.index.year <= fin)]
    onglet1, onglet2, onglet3 = st.tabs(["Cours ajusté", "Rendements", "Journal des corrections"])
    with onglet1:
        fig = go.Figure(go.Scatter(x=s.index, y=s["cloture"], line=dict(color=BLEU), name="cours"))
        d = s[s["dividende"] == 1]
        fig.add_trace(go.Scatter(x=d.index, y=d["cloture"], mode="markers", marker=dict(color=ORANGE, size=10, symbol="triangle-down"),
                                 name="jour de dividende"))
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="FCFA (base actuelle)",
                          plot_bgcolor="white", legend=dict(orientation="h", y=1.08))
        fig.update_yaxes(gridcolor="#E5E7EB")
        st.plotly_chart(fig, width="stretch")
        st.caption("Les cours d’avant le 26/10/2026 sont divisés par 10 pour tenir compte du fractionnement (1 pour 10).")
    with onglet2:
        fig = go.Figure(go.Bar(x=s.index, y=s["r"] * 100, marker_color=np.where(s["r"] >= 0, VERT, ROUGE), name="rendement"))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="rendement (%)", plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        h, b_, z = (s["r"] > 0).mean() * 100, (s["r"] < 0).mean() * 100, (s["r"] == 0).mean() * 100
        st.markdown(f"Hausses : **{h:.1f} %** des séances · baisses : **{b_:.1f} %** · sans changement : **{z:.1f} %**".replace(".", ","))
        pires = s.nsmallest(5, "r")[["cloture", "r", "dividende"]].copy()
        pires["r"] = (pires["r"] * 100).round(2)
        pires.columns = ["Cours (FCFA)", "Rendement (%)", "Jour de dividende (1 = oui)"]
        st.markdown("**Les 5 plus fortes baisses de la période**")
        st.dataframe(pires, width="stretch")
    with onglet3:
        st.dataframe(JOURNAL, width="stretch", hide_index=True)
    st.download_button("⬇️ Télécharger la série corrigée (CSV)", serie[["cloture", "volume_titres", "volume_fcfa", "dividende", "r"]].to_csv(),
                       "serie_sonatel_corrigee.csv", "text/csv")

# ============================================================================= ANALYSTE FINANCIER
elif page.startswith("📊"):
    st.title("📊 Les 8 modèles comparés avec la même règle")
    st.caption(f"Fonctionnalités F6, F7 et F8 · Test final : {len(previsions('M0 Naïf'))} séances, "
               f"du {DEBUT_TEST:%d/%m/%Y} au {FIN_TEST:%d/%m/%Y}, prévues pas à pas sans jamais regarder l’avenir.")

    tab = RES.copy()
    tab.insert(0, "Famille", [NOMS[n].split(" :")[0] for n in tab.index])
    st.dataframe(tab.style.format(lambda v: "–" if pd.isna(v) else f"{v:.3f}", subset=list(RES.columns))
                 .highlight_min(subset=["MAE (%)", "RMSE (%)", "MASE"], color="#FCE7D6"),
                 width="stretch")
    st.caption("En orange : la plus petite erreur de chaque colonne. MASE < 1 voudrait dire « meilleur que le naïf ».")

    c1, c2 = st.columns(2)
    with c1:
        mesure = st.radio("Erreur affichée", ["MAE (%)", "RMSE (%)"], horizontal=True)
        v = RES[mesure].sort_values()
        fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h",
                               marker_color=[ORANGE if n == "M0 Naïf" else BLEU for n in v.index],
                               text=[f"{x:.3f}" for x in v.values], textposition="outside"))
        fig.update_layout(height=360, margin=dict(l=10, r=40, t=10, b=10), xaxis=dict(range=[v.min() * 0.97, v.max() * 1.01]),
                          yaxis=dict(autorange="reversed"), plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        st.caption("L’axe ne commence pas à zéro : les écarts réels sont très petits.")
    with c2:
        st.markdown("**Erreur moyenne (MAE, %) trimestre par trimestre**")
        choix = st.multiselect("Modèles", MODELES, default=["M0 Naïf", "M2 XGBoost", "M6 Moyenne pondérée (parallèle)"])
        cols = [c for c in TRIM.columns if c != "Écart-type"]
        fig = go.Figure([go.Scatter(x=cols, y=TRIM.loc[n, cols], name=n, mode="lines+markers") for n in choix])
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Périodes calmes et périodes agitées")
    st.dataframe(AGIT.style.format(precision=3), width="stretch")

    st.subheader("Regarder un modèle de près")
    nom = st.selectbox("Modèle", MODELES, index=MODELES.index("M6 Moyenne pondérée (parallèle)"), format_func=lambda n: f"{n} – {NOMS.get(n, '')}")
    t = previsions(nom)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.index, y=t["cours_vrai"], name="cours réel", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=t.index, y=t["cours_prevu"], name="cours prévu", line=dict(color=BLEU, dash="dot")))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="FCFA", plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.caption("Les deux courbes se superposent presque : prévoir le cours semble facile, parce que demain ressemble à aujourd’hui. "
               "C’est pourquoi le mémoire juge les modèles sur le rendement.")

# ============================================================================= CHERCHEUR
else:
    st.title("🔬 Méthode, tests et reproductibilité")
    st.caption("Fonctionnalités F9 et F10")

    st.subheader("La méthode en bref")
    st.markdown(
        "- **Découpage dans l’ordre du temps** : entraînement 2015-2022 · validation 2023-2024 · test du 02/01/2025 au 06/11/2026.\n"
        "- **Évaluation pas à pas (walk-forward)** : les modèles sont ré-estimés toutes les 20 séances, sur le seul passé.\n"
        "- **Cible** : le rendement de la séance suivante ; cours prévu = dernier cours × (1 + rendement prévu).\n"
        "- **Fourchette à 90 %** : quantiles 5 % et 95 % des 250 dernières erreurs du modèle.\n"
        "- **Règle de décision fixée à l’avance** : H1 vérifiée si un hybride bat le meilleur modèle seul sur la MAE et la RMSE ; "
        "H2 si le meilleur hybride est plus stable et gagne au moins 5 trimestres sur 8.")

    st.subheader("Les écarts sont-ils réels ? Test de Diebold-Mariano")
    ref = st.radio("Comparer chaque modèle avec", ["M0 Naïf", "M2 XGBoost"], horizontal=True)
    e_ref = previsions(ref).eval("vrai - pred").values
    lignes = []
    for n in MODELES:
        if n == ref:
            continue
        e = previsions(n).eval("vrai - pred").values
        lignes.append({"Modèle": n, "p-value (MAE)": test_dm(e, e_ref, "abs"), "p-value (RMSE)": test_dm(e, e_ref, "carre"),
                       "Erreur absolue moyenne plus grande que la référence ?": "oui" if np.abs(e).mean() > np.abs(e_ref).mean() else "non"})
    dm = pd.DataFrame(lignes).set_index("Modèle")
    st.dataframe(dm.style.format({"p-value (MAE)": "{:.3f}", "p-value (RMSE)": "{:.3f}"})
                 .map(lambda v: "background-color:#FCE7D6" if isinstance(v, float) and v < 0.05 else "",
                      subset=["p-value (MAE)", "p-value (RMSE)"]), width="stretch")
    st.caption("Une p-value < 0,05 (en orange) indique un écart significatif. Test à horizon 1 avec la correction de Harvey et al. (1997).")

    st.subheader("Les réponses aux hypothèses")
    c1, c2 = st.columns(2)
    c1.info("**H1 – Précision : partiellement vérifiée.** Les hybrides font mieux que le meilleur modèle seul sur la RMSE, "
            "pas sur la MAE. Aucun modèle ne bat le naïf sur la MAE.")
    c2.info("**H2 – Robustesse : non vérifiée.** Le meilleur hybride n’est pas plus stable d’un trimestre à l’autre "
            "que le meilleur modèle seul.")

    st.subheader("Toutes les données")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Prévisions des 8 modèles", PREV.to_csv(index=False), "previsions_test.csv", "text/csv")
    c2.download_button("⬇️ Tableau des résultats", RES.to_csv(), "resultats_test.csv", "text/csv")
    c3.download_button("⬇️ Résultats par trimestre", TRIM.to_csv(), "resultats_trimestres.csv", "text/csv")
    st.markdown('<p class="petit">Données : dépôt public github.com/blakro/brvm (licence MIT), version du 13/11/2026 '
                '(commit 3e60b93). Graine aléatoire : 42. Code complet : notebook « Systeme_data_science_Sonatel_Colab.ipynb ».</p>',
                unsafe_allow_html=True)
