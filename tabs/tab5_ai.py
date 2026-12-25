"""Onglet IA : predire le nombre de medailles d'un pays (modele du Registry W&B / models/best_model.joblib).

Affiche : medailles predites + intervalle 10-90 %, score de confiance, explication (importance globale
et contribution de chaque entree), valeur reelle si on choisit un vrai pays. Chaque prediction est suivie dans W&B.
"""
import os
import time

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

import monitoring
from data_loader import CF

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best_model.joblib")
BUNDLE = joblib.load(MODEL_PATH)
MODEL, FEATS = BUNDLE["model"], BUNDLE["features"]
LO_LOG, HI_LOG = BUNDLE["interval_log"]
RANGES = BUNDLE["feature_ranges"]
LABELS = {"n_athletes": "Nombre d'athlètes", "n_sports": "Nombre de sports", "pct_female": "Part de femmes",
          "age_mean": "Âge moyen", "pct_team_sports": "Part de sports collectifs"}
FREE = "— Saisie libre —"
COUNTRIES = [FREE] + sorted(CF["country_long"].dropna().unique())
MED, STD = CF[FEATS].median(), CF[FEATS].std()


def _tree_sd(Xdf):
    """Desaccord entre les arbres (echelle log) : plus il est grand, moins la prediction est sure."""
    if not isinstance(MODEL, RandomForestRegressor):
        return None
    return np.array([t.predict(Xdf.values) for t in MODEL.estimators_]).std(axis=0)


_REF_SD = _tree_sd(CF[FEATS])


def confidence_score(row):
    """Part (%) des pays connus pour lesquels les arbres sont MOINS d'accord que pour cette entree."""
    sd = _tree_sd(pd.DataFrame([row], columns=FEATS))
    if sd is None or _REF_SD is None:
        return None
    return float(100 * np.mean(_REF_SD >= sd[0]))


def global_importance():
    if hasattr(MODEL, "feature_importances_"):
        v = MODEL.feature_importances_
    elif hasattr(MODEL, "named_steps") and hasattr(MODEL.named_steps.get("m"), "coef_"):
        v = np.abs(MODEL.named_steps["m"].coef_)
    else:
        return None
    v = np.asarray(v, float)
    d = pd.DataFrame({"f": [LABELS[f] for f in FEATS], "v": v / v.sum() * 100}).sort_values("v")
    fig = go.Figure(go.Bar(x=d.v, y=d.f, orientation="h", marker_color="#1F3A5F",
                           text=[f"{x:.0f} %" for x in d.v], textposition="auto"))
    fig.update_layout(title="Importance globale des variables (tous les pays)", height=300,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title="%")
    return fig


def local_explanation(row, base_pred_log):
    """Effet de chaque entree en MEDAILLES : prediction avec la vraie valeur moins prediction avec la valeur d'un pays median."""
    base = float(np.expm1(base_pred_log))
    eff = {}
    for f in FEATS:
        alt = dict(row)
        alt[f] = float(MED[f])
        eff[f] = base - float(np.expm1(MODEL.predict(pd.DataFrame([alt], columns=FEATS))[0]))
    d = pd.DataFrame({"f": [LABELS[f] for f in FEATS], "v": [eff[f] for f in FEATS]}).sort_values("v")
    fig = go.Figure(go.Bar(x=d.v, y=d.f, orientation="h",
                           marker_color=["#C0392B" if x < 0 else "#2E8B57" for x in d.v],
                           text=[f"{x:+.1f}" for x in d.v], textposition="auto"))
    fig.update_layout(title="Pourquoi ce résultat ? Effet de chaque entrée, comparée à un pays médian", height=300,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title="médailles en plus (+) ou en moins (-) à cause de cette entrée")
    return fig


def fill_from_country(name):
    if name == FREE or not name:
        return [gr.update()] * 5 + [""]
    r = CF[CF["country_long"] == name].iloc[0]
    msg = f"**{name}** : valeurs réelles chargées. Médailles obtenues à Paris 2024 : **{int(r['medals'])}** " \
          f"({int(r['gold'])} or, {int(r['silver'])} argent, {int(r['bronze'])} bronze)."
    return [int(r.n_athletes), int(r.n_sports), float(r.pct_female), float(r.age_mean),
            float(r.pct_team_sports), msg]


def predict(country, n_ath, n_spo, p_fem, age, p_team):
    t0 = time.perf_counter()
    row = dict(zip(FEATS, [float(n_ath), float(n_spo), float(p_fem), float(age), float(p_team)]))
    X = pd.DataFrame([row], columns=FEATS)
    p_log = float(MODEL.predict(X)[0])
    pred = max(0.0, float(np.expm1(p_log)))
    lo, hi = max(0.0, float(np.expm1(p_log + LO_LOG))), float(np.expm1(p_log + HI_LOG))
    conf = confidence_score(row)
    out_of_range = [LABELS[f] for f in FEATS if not (RANGES[f][0] <= row[f] <= RANGES[f][1])]
    if out_of_range and conf is not None:
        conf = min(conf, 40.0)
    drift = float(np.mean([abs(row[f] - CF[f].mean()) / CF[f].std() for f in FEATS]))
    latency = (time.perf_counter() - t0) * 1000
    real = None
    if country and country != FREE:
        real = int(CF.loc[CF["country_long"] == country, "medals"].iloc[0])

    rid = monitoring.log_prediction(None if country == FREE else country, row, pred, lo, hi, conf, latency, drift)

    conf_txt = "non disponible pour ce modèle" if conf is None else \
        f"{conf:.0f} % ({'élevée' if conf >= 66 else 'moyenne' if conf >= 33 else 'faible'})"
    warn = f"<p style='color:#B9770E'>Valeurs hors de la plage d'entraînement ({', '.join(out_of_range)}) : " \
           f"prédiction peu fiable.</p>" if out_of_range else ""
    real_txt = "" if real is None else f"<p>Valeur réelle à Paris 2024 : <b>{real}</b> médailles " \
        f"({'dans' if lo - 0.5 <= real <= hi + 0.5 else 'hors de'} l'intervalle).</p>"
    html = f"""<div style='border:1px solid #ddd;border-radius:10px;padding:14px'>
      <div style='font-size:13px;color:#666'>Médailles prédites</div>
      <div style='font-size:40px;font-weight:700'>≈ {pred:.0f}</div>
      <div>Intervalle 10–90 % : <b>{lo:.0f} à {hi:.0f}</b> médailles</div>
      <div>Confiance : <b>{conf_txt}</b></div>{real_txt}{warn}
      <div style='font-size:11px;color:#888;margin-top:6px'>Réponse en {latency:.0f} ms</div></div>"""

    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Prédiction"], y=[pred], marker_color="#1F3A5F",
                         error_y=dict(type="data", symmetric=False, array=[hi - pred], arrayminus=[pred - lo])))
    if real is not None:
        fig.add_trace(go.Bar(x=["Réel"], y=[real], marker_color="#D4AF37"))
    fig.update_layout(title="Prédiction et intervalle", height=300, showlegend=False, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title="médailles")
    return html, fig, local_explanation(row, p_log), rid, gr.update(visible=True), ""


def feedback(rid, value):
    monitoring.log_feedback(rid, value)
    return "Merci pour votre retour !"


def build_tab(filters):
    with gr.Tab("5 · IA : prédire les médailles"):
        intro = gr.Markdown(
            f"Le modèle (**{BUNDLE['model_name']}**) prédit le nombre de médailles d'un pays à partir de sa délégation. "
            f"Erreur moyenne en validation croisée : **{BUNDLE['cv']['cv_mae']:.1f} médailles**. "
            "Choisissez un vrai pays pour comparer à la réalité, ou modifiez les valeurs.")
        with gr.Row():
            with gr.Column(scale=1):
                country = gr.Dropdown(COUNTRIES, value=FREE, label="Pays (optionnel)")
                info = gr.Markdown()
                n_ath = gr.Slider(1, 700, value=100, step=1, label=LABELS["n_athletes"])
                n_spo = gr.Slider(1, 45, value=12, step=1, label=LABELS["n_sports"])
                p_fem = gr.Slider(0, 1, value=0.45, step=0.01, label=LABELS["pct_female"])
                age = gr.Slider(17, 34, value=26, step=0.1, label=LABELS["age_mean"])
                p_team = gr.Slider(0, 1, value=0.2, step=0.01, label=LABELS["pct_team_sports"])
                btn = gr.Button("Prédire", variant="primary")
            with gr.Column(scale=1):
                result = gr.HTML()
                p_pred = gr.Plot()
        with gr.Row():
            p_local = gr.Plot()
            p_glob = gr.Plot(value=global_importance())
        rid = gr.State("")
        with gr.Row(visible=False) as fb_row:
            up = gr.Button("👍 Utile")
            down = gr.Button("👎 Pas convaincant")
            fb_msg = gr.Markdown()
        inputs = [n_ath, n_spo, p_fem, age, p_team]
        country.change(fill_from_country, country, inputs + [info])
        btn.click(predict, [country] + inputs, [result, p_pred, p_local, rid, fb_row, fb_msg])
        up.click(lambda r: feedback(r, 1), rid, fb_msg)
        down.click(lambda r: feedback(r, 0), rid, fb_msg)

    def update(*_):          # cet onglet ne depend pas des filtres globaux
        return gr.update()
    return update, [intro]
