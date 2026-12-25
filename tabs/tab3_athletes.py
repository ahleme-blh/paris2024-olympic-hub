"""Onglet 3 : profils d'athletes + distributions age / genre.

Source : data/athletes_profiles.csv (un athlete par ligne).
- Carte profil interactive (recherche par nom).
- Distribution des ages (box par genre).
- Repartition par genre.
Reagit aux filtres globaux Pays + Sport (le filtre Type de medaille ne
s'applique pas aux athletes et est ignore ici).
"""
import os
import gradio as gr
import pandas as pd
import plotly.express as px

from data_loader import DATA_DIR, ALL
from tabs.tab1_overview import _empty

ATH = pd.read_csv(os.path.join(DATA_DIR, "athletes_profiles.csv"))
ATH["name"] = ATH["name"].fillna("").astype(str)
GENDER_FR = {"Male": "Hommes", "Female": "Femmes"}
GENDER_COLORS = {"Hommes": "#1f77b4", "Femmes": "#e377c2"}

# Medailles par athlete (jointure code == code_athlete), pour la fiche profil
_MEDAL_FR = {"Gold Medal": "🥇 Or", "Silver Medal": "🥈 Argent", "Bronze Medal": "🥉 Bronze"}
_MED = pd.read_csv(os.path.join(DATA_DIR, "medallists_clean.csv")).dropna(subset=["code_athlete"])
ATH_MEDALS = (_MED.assign(m=_MED["medal_type"].map(_MEDAL_FR).fillna(_MED["medal_type"]))
              .groupby("code_athlete")["m"].apply(list).to_dict())


def _filter(country, sport):
    df = ATH
    if country and country != ALL:
        df = df[df["country_long"] == country]
    if sport and sport != ALL:
        df = df[df["sport"] == sport]
    return df


def _fmt(v, unit=""):
    """Taille/poids sont a 0 quand la valeur manque -> on affiche un tiret."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{v:g} {unit}".strip() if v and v > 0 else "—"


def profile_card(name):
    if not name:
        return "<p style='color:#888'>Choisissez un athlète dans la liste.</p>"
    row = ATH[ATH["name"] == name]
    if row.empty:
        return "<p style='color:#888'>Athlète introuvable.</p>"
    r = row.iloc[0]
    initials = "".join(w[0] for w in str(r["name"]).split()[:2]).upper()
    discs = str(r.get("disciplines", "")).strip("[]").replace("'", "")
    rows = [
        ("Pays", f"{r.get('country_long', '—')} ({r.get('noc', '—')})"),
        ("Genre", GENDER_FR.get(r.get("gender"), r.get("gender", "—"))),
        ("Âge", f"{int(r['age'])} ans" if pd.notna(r.get("age")) else "—"),
        ("Taille", _fmt(r.get("height"), "cm")),
        ("Poids", _fmt(r.get("weight"), "kg")),
        ("Sport", r.get("sport", "—")),
        ("Disciplines", discs or "—"),
        ("Entraîneur", r.get("coach") if pd.notna(r.get("coach")) and str(r.get("coach")).strip() else "—"),
    ]
    med = ATH_MEDALS.get(r.get("code"))
    if med:
        rows.append(("Médaille(s)", ", ".join(med)))
    body = "".join(
        f"<tr><td style='padding:4px 12px;color:#666'>{k}</td>"
        f"<td style='padding:4px 12px;font-weight:600'>{v}</td></tr>" for k, v in rows)
    return (
        "<div style='display:flex;gap:16px;align-items:center;border:1px solid #ddd;"
        "border-radius:12px;padding:16px;max-width:520px'>"
        f"<div style='width:72px;height:72px;border-radius:50%;background:#0b5;"
        "color:#fff;display:flex;align-items:center;justify-content:center;"
        f"font-size:26px;font-weight:700;flex-shrink:0'>{initials}</div>"
        f"<div><div style='font-size:20px;font-weight:700;margin-bottom:6px'>{r['name']}</div>"
        f"<table>{body}</table></div></div>"
    )


def age_violin(df):
    if df.empty or df["age"].notna().sum() == 0:
        return _empty("Aucun athlète pour ces filtres")
    d = df.dropna(subset=["age"]).copy()
    d["Genre"] = d["gender"].map(GENDER_FR).fillna(d["gender"])
    # Si un seul sport est filtré, on compare par genre ; sinon par sport (top 12).
    single = d["sport"].nunique() == 1
    x = "Genre" if single else "sport"
    if not single:
        top = d["sport"].value_counts().nlargest(12).index
        d = d[d["sport"].isin(top)]
    fig = px.violin(d, x=x, y="age", color="Genre", box=True, points=False,
                    color_discrete_map=GENDER_COLORS,
                    title="Distribution des âges" + ("" if single else " par sport"),
                    labels={"age": "Âge", "sport": ""})
    if not single:
        fig.update_xaxes(tickangle=-40)
    return fig


def gender_bar(df):
    if df.empty:
        return _empty("Aucun athlète pour ces filtres")
    d = df["gender"].map(GENDER_FR).fillna(df["gender"]).value_counts().reset_index()
    d.columns = ["Genre", "Nombre"]
    fig = px.bar(d, x="Genre", y="Nombre", color="Genre", text="Nombre",
                 color_discrete_map=GENDER_COLORS, title="Répartition par genre")
    fig.update_layout(showlegend=False)
    return fig


def update(country, sport, medal):
    df = _filter(country, sport)
    names = sorted(df["name"][df["name"] != ""].unique().tolist())
    return gr.update(choices=names, value=None), age_violin(df), gender_bar(df)


def build_tab(filters):
    with gr.Tab("3 · Athlètes"):
        gr.Markdown("### Carte profil")
        picker = gr.Dropdown(label="Rechercher un athlète", choices=[], value=None,
                             filterable=True)
        card = gr.HTML()
        gr.Markdown("### Distributions")
        with gr.Row():
            p_age = gr.Plot()
            p_gender = gr.Plot()
    picker.change(profile_card, picker, card)
    outputs = [picker, p_age, p_gender]
    for f in filters:
        f.change(update, filters, outputs)
    return update, outputs
