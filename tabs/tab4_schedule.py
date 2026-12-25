"""Onglet 4 : calendrier des epreuves (Gantt) + carte des sites (scatter mapbox).

Sources :
- data/discipline_timeline.csv : une ligne par discipline (start, end, n_sessions).
- data/venues_clean.csv : sites avec latitude/longitude deja geocodees.
Reagit au filtre Sport (met en avant la discipline choisie) ; les filtres
Pays / Type de medaille ne s'appliquent pas au calendrier et sont ignores.
"""
import os
import gradio as gr
import pandas as pd
import plotly.express as px

from data_loader import DATA_DIR, ALL
from tabs.tab1_overview import _empty

TL = pd.read_csv(os.path.join(DATA_DIR, "discipline_timeline.csv"))
TL["start"] = pd.to_datetime(TL["start"], errors="coerce")
TL["end"] = pd.to_datetime(TL["end"], errors="coerce")
TL = TL.dropna(subset=["start", "end"])

VEN = pd.read_csv(os.path.join(DATA_DIR, "venues_clean.csv"))
VEN = VEN.dropna(subset=["lat", "lon"])
VEN["n_sessions"] = pd.to_numeric(VEN["n_sessions"], errors="coerce").fillna(1).clip(lower=1)
VEN["zone"] = VEN["zone"].fillna("Autre")


def timeline(sport):
    d = TL.sort_values("start")
    highlight = sport if sport and sport != ALL else None
    if d.empty:
        return _empty("Pas de calendrier")
    d = d.copy()
    d["Type"] = d["discipline"].apply(
        lambda x: "Sélection" if x == highlight else "Autres disciplines")
    fig = px.timeline(d, x_start="start", x_end="end", y="discipline", color="Type",
                      color_discrete_map={"Sélection": "#d62728", "Autres disciplines": "#1f77b4"},
                      hover_data={"n_sessions": True}, title="Calendrier des disciplines (26 juil. → 11 août 2024)")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(height=max(420, 18 * len(d)), showlegend=highlight is not None)
    return fig


def venue_map(sport):
    d = VEN
    if sport and sport != ALL:
        m = VEN["sports"].fillna("").str.contains(sport, case=False)
        if m.any():
            d = VEN[m]
    if d.empty:
        return _empty("Aucun site")
    fig = px.scatter_map(
        d, lat="lat", lon="lon", size="n_sessions", color="zone", hover_name="venue",
        hover_data={"sports": True, "lat": False, "lon": False}, size_max=28, zoom=9,
        center={"lat": 48.86, "lon": 2.34}, map_style="open-street-map",
        title="Sites olympiques de Paris 2024")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


def update(country, sport, medal):
    return timeline(sport), venue_map(sport)


def build_tab(filters):
    with gr.Tab("4 · Calendrier & sites"):
        p_timeline = gr.Plot()
        p_map = gr.Plot()
    outputs = [p_timeline, p_map]
    for f in filters:
        f.change(update, filters, outputs)
    return update, outputs
