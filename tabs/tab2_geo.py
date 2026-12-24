"""Onglet 2 : carte choropleth + sunburst continent>pays + barres groupees Or/Argent/Bronze."""
import gradio as gr
import plotly.express as px
from data_loader import MEDAL_COLORS
from filters import apply_filters
from tabs.tab1_overview import _empty, ORDER


def choropleth(df):
    d = df.dropna(subset=["iso3"]).groupby(["iso3", "pays"]).size().reset_index(name="Médailles")
    if d.empty:
        return _empty()
    fig = px.choropleth(d, locations="iso3", color="Médailles", hover_name="pays",
                        color_continuous_scale="YlOrRd", title="Médailles par pays")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


def sunburst(df):
    d = df.dropna(subset=["continent"]).groupby(["continent", "pays", "medal"]).size().reset_index(name="Nombre")
    if d.empty:
        return _empty()
    fig = px.sunburst(d, path=["continent", "pays", "medal"], values="Nombre",
                      title="Continent → pays → médaille")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


def grouped_bars(df):
    if df.empty:
        return _empty()
    d = df.groupby(["pays", "medal"]).size().reset_index(name="Nombre")
    top = d.groupby("pays")["Nombre"].sum().nlargest(15).index
    d = d[d["pays"].isin(top)]
    fig = px.bar(d, x="pays", y="Nombre", color="medal", barmode="group",
                 category_orders={"pays": list(top), "medal": ORDER}, color_discrete_map=MEDAL_COLORS,
                 title="Or / Argent / Bronze : 15 premiers pays", labels={"pays": "", "medal": "Médaille"})
    return fig


def update(country, sport, medal):
    df = apply_filters(country, sport, medal)
    return choropleth(df), sunburst(df), grouped_bars(df)


def build_tab(filters):
    with gr.Tab("2 · Analyse géographique"):
        p_map = gr.Plot()
        with gr.Row():
            p_sun = gr.Plot()
            p_bar = gr.Plot()
    outputs = [p_map, p_sun, p_bar]
    for f in filters:
        f.change(update, filters, outputs)
    return update, outputs
