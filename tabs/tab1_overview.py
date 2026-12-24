"""Onglet 1 : vue d'ensemble = KPI + donut + Top 10 pays."""
import gradio as gr
import plotly.express as px
from data_loader import MEDAL_COLORS
from filters import apply_filters

ORDER = ["Or", "Argent", "Bronze"]


def _empty(msg="Aucune médaille pour ces filtres"):
    fig = px.scatter(title=msg)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def kpi_html(df):
    c = df["medal"].value_counts()
    n_countries = df["country_code"].nunique()
    top = df["pays"].value_counts().idxmax() if len(df) else "-"
    cards = [("Médailles", len(df)), ("Or", c.get("Or", 0)), ("Argent", c.get("Argent", 0)),
             ("Bronze", c.get("Bronze", 0)), ("Pays médaillés", n_countries), ("Pays n°1 (total)", top)]
    html = "".join(
        f"<div style='flex:1;min-width:120px;padding:12px;border:1px solid #ddd;border-radius:10px;text-align:center'>"
        f"<div style='font-size:12px;color:#666'>{k}</div><div style='font-size:24px;font-weight:700'>{v}</div></div>"
        for k, v in cards)
    return f"<div style='display:flex;gap:10px;flex-wrap:wrap'>{html}</div>"


def donut(df):
    if df.empty:
        return _empty()
    d = df["medal"].value_counts().reindex(ORDER).dropna().reset_index()
    d.columns = ["Médaille", "Nombre"]
    fig = px.pie(d, names="Médaille", values="Nombre", hole=0.55, color="Médaille",
                 color_discrete_map=MEDAL_COLORS, title="Répartition Or / Argent / Bronze")
    return fig


def top10(df):
    if df.empty:
        return _empty()
    d = df.groupby(["pays", "medal"]).size().reset_index(name="Nombre")
    tot = d.groupby("pays")["Nombre"].sum().nlargest(10).index
    d = d[d["pays"].isin(tot)]
    fig = px.bar(d, y="pays", x="Nombre", color="medal", orientation="h",
                 category_orders={"pays": list(tot[::-1]), "medal": ORDER},
                 color_discrete_map=MEDAL_COLORS, title="Top 10 pays (nombre de médailles)",
                 labels={"pays": "", "medal": "Médaille"})
    fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": list(tot[::-1])})
    return fig


def update(country, sport, medal):
    df = apply_filters(country, sport, medal)
    return kpi_html(df), donut(df), top10(df)


def build_tab(filters):
    with gr.Tab("1 · Vue d'ensemble"):
        kpi = gr.HTML()
        with gr.Row():
            p_donut = gr.Plot()
            p_top = gr.Plot()
    outputs = [kpi, p_donut, p_top]
    for f in filters:
        f.change(update, filters, outputs)
    return update, outputs   # app.py appelle update une fois au demarrage
