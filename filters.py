"""Filtres globaux (Pays / Sport / Type de medaille) appliques a TOUS les onglets."""
import gradio as gr
from data_loader import MEDALS, ALL, COUNTRY_CHOICES, SPORT_CHOICES, MEDAL_CHOICES


def apply_filters(country=ALL, sport=ALL, medal=ALL):
    df = MEDALS
    if country and country != ALL:
        df = df[df["pays"] == country]
    if sport and sport != ALL:
        df = df[df["discipline"] == sport]
    if medal and medal != ALL:
        df = df[df["medal"] == medal]
    return df


def build_filters():
    """Cree les 3 menus. Retourne la liste [pays, sport, medaille] a passer en `inputs` de chaque onglet."""
    with gr.Row():
        country = gr.Dropdown(COUNTRY_CHOICES, value=ALL, label="Pays")
        sport = gr.Dropdown(SPORT_CHOICES, value=ALL, label="Sport")
        medal = gr.Dropdown(MEDAL_CHOICES, value=ALL, label="Type de médaille")
    return [country, sport, medal]
