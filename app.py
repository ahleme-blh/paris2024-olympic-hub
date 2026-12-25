"""Paris 2024 Olympic Hub - application Gradio (un seul Blocks, filtres globaux, onglets)."""
import gradio as gr
from filters import build_filters
from tabs import tab1_overview, tab2_geo, tab3_athletes, tab4_schedule, tab5_ai

with gr.Blocks(title="Paris 2024 Olympic Hub") as demo:
    gr.Markdown("# 🏅 Paris 2024 Olympic Hub")
    filters = build_filters()                     # 1) filtres globaux
    inits = []
    with gr.Tabs():
        inits.append(tab1_overview.build_tab(filters))   # 2) un fichier = un onglet
        inits.append(tab2_geo.build_tab(filters))
        inits.append(tab3_athletes.build_tab(filters))
        inits.append(tab4_schedule.build_tab(filters))
        inits.append(tab5_ai.build_tab(filters))
    for fn, outs in inits:                        # 3) premier affichage
        demo.load(fn, filters, outs)

if __name__ == "__main__":
    demo.launch(share=True)
