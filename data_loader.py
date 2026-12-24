"""Charge les fichiers nettoyes (dossier data/) une seule fois."""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ALL = "Tous"
MEDAL_LABELS = {"Gold Medal": "Or", "Silver Medal": "Argent", "Bronze Medal": "Bronze"}
MEDAL_COLORS = {"Or": "#D4AF37", "Argent": "#A8A9AD", "Bronze": "#CD7F32"}
MEDAL_CHOICES = [ALL, "Or", "Argent", "Bronze"]


def load_data():
    cf = pd.read_csv(os.path.join(DATA_DIR, "country_features.csv"))
    m = pd.read_csv(os.path.join(DATA_DIR, "medals_clean.csv"))
    m["medal"] = m["medal_type"].map(MEDAL_LABELS)
    m = m.dropna(subset=["medal"])
    # on rattache continent et iso3 a chaque medaille (pour la carte et le sunburst)
    m = m.merge(cf[["noc", "country_long", "continent", "iso3"]].rename(
        columns={"noc": "country_code", "country_long": "pays"}), on="country_code", how="left")
    m["pays"] = m["pays"].fillna(m["country"])
    return cf, m


CF, MEDALS = load_data()
COUNTRY_CHOICES = [ALL] + sorted(MEDALS["pays"].dropna().unique())
SPORT_CHOICES = [ALL] + sorted(MEDALS["discipline"].dropna().unique())
