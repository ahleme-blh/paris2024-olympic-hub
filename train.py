"""
train.py - Predire le NOMBRE DE MEDAILLES d'un pays (Paris 2024) a partir de sa delegation.

Entrees (5)  : n_athletes, n_sports, pct_female, age_mean, pct_team_sports
Cible        : medals  (on predit log1p(medals) puis on revient en medailles avec expm1)
INTERDIT     : gold, silver, bronze, any_medal comme entrees (ils contiennent la reponse = fuite)

Usage :
    python train.py                      # compare 6 modeles (CV 5 plis) + entraine/sauve le meilleur
    python train.py --no-wandb           # sans W&B (test local)
    python train.py --sweep --count 10   # sweep W&B (random search) sur le Random Forest
    python train.py --data chemin/country_features.csv

Sorties : models/best_model.joblib (modele + infos pour l'app), models/results.csv
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBRegressor

FEATURES = ["n_athletes", "n_sports", "pct_female", "age_mean", "pct_team_sports"]
TARGET = "medals"
SEED = 42
PROJECT = "paris2024-olympics"
REGISTRY_PATH = "wandb-registry-model/olympic-medal-predictor"   # Model Registry
ARTIFACT_NAME = "country-medal-model"


# ----------------------------------------------------------------------------- donnees
def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    assert not missing, f"Colonnes manquantes dans {path}: {missing}"
    assert df[FEATURES + [TARGET]].isna().sum().sum() == 0, "NaN dans les colonnes du modele"
    X = df[FEATURES].copy()
    y = np.log1p(df[TARGET].values)          # cible en echelle log (beaucoup de 0 et quelques gros pays)
    return df, X, y


# ----------------------------------------------------------------------------- modeles
def _log_athletes():
    """log1p sur n_athletes (relation en puissance), standardisation du reste : pour Ridge et KNN."""
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return ColumnTransformer([("log", Pipeline([("l", log), ("s", StandardScaler())]), ["n_athletes"]),
                              ("num", StandardScaler(), [c for c in FEATURES if c != "n_athletes"])])


def make_model(name, **p):
    if name == "Baseline (mediane)":
        return DummyRegressor(strategy="median")
    if name == "Ridge":
        return Pipeline([("prep", _log_athletes()), ("m", Ridge(alpha=p.get("alpha", 1.0)))])
    if name == "KNN":
        return Pipeline([("prep", _log_athletes()), ("m", KNeighborsRegressor(n_neighbors=p.get("n_neighbors", 7),
                                                                              weights="distance"))])
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth"),
                                     min_samples_leaf=p.get("min_samples_leaf", 2),
                                     max_features=p.get("max_features", 1.0), random_state=SEED, n_jobs=-1)
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=p.get("n_estimators", 200), learning_rate=p.get("learning_rate", 0.05),
                                         max_depth=p.get("max_depth", 3), subsample=0.8, random_state=SEED)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
                            max_depth=p.get("max_depth", 3), subsample=0.8, colsample_bytree=0.9,
                            random_state=SEED, n_jobs=-1, verbosity=0)
    raise ValueError(name)


MODEL_NAMES = ["Baseline (mediane)", "Ridge", "KNN", "Random Forest", "Gradient Boosting", "XGBoost"]


# ----------------------------------------------------------------------------- evaluation
def cross_validate(model, X, y, n_splits=5):
    """Validation croisee 5 plis. Chaque pays est predit par un modele qui ne l'a JAMAIS vu."""
    kf = KFold(n_splits, shuffle=True, random_state=SEED)
    t0 = time.time()
    pred = cross_val_predict(model, X, y, cv=kf)
    pred = np.clip(pred, 0, None)
    med_true, med_pred = np.expm1(y), np.expm1(pred)       # retour en nombre de medailles
    fold_mae = [mean_absolute_error(med_true[te], med_pred[te]) for _, te in kf.split(X)]
    return dict(cv_mae=float(mean_absolute_error(med_true, med_pred)),        # erreur moyenne en MEDAILLES
                cv_mae_std=float(np.std(fold_mae)),
                cv_rmse=float(np.sqrt(mean_squared_error(med_true, med_pred))),
                cv_r2_log=float(r2_score(y, pred)),
                fit_seconds=round(time.time() - t0, 2)), pred


# ----------------------------------------------------------------------------- W&B
class Tracker:
    """Fine couche autour de wandb : ne fait rien si --no-wandb."""
    def __init__(self, enabled):
        self.enabled = enabled
        if enabled:
            import wandb
            self.wandb = wandb

    def run(self, **kw):
        if not self.enabled:
            return None
        return self.wandb.init(project=PROJECT, reinit=True, **kw)


def log_run(trk, name, params, metrics, y, pred, df):
    run = trk.run(name=name, group="model-comparison", job_type="train", config={"model": name, **params,
                                                                               "features": FEATURES})
    if run is None:
        return
    run.log(metrics)
    tab = trk.wandb.Table(dataframe=pd.DataFrame({"pays": df["country"], "reel": np.expm1(y).round(1),
                                                  "prediction": np.expm1(pred).round(1)}))
    run.log({"reel_vs_prediction": trk.wandb.plot.scatter(tab, "reel", "prediction", title=f"{name}: reel vs predit")})
    run.finish()


# ----------------------------------------------------------------------------- programme principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/country_features.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="lance un sweep W&B sur le Random Forest")
    ap.add_argument("--count", type=int, default=10, help="nombre d'essais du sweep")
    ap.add_argument("--no-registry", action="store_true")
    ap.add_argument("--model", default=None, help="forcer le modele final (ex: 'Random Forest')")
    ap.add_argument("--params", default="{}", help="hyperparametres JSON pour --model (ex: sortie du sweep)")
    args, _ = ap.parse_known_args()

    df, X, y = load_data(args.data)
    print(f"{len(df)} pays | {int((df[TARGET] > 0).sum())} avec medaille | entrees: {FEATURES}")

    if args.sweep:
        return run_sweep(args, X, y)

    trk = Tracker(not args.no_wandb)
    if args.model:   # ex: apres le sweep -> python train.py --model "Random Forest" --params "{...}"
        return save_best(args, trk, args.model, json.loads(args.params), X, y, df)
    rows = []
    for name in MODEL_NAMES:
        model = make_model(name)
        metrics, pred = cross_validate(model, X, y)
        rows.append({"model": name, **metrics})
        print(f"{name:20s} MAE={metrics['cv_mae']:.2f} medailles (+/- {metrics['cv_mae_std']:.2f}) "
              f"| RMSE={metrics['cv_rmse']:.2f} | R2(log)={metrics['cv_r2_log']:.3f}")
        log_run(trk, name, {}, metrics, y, pred, df)

    res = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, "results.csv"), index=False)
    best_name = res.loc[res.model != "Baseline (mediane)"].iloc[0]["model"]
    print(f"\nMeilleur modele (plus petite erreur en CV): {best_name}")
    save_best(args, trk, best_name, {}, X, y, df, res)


def save_best(args, trk, name, params, X, y, df, res=None):
    """Entraine le modele retenu sur TOUS les pays, calcule l'intervalle de confiance, sauve + W&B + Registry."""
    metrics, oof = cross_validate(make_model(name, **params), X, y)
    resid = y - oof                                        # erreurs hors-echantillon (echelle log)
    q10, q90 = np.quantile(resid, [0.10, 0.90])            # => intervalle de prediction a ~80%
    model = make_model(name, **params).fit(X, y)
    bundle = dict(model=model, model_name=name, params=params, features=FEATURES, log_target=True,
                  interval_log=(float(q10), float(q90)), cv=metrics,
                  feature_ranges={c: [float(df[c].min()), float(df[c].max())] for c in FEATURES})
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "best_model.joblib")
    joblib.dump(bundle, path)
    # verification: l'intervalle contient-il la vraie valeur ~80% du temps ?
    lo, hi = np.expm1(np.clip(oof + q10, 0, None)), np.expm1(oof + q90)
    cover = float(np.mean((df[TARGET].values >= np.floor(lo)) & (df[TARGET].values <= np.ceil(hi))))
    print(f"Modele sauve: {path} | intervalle 10-90% couvre {cover:.0%} des vrais pays")

    run = trk.run(name=f"final-{name}", job_type="final-model", config={"model": name, **params, "features": FEATURES})
    if run is not None:
        run.log({**metrics, "interval_coverage": cover})
        art = trk.wandb.Artifact(ARTIFACT_NAME, type="model", metadata={"model": name, **metrics})
        art.add_file(path)
        if res is not None:
            art.add_file(os.path.join(args.out, "results.csv"))
        run.log_artifact(art, aliases=["latest", "best"])
        if not args.no_registry:
            try:
                run.link_artifact(art, REGISTRY_PATH, aliases=["production"])
                print(f"Modele lie au Registry: {REGISTRY_PATH} (alias production)")
            except Exception as e:
                print(f"[!] Registry non lie ({e}).\n    -> Creez-le a la main: W&B > Registry > Model, "
                      f"puis 'Link to registry' sur l'artifact {ARTIFACT_NAME}.")
        run.finish()
    return bundle


# ----------------------------------------------------------------------------- sweep
SWEEP_CONFIG = {
    "method": "random",
    "metric": {"name": "cv_mae", "goal": "minimize"},
    "parameters": {
        "n_estimators": {"values": [100, 200, 300, 500]},
        "max_depth": {"values": [3, 5, 8, 12, None]},
        "min_samples_leaf": {"values": [1, 2, 3, 5]},
        "max_features": {"values": [0.4, 0.6, 0.8, 1.0]},
    },
}
_DATA = {}


def sweep_train():
    import wandb
    run = wandb.init(group="sweep-random-forest", job_type="sweep")
    p = dict(run.config)
    metrics, _ = cross_validate(make_model("Random Forest", **p), _DATA["X"], _DATA["y"])
    run.log(metrics)
    run.finish()


def run_sweep(args, X, y):
    import wandb
    _DATA.update(X=X, y=y)
    sweep_id = wandb.sweep(SWEEP_CONFIG, project=PROJECT)
    wandb.agent(sweep_id, function=sweep_train, count=args.count)
    print(f"\nSweep termine. Details: W&B > {PROJECT} > Sweeps")
    try:
        api = wandb.Api()
        best = api.sweep(f"{api.default_entity}/{PROJECT}/{sweep_id}").best_run()
        keys = SWEEP_CONFIG["parameters"].keys()
        params = {k: best.config[k] for k in keys if k in best.config}
        print(f"Meilleur essai: MAE={best.summary.get('cv_mae'):.3f} avec {params}")
        print("Pour en faire le modele final (si meilleur que le tableau de comparaison):\n"
              f"  python train.py --model \"Random Forest\" --params '{json.dumps(params)}'")
    except Exception as e:
        print(f"(meilleur essai non lu automatiquement: {e}) -> copiez-le depuis la page du sweep.")


if __name__ == "__main__":
    main()
