"""Monitoring W&B de l'application (inference): latence, entrees/sorties, derive des donnees, retour utilisateur.

Ne plante jamais l'application : si W&B n'est pas configure (pas de WANDB_API_KEY / pas de connexion),
les fonctions ne font rien. Variables d'environnement utiles :
    WANDB_API_KEY   cle (secret Hugging Face, jamais dans le code)
    WANDB_ENTITY    equipe W&B (ex: ahlemebelhocine8-ecole-sup-rieure), optionnel
    WANDB_PROJECT   projet (defaut: paris2024-olympics)
    WANDB_MODE=disabled  pour couper le monitoring
"""
import os
import threading
import time
import uuid

PROJECT = os.environ.get("WANDB_PROJECT", "paris2024-olympics")
_lock = threading.Lock()
_run = None
_failed = False
_rows = []          # journal des requetes (envoye comme wandb.Table)
_COLS = ["request_id", "pays", "n_athletes", "n_sports", "pct_female", "age_mean", "pct_team_sports",
         "medailles_predites", "bas_10", "haut_90", "confiance", "latence_ms", "drift_score", "feedback"]


def _get_run():
    global _run, _failed
    if _run is not None or _failed:
        return _run
    if os.environ.get("WANDB_MODE") == "disabled":
        _failed = True
        return None
    try:
        import wandb
        _run = wandb.init(project=PROJECT, entity=os.environ.get("WANDB_ENTITY") or None,
                          job_type="inference", group="monitoring",
                          name=time.strftime("app-%Y%m%d-%H%M%S"), reinit="create_new",
                          settings=wandb.Settings(silent=True))
    except Exception as e:  # pas de cle, pas d'internet...
        print(f"[monitoring] W&B desactive ({type(e).__name__}: {e})")
        _failed = True
        _run = None
    return _run


def log_prediction(country, inputs, pred, lo, hi, confidence, latency_ms, drift_score):
    """Enregistre une prediction. Retourne un identifiant de requete (pour le retour utilisateur)."""
    rid = uuid.uuid4().hex[:8]
    with _lock:
        run = _get_run()
        if run is None:
            return rid
        try:
            import wandb
            row = [rid, country or "saisie libre", *[float(inputs[k]) for k in
                   ["n_athletes", "n_sports", "pct_female", "age_mean", "pct_team_sports"]],
                   float(pred), float(lo), float(hi), None if confidence is None else float(confidence),
                   float(latency_ms), float(drift_score), None]
            _rows.append(row)
            data = {"latency_ms": latency_ms, "pred_medals": pred, "pred_low": lo, "pred_high": hi,
                    "drift_score": drift_score, "n_requests": len(_rows),
                    **{f"input/{k}": float(v) for k, v in inputs.items()},
                    "requests": wandb.Table(columns=_COLS, data=_rows[-300:])}
            if confidence is not None:
                data["confidence"] = confidence
            run.log(data)
        except Exception as e:
            print(f"[monitoring] log_prediction: {e}")
    return rid


def log_feedback(request_id, value):
    """value: 1 (pouce haut) ou 0 (pouce bas)."""
    with _lock:
        run = _get_run()
        if run is None or not request_id:
            return
        try:
            for r in _rows:
                if r[0] == request_id:
                    r[-1] = int(value)
            run.log({"feedback": int(value), "feedback_request": request_id,
                     "feedback_rate": sum(r[-1] for r in _rows if r[-1] is not None) /
                     max(1, sum(1 for r in _rows if r[-1] is not None))})
        except Exception as e:
            print(f"[monitoring] log_feedback: {e}")
