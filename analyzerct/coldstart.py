"""Cold start: how much practice each student had on a target problem's skill before it, and how well each model
predicts at each amount of practice. A knowledge-tracing model has little to go on for a skill the student hasn't
practised, so its predictions there fall back on the skill's starting values."""
import numpy as np
import pandas as pd

from .models import positions, with_skill

BUCKETS = [-1, 0, 2, 5, 10, np.inf]
LABELS = ["0", "1-2", "3-5", "6-10", ">10"]


def opportunities(history, target_ids):
    """Earlier scored logs by the same student on the target's skill (NaN: target missing or skill unknown)."""
    kt = with_skill(history)
    attempts = kt.groupby(["user_id", "skill_id"]).cumcount().to_numpy().astype(float)
    pos = positions(kt, target_ids)
    out = np.full(len(pos), np.nan)
    out[pos >= 0] = attempts[pos[pos >= 0]]
    return out


def summary(d):
    """Distribution of earlier attempts over the events in d."""
    v = d["target_opportunity"].dropna()
    return {"events": len(v), "median": v.median(), "mean": v.mean(), "none": (v == 0).mean(),
            "under 3": (v < 3).mean(), "10 or more": (v >= 10).mean()}


def table(d, columns):
    """Per practice bucket: events, mean outcome and each model's AUC on the outcome."""
    from sklearn.metrics import roc_auc_score
    b = d.dropna(subset=["target_opportunity"]).copy()
    b["earlier attempts"] = pd.cut(b["target_opportunity"], BUCKETS, labels=LABELS)
    rows = []
    for bucket, g in b.groupby("earlier attempts", observed=True):
        row = {"earlier attempts": bucket, "events": len(g), "mean outcome": g["outcome"].mean()}
        for name, col in columns.items():
            row[f"{name} AUC"] = roc_auc_score(g["outcome"], g[col]) if g["outcome"].nunique() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
