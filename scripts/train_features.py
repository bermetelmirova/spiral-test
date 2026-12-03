"""Train the explainable model: logistic regression on the measurements.

- 5-fold cross-validation inside train/, grouped by person (never the test set)
- then fits on all of train/ and saves:
    models/features_lr.joblib   the model
    models/healthy_reference.json  typical healthy values, for explanations

Usage:  .venv/bin/python scripts/train_features.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spiral.features import MODEL_NAMES  # noqa: E402

MODELS = ROOT / "models"


def make_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    X, y, groups = tr[MODEL_NAMES].values, (tr.label == "patient").astype(int).values, tr.person.values

    oof = np.zeros(len(tr))
    for fit_idx, val_idx in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups):
        oof[val_idx] = make_model().fit(X[fit_idx], y[fit_idx]).predict_proba(X[val_idx])[:, 1]

    print("Cross-validation inside train (by person):")
    print(f"  all       AUC {roc_auc_score(y, oof):.3f}   balanced acc {balanced_accuracy_score(y, oof > .5):.3f}")
    for ds, g in tr.groupby("dataset"):
        i = g.index
        print(f"  {ds:9} AUC {roc_auc_score(y[i], oof[i]):.3f}   balanced acc {balanced_accuracy_score(y[i], oof[i] > .5):.3f}")

    model = make_model().fit(X, y)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "features_lr.joblib")
    tr.assign(prob=oof)[["file", "dataset", "label", "person", "prob"]].to_csv(MODELS / "oof_features.csv", index=False)

    healthy = tr[tr.label == "healthy"]
    ref = {n: dict(median=float(healthy[n].median()),
                   p25=float(healthy[n].quantile(.25)), p75=float(healthy[n].quantile(.75)),
                   p90=float(healthy[n].quantile(.90)), p10=float(healthy[n].quantile(.10)))
           for n in MODEL_NAMES}
    (MODELS / "healthy_reference.json").write_text(json.dumps(ref, indent=2))

    coef = model[-1].coef_[0]
    print("\nWhat pushes towards 'patient' (+) or 'healthy' (-), per 1 std:")
    for n, c in sorted(zip(MODEL_NAMES, coef), key=lambda t: -abs(t[1])):
        print(f"  {n:22} {c:+.2f}")
