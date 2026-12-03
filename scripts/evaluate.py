"""Final check on the held-out test set (38 people never used in training).

Reports, for the CNN, the measurements model and the two combined:
  - per drawing: AUC, balanced accuracy, sensitivity, specificity
  - per dataset: AUC (did it learn tremor, or which dataset a picture is from?)
  - per person: average of their drawings
  - the same test drawings turned into simulated phone photos

Saves models/test_results.json and models/phone_examples.png.

Usage:  .venv/bin/python scripts/evaluate.py
"""

import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spiral import cnn  # noqa: E402
from spiral.analyze import Analyzer, phone_like  # noqa: E402
from spiral.features import MODEL_NAMES  # noqa: E402
from spiral.preprocess import load  # noqa: E402

MODELS = ROOT / "models"


def metrics(y, p):
    pred = p > 0.5
    return dict(auc=roc_auc_score(y, p), bal_acc=balanced_accuracy_score(y, pred),
                sensitivity=float(pred[y == 1].mean()), specificity=float(1 - pred[y == 0].mean()))


def table(df, cols, title):
    y = (df.label == "patient").astype(int).values
    print(f"\n{title}")
    print(f"  {'model':13} {'AUC':>6} {'bal.acc':>8} {'sens':>6} {'spec':>6}   AUC per dataset")
    res = {}
    for c in cols:
        m = metrics(y, df[c].values)
        per = {ds: roc_auc_score((g.label == "patient").astype(int), g[c]) for ds, g in df.groupby("dataset")}
        res[c] = dict(**m, per_dataset=per)
        per_s = "  ".join(f"{k} {v:.2f}" for k, v in per.items())
        print(f"  {c:13} {m['auc']:6.3f} {m['bal_acc']:8.3f} {m['sensitivity']:6.2f} {m['specificity']:6.2f}   {per_s}")
    return res


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    R = np.load(ROOT / "data" / "processed" / "renders.npy")
    te = df[df.split == "test"].copy()

    an = Analyzer()
    te["cnn"] = cnn.predict(an.cnns, R[te.index], an.dev)
    te["features"] = joblib.load(MODELS / "features_lr.joblib").predict_proba(te[MODEL_NAMES].values)[:, 1]
    te["combined"] = (te.cnn + te.features) / 2
    cols = ["cnn", "features", "combined"]

    out = {"n_images": len(te), "n_people": te.person.nunique()}
    out["per_drawing"] = table(te, cols, f"TEST, per drawing ({len(te)} drawings)")
    people = te.groupby("person").agg(label=("label", "first"), dataset=("dataset", "first"),
                                      **{c: (c, "mean") for c in cols}).reset_index()
    out["per_person"] = table(people, cols, f"TEST, per person: average of their drawings ({len(people)} people)")

    # Simulated phone photos of the same test drawings.
    rng = np.random.default_rng(0)
    rows, examples = [], []
    for _, row in te.iterrows():
        img = phone_like(load(ROOT / "data" / "split" / row.file), rng)
        try:
            r = an.run(img, with_cam=False)
            rows.append(dict(cnn=r["prob_cnn"], features=r["prob_features"], combined=r["prob"]))
        except ValueError:  # no drawing found
            rows.append(dict(cnn=0.5, features=0.5, combined=0.5))
        if len(examples) < 4 and rng.random() < 0.1:
            examples.append(np.hstack([cv2.resize(img, (300, 300)),
                                       cv2.cvtColor(cv2.resize(r["render"], (300, 300)), cv2.COLOR_GRAY2BGR)]))
    phone = te[["file", "label", "dataset", "person"]].reset_index(drop=True).join(pd.DataFrame(rows))
    out["phone_simulated"] = table(phone, cols, "TEST as simulated phone photos (tilt, shadow, warm light, blur, JPEG)")
    if examples:
        cv2.imwrite(str(MODELS / "phone_examples.png"), np.vstack(examples))

    (MODELS / "test_results.json").write_text(json.dumps(out, indent=2, default=float))
    te[["file", "label", "dataset", "person"] + cols].to_csv(MODELS / "test_predictions.csv", index=False)
    print(f"\nSaved {MODELS / 'test_results.json'}")
