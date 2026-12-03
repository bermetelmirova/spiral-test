"""Fine-tune a pretrained ResNet-18 on the clean spiral drawings.

5 folds inside train/, grouped by person. Each fold trains one model and keeps
the epoch with the best validation AUC. The 5 models are used together as an
ensemble, so no image of train/ is wasted and test/ is never touched.

Saves models/cnn_fold{0..4}.pt and models/oof_cnn.csv.

Usage:  .venv/bin/python scripts/train_cnn.py [--epochs 25]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spiral import cnn  # noqa: E402

MODELS = ROOT / "models"


def train_fold(k, R, y, fit_idx, val_idx, epochs, dev):
    torch.manual_seed(k)
    model = cnn.build().to(dev)
    loader = torch.utils.data.DataLoader(cnn.Renders(R[fit_idx], y[fit_idx], train=True, seed=k),
                                         batch_size=32, shuffle=True, num_workers=0)
    # Class weights: patients outnumber healthy people roughly 2 to 1.
    w = torch.tensor(len(fit_idx) / (2 * np.bincount(y[fit_idx])), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    # The new head learns faster than the pretrained layers.
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 2e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-4, 1e-3], total_steps=epochs * len(loader))

    best_auc, best_state, best_p = -1, None, None
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(dev)), yb.to(dev)).backward()
            opt.step()
            sched.step()
        p = cnn.predict([model], R[val_idx], dev)
        auc = roc_auc_score(y[val_idx], p)
        if auc > best_auc:
            best_auc, best_p = auc, p
            best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
        print(f"  fold {k} epoch {ep + 1:2}/{epochs}  val AUC {auc:.3f}", flush=True)
    torch.save(best_state, MODELS / f"cnn_fold{k}.pt")
    print(f"fold {k}: best val AUC {best_auc:.3f}", flush=True)
    return best_p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    R_all = np.load(ROOT / "data" / "processed" / "renders.npy")
    tr = df[df.split == "train"]
    R, y, groups = R_all[tr.index], (tr.label == "patient").astype(int).values, tr.person.values
    tr = tr.reset_index(drop=True)

    dev = cnn.device()
    print("device:", dev)
    MODELS.mkdir(exist_ok=True)
    oof = np.zeros(len(tr))
    t0 = time.time()
    for k, (fit_idx, val_idx) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(R, y, groups)):
        oof[val_idx] = train_fold(k, R, y, fit_idx, val_idx, a.epochs, dev)

    tr.assign(prob=oof)[["file", "dataset", "label", "person", "prob"]].to_csv(MODELS / "oof_cnn.csv", index=False)
    print(f"\nCross-validation inside train (by person), {time.time() - t0:.0f}s:")
    print(f"  all       AUC {roc_auc_score(y, oof):.3f}   balanced acc {balanced_accuracy_score(y, oof > .5):.3f}")
    for ds, g in tr.groupby("dataset"):
        i = g.index
        print(f"  {ds:9} AUC {roc_auc_score(y[i], oof[i]):.3f}   balanced acc {balanced_accuracy_score(y[i], oof[i] > .5):.3f}")
    # Note: best-epoch selection uses the same validation fold, so these CV
    # numbers are slightly optimistic. The test set gives the honest number.
