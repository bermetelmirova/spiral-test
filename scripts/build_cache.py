"""Preprocess every image in data/split once and cache the results.

Writes data/processed/:
  renders.npy   (N, 224, 224) uint8  clean line drawings for the CNN
  features.csv  manifest columns + ink mode + every measurement
  preview.png   a grid of renders to check by eye

Usage:  .venv/bin/python scripts/build_cache.py
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spiral import features, preprocess  # noqa: E402

SPLIT = ROOT / "data" / "split"
OUT = ROOT / "data" / "processed"


def work(file):
    r = preprocess.process(SPLIT / file)
    return r["render"], r["mode"], features.compute(r["mask"])


if __name__ == "__main__":
    man = pd.read_csv(SPLIT / "manifest.csv")
    with Pool() as pool:
        res = pool.map(work, man["file"], chunksize=8)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "renders.npy", np.stack([r[0] for r in res]))
    df = man.assign(mode=[r[1] for r in res])
    df = pd.concat([df, pd.DataFrame([r[2] for r in res])], axis=1)
    df.to_csv(OUT / "features.csv", index=False)

    # Preview: 4 random renders from each dataset x label.
    tiles = []
    for (_, _), g in df.groupby(["dataset", "label"]):
        idx = g.sample(4, random_state=0).index
        tiles.append(np.hstack([np.load(OUT / "renders.npy", mmap_mode="r")[i] for i in idx]))
    cv2.imwrite(str(OUT / "preview.png"), np.vstack(tiles))

    print(df.groupby(["dataset", "mode"]).size().to_string())
    print()
    print(df.groupby(["dataset", "label"])[features.NAMES].median().round(3).T.to_string())
