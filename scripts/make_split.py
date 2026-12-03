"""Split the raw spiral images into data/split/{train,test}/{healthy,patient}.

The split is by PERSON: every drawing by one person goes to either train or
test, never both. It is stratified by dataset and class, so each source and
each label appears in both train and test in the same proportion.

Spirals only: mixing spirals with meanders, waves or circles in one folder
would let a model learn the shape instead of the tremor.

Files are copied, never moved, so data/raw stays untouched. A manifest.csv
records every file's source, person, label and split.

Usage:  python3 scripts/make_split.py [--test-frac 0.2] [--seed 42]
"""

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "split"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def collect():
    """Return a list of dicts: path, dataset, label, person."""
    items = []

    def add(folder, dataset, label, person_fn):
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                items.append(dict(path=p, dataset=dataset, label=label,
                                  person=person_fn(p.stem)))

    # HandPD: "0044-4" -> person 0044
    hp = RAW / "handpd" / "Spiral_HandPD"
    add(hp / "SpiralControl", "handpd", "healthy", lambda s: s.split("-")[0])
    add(hp / "SpiralPatients", "handpd", "patient", lambda s: s.split("-")[0])

    # NewHandPD: "sp1-H3" -> person H3
    nh = RAW / "newhandpd"
    add(nh / "HealthySpiral", "newhandpd", "healthy", lambda s: s.split("-")[1])
    add(nh / "PatientSpiral", "newhandpd", "patient", lambda s: s.split("-")[1])

    # Kaggle (Zham): "V01HE02" -> person V01. Its own train/test split puts the
    # same people in both, so the two folders are pooled and re-split here.
    kz = RAW / "kaggle_zham" / "spiral"
    vid = lambda s: re.match(r"(V\d+)", s).group(1)
    for part in ("training", "testing"):
        add(kz / part / "healthy", "kaggle", "healthy", vid)
        add(kz / part / "parkinson", "kaggle", "patient", vid)

    return items


def split(items, test_frac, seed):
    # Group by (dataset, label, person). IDs are only unique within a dataset
    # and class, so all three make up the key.
    groups = defaultdict(list)
    for it in items:
        groups[(it["dataset"], it["label"], it["person"])].append(it)

    # Stratify: shuffle persons within each (dataset, label) and send a
    # test_frac share of them to test.
    strata = defaultdict(list)
    for key in groups:
        strata[key[:2]].append(key)

    rng = random.Random(seed)
    for stratum in sorted(strata):
        keys = sorted(strata[stratum])
        rng.shuffle(keys)
        n_test = max(1, round(len(keys) * test_frac))
        for i, key in enumerate(keys):
            for it in groups[key]:
                it["split"] = "test" if i < n_test else "train"
    return items


def write(items):
    if OUT.exists():
        shutil.rmtree(OUT)
    for it in items:
        dst_dir = OUT / it["split"] / it["label"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        # Prefix with the dataset so filenames from different sources can't clash.
        dst = dst_dir / f"{it['dataset']}_{it['path'].name}"
        shutil.copy2(it["path"], dst)
        it["file"] = dst.relative_to(OUT).as_posix()

    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "label", "dataset", "person", "source"])
        for it in items:
            w.writerow([it["file"], it["split"], it["label"], it["dataset"],
                        f"{it['dataset']}:{it['label']}:{it['person']}",
                        it["path"].relative_to(ROOT).as_posix()])


def report(items):
    counts = defaultdict(lambda: [0, set()])
    for it in items:
        c = counts[(it["split"], it["label"], it["dataset"])]
        c[0] += 1
        c[1].add(it["person"])
    print(f"{'split':6} {'label':8} {'dataset':10} {'images':>6} {'people':>6}")
    for k in sorted(counts):
        print(f"{k[0]:6} {k[1]:8} {k[2]:10} {counts[k][0]:6} {len(counts[k][1]):6}")
    for s in ("train", "test"):
        n = [sum(1 for it in items if it["split"] == s and it["label"] == l)
             for l in ("healthy", "patient")]
        print(f"{s}: healthy {n[0]}, patient {n[1]}, total {sum(n)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    items = split(collect(), a.test_frac, a.seed)
    write(items)
    report(items)
