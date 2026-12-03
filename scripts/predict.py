"""Check a spiral picture (one spiral, or a whole test sheet) and explain it.

Finds every spiral on the page, checks each one, and averages them. Prints a
short report and saves <name>_report.png next to the image (or to --out):
  top:  the page with the spirals that were found
  one row per spiral: crop | clean drawing + CNN heatmap | measurements
  straight-line test (if found): each line vs a perfectly straight one

Usage:  .venv/bin/python scripts/predict.py path/to/picture.jpg [--out report.png]

This is a research prototype, not a medical device or a diagnosis.
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spiral.analyze import Analyzer  # noqa: E402

DISCLAIMER = "Screening hint only, not a diagnosis. Talk to a neurologist about any concern."
BARS = ("wobble", "wobble_peak", "direction_flips", "spacing_irregularity")


def level(p):
    if p < 0.35:
        return "low", "#2e7d32"
    if p < 0.65:
        return "unclear", "#ef6c00"
    return "elevated", "#c62828"


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def bars(ax, r):
    items = [f for f in r["findings"] if f["ratio"] is not None and f["name"] in BARS]
    names = [f["label"] for f in items]
    ax.barh(names, [f["ratio"] for f in items], color=["#c62828" if f["flag"] else "#78909c" for f in items])
    ax.scatter([f["healthy_range"][1] / f["healthy_median"] for f in items], names,
               marker="|", s=400, color="k", label="90% of healthy people are below this")
    ax.axvline(1, ls="--", color="#2e7d32", label="typical healthy = 1")
    ax.invert_yaxis()
    ax.set_xlabel("compared with typical healthy drawing (x times)")


def report(page, res, out):
    sp = res["spirals"]
    ln = res.get("lines", [])
    n = len(sp)
    extra = 1 if ln else 0
    fig = plt.figure(figsize=(15, 4.2 * n + 4.5 + 3.8 * extra))
    gs = fig.add_gridspec(n + 1 + extra, 3, height_ratios=[1.1] + [1] * n + [0.9] * extra,
                          width_ratios=[1, 1, 1.3])

    top = fig.add_subplot(gs[0, :])
    vis = page.copy()
    for i, s in enumerate(sp):
        x0, y0, x1, y1 = s["box"]
        t = max(3, page.shape[1] // 250)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (40, 40, 200), t)
        cv2.putText(vis, str(i + 1), (x0 + 2 * t, y0 + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, t / 2.5, (40, 40, 200), t)
    for j, l in enumerate(ln):
        x0, y0, x1, y1 = l["box"]
        t = max(2, page.shape[1] // 400)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (200, 120, 0), t)
        cv2.putText(vis, f"L{j + 1}", (x1 + 2 * t, y1), cv2.FONT_HERSHEY_SIMPLEX, t / 2.5, (200, 120, 0), t)
    top.imshow(rgb(vis))
    top.set_title(("Spirals (red) and lines (blue) found on the page" if ln else "Spirals found on the page") if not res["whole_image"] else "No separate spiral found: whole picture used")
    top.axis("off")

    for i, s in enumerate(sp):
        lv, col = level(s["prob"])
        a0, a1, a2 = (fig.add_subplot(gs[i + 1, j]) for j in range(3))
        a0.imshow(rgb(s["crop"]))
        a0.set_title(f"Spiral {i + 1}: {s['prob']:.0%} ({lv})", color=col, fontweight="bold")
        a1.imshow(s["render"], cmap="gray")
        if s["heatmap"] is not None:
            a1.imshow(cv2.resize(s["heatmap"], s["render"].shape[::-1]), cmap="jet", alpha=0.45)
        a1.set_title(f"Clean drawing + where the CNN looked (CNN {s['prob_cnn']:.0%})")
        for a in (a0, a1):
            a.axis("off")
        bars(a2, s)
        a2.set_title(f"Measurements ({s['prob_features']:.0%})")
        if i == n - 1:
            a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=2, frameon=False)

    if ln:
        ax = fig.add_subplot(gs[n + 1, :])
        for j, l in enumerate(ln):
            c, m = l["curve"], l["measurements"]
            # The curve is in the line's own box, in working-size pixels.
            # Put it back where it is on the page, same scale both ways.
            x0, y0, x1, _ = l["box"]
            k = len(c["x"]) / max(x1 - x0, 1)    # working px per image px
            X, ox, oy = c["x"] - c["x"][0], x0 * k, y0 * k
            ax.plot(X + ox, c["y"] + oy, lw=1.2,
                    label=f"L{j + 1}: wobble {m['wobble']:.1f}, wander {m['wander']:.1f}, flips {m['direction_flips']:.1f}")
            ax.plot(X + ox, c["straight"] + oy, color="#2e7d32", ls="--", lw=0.8)
        ax.set_aspect("equal", adjustable="datalim")   # true scale: no stretching
        ax.invert_yaxis()                               # page coordinates: down is down
        ax.set_yticks([])
        ax.set_xlabel("across the page (px), true scale   -   dashed = best straight line through each line")
        ax.set_title("Straight-line test: measured only. No training data for lines yet, so no score.", color="#555")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9, frameon=False)

    lv, col = level(res["prob"])
    fig.suptitle(f"Tremor signs: {res['prob']:.0%} ({lv})" + (f"  -  average of {n} spirals" if n > 1 else ""),
                 color=col, fontsize=16, fontweight="bold")
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(out, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out")
    a = ap.parse_args()
    path = Path(a.image)
    out = Path(a.out) if a.out else path.with_name(path.stem + "_report.png")

    page = cv2.imread(str(path), cv2.IMREAD_COLOR)
    res = Analyzer().run_page(page)
    lv, _ = level(res["prob"])
    n = len(res["spirals"])
    print(f"Tremor signs: {res['prob']:.0%} ({lv})" + (f" - average of {n} spirals" if n > 1 else ""))
    if res["whole_image"]:
        print("  (no separate spiral shape found on the page; the whole picture was used)")
    for i, s in enumerate(res["spirals"]):
        print(f"\nSpiral {i + 1}: {s['prob']:.0%}   CNN {s['prob_cnn']:.0%} · measurements {s['prob_features']:.0%}"
              f"   ink: {'blue pen, template removed' if s['ink_mode'] == 'colour' else 'dark pen/pencil'}")
        for f in s["findings"]:
            print(("  ! " if f["flag"] else "  - ") + f["text"])
    if res.get("lines"):
        print("\nStraight lines (measured only, not scored: no training data for lines yet)")
        for j, l in enumerate(res["lines"]):
            m = l["measurements"]
            print(f"  L{j + 1}: wobble {m['wobble']:.1f}   wander {m['wander']:.1f}   direction flips {m['direction_flips']:.1f} /100px")
    report(page, res, out)
    print(f"\nReport image: {out}")
    print(DISCLAIMER)
