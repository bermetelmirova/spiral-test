"""Straight-line test (e.g. "Drawing C": draw a line from dot to dot).

Finds the pen lines on a page and measures how much they wobble.

IMPORTANT: there is no training data for this test yet, so these are
measurements only, not a learned healthy/patient score.

Measurements (all relative to the line's own length, so photo size doesn't matter):
  wobble          small fast up-and-down movement (tremor), per mille of length
  wander          how far the line drifts from a straight line overall, per mille
  direction_flips how often the line switches between going up and going down, per 100 px
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .preprocess import extract_ink, load

LINE_FEATURES = {
    "wobble": "Small fast up-and-down movement (tremor), in thousandths of the line length.",
    "wander": "How far the line drifts away from a straight line overall, in thousandths of its length.",
    "direction_flips": "How often the line switches between going up and going down, per 100 px.",
}


def find_lines(img, exclude=()):
    """img: BGR page. exclude: boxes (x0, y0, x1, y1) in img coordinates to
    ignore, e.g. the spirals. Returns [dict(box, mask)] top to bottom, where
    box is in img coordinates and mask is the line's ink inside the box."""
    small = load(img)
    s = small.shape[1] / img.shape[1]
    ink, mode = extract_ink(small, fill_template=False)
    if mode != "colour":
        # Without a coloured pen we can't tell the drawn line from printed
        # bars or text reliably, so only coloured pen lines are measured.
        return []
    ink = ink.copy()
    for x0, y0, x1, y1 in exclude:
        ink[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)] = False

    h, w = ink.shape
    # Join the pieces of one line left-to-right, but not lines above/below.
    joined = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, max(15, w // 30)), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if bw < 0.35 * w or bh > 0.15 * bw:
            continue  # not long and flat: text, spirals, dots
        mask = (lab[y:y + bh, x:x + bw] == i) & ink[y:y + bh, x:x + bw]
        box = tuple(int(round(v / s)) for v in (x, y, x + bw, y + bh))
        out.append(dict(box=box, mask=mask))
    return sorted(out, key=lambda d: d["box"][1])


def measure(mask):
    """mask: bool ink of one roughly horizontal line. Returns (measurements, curve)."""
    cols = np.nonzero(mask.any(0))[0]
    ys = np.array([np.nonzero(mask[:, c])[0].mean() for c in cols])
    # Fill missing columns (small gaps in the line) by interpolation.
    xs = np.arange(cols.min(), cols.max() + 1)
    y = np.interp(xs, cols, ys)
    L = len(xs)

    # The intended path: a straight line through the drawing.
    a, b = np.polyfit(xs, y, 1)
    straight = a * xs + b
    fine = gaussian_filter1d(y, 1.5)                    # remove pixel noise
    coarse = gaussian_filter1d(y, max(4, L / 60))       # slow drift
    wobble = np.abs(fine - coarse).mean() / L * 1000
    wander = np.abs(coarse - straight).mean() / L * 1000

    slope = np.gradient(gaussian_filter1d(y, 2))
    sgn = np.sign(slope[np.abs(slope) > 0.05])
    flips = 100 * np.sum(sgn[1:] != sgn[:-1]) / L

    return (dict(wobble=float(wobble), wander=float(wander), direction_flips=float(flips)),
            dict(x=xs, y=y, straight=straight, coarse=coarse))
