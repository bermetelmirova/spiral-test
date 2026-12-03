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

DETECT_SIZE = 1800  # px, longest side used to find the pen ink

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
    # Find the ink at up to twice the working size. A thin, faint pen line
    # (~2 px) shrunk to 900 px gets averaged with the white paper, loses its
    # colour and breaks into short pieces that are too short to count.
    h0, w0 = img.shape[:2]
    sd = min(1.0, DETECT_SIZE / max(h0, w0))
    big = cv2.resize(img, (round(w0 * sd), round(h0 * sd)), interpolation=cv2.INTER_AREA) if sd < 1 else img
    ink, mode = extract_ink(big, fill_template=False)
    if mode != "colour":
        # Without a coloured pen we can't tell the drawn line from printed
        # bars or text reliably, so only coloured pen lines are measured.
        return []
    # Back to the working size, keeping every inked pixel, so the
    # measurements stay on the same scale as before.
    ink = cv2.resize(ink.astype(np.uint8) * 255, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 0
    for x0, y0, x1, y1 in exclude:
        ink[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)] = False

    h, w = ink.shape
    # Join small gaps first, but not lines above/below.
    joined = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, max(15, w // 30)), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = []
    for chain in _chain_pieces(lab, stats, w):
        x0 = min(stats[i, 0] for i in chain)
        y0 = min(stats[i, 1] for i in chain)
        x1 = max(stats[i, 0] + stats[i, 2] for i in chain)
        y1 = max(stats[i, 1] + stats[i, 3] for i in chain)
        bw, bh = x1 - x0, y1 - y0
        if bw < 0.35 * w or bh > 0.15 * bw:
            continue  # not long and flat: text, spirals, dots
        mask = np.isin(lab[y0:y1, x0:x1], chain) & ink[y0:y1, x0:x1]
        box = tuple(int(round(v / s)) for v in (x0, y0, x1, y1))
        out.append(dict(box=box, mask=mask))
    return sorted(out, key=lambda d: d["box"][1])


def _end_heights(lab, i, x, bw):
    """Height of piece i at its left and right ends (mean row of its pixels
    in the first and last few columns)."""
    piece = lab[:, x:x + bw] == i
    k = max(1, min(4, bw // 4))
    left, right = np.nonzero(piece[:, :k])[0], np.nonzero(piece[:, -k:])[0]
    return float(left.mean()), float(right.mean())


def _chain_pieces(lab, stats, w):
    """A faint pen line breaks into pieces with gaps too long to close.
    Chain pieces left to right: a piece continues a line when it starts
    after the line's current end (a little overlap allowed), not too far
    away, and at about the same height. Returns lists of component labels."""
    pieces = []
    for i in range(1, len(stats)):
        x, y, bw, bh, area = stats[i]
        if area < 4 or bh > 3 * max(bw, 1) or bh > 0.15 * w:
            continue  # specks, vertical marks, big blobs
        yl, yr = _end_heights(lab, i, x, bw)
        pieces.append((x, x + bw, yl, yr, i))
    pieces.sort()

    max_gap, overlap = 0.15 * w, 0.03 * w
    chains = []  # dict(ids, end_x, end_y)
    for x0, x1, yl, yr, i in pieces:
        best, best_cost = None, None
        for c in chains:
            gap = x0 - c["end_x"]
            if gap < -overlap or gap > max_gap:
                continue
            # Allow more height change across a longer gap (the line may drift).
            dy = abs(yl - c["end_y"])
            if dy > 0.012 * w + 0.08 * max(gap, 0):
                continue
            cost = dy + 0.05 * max(gap, 0)
            if best_cost is None or cost < best_cost:
                best, best_cost = c, cost
        if best is None:
            chains.append(dict(ids=[i], end_x=x1, end_y=yr))
        else:
            best["ids"].append(i)
            if x1 > best["end_x"]:
                best["end_x"], best["end_y"] = x1, yr
    return [c["ids"] for c in chains]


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
