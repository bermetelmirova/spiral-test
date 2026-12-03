"""Find the spirals on a full page (test sheet, photo of a form, etc.).

A page may hold handwriting, ID numbers, instructions, other tests (lines,
waves) and one or more spirals. We only want the spirals.

Method: mark everything that isn't paper, join nearby marks into shapes,
and keep the shapes that look like a spiral:
  - big enough (at least 12% of the page's shorter side)
  - roughly as wide as tall (text lines and bar rows are wide and flat)
  - mostly empty inside its box (a curve, not a filled block or label)
  - drawn all the way around its centre
  - a ray from the centre crosses the line at least twice (a spiral, not a
    single circle or a dot)

Returns boxes in the coordinates of the image passed in.
"""

import cv2
import numpy as np

from .preprocess import flatten_background


def _marks(img):
    flat = flatten_background(img)
    dark = 255 - cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    return dark > 50


def _crossings(comp, cy, cx, rmax):
    """Median number of times rays from the centre enter the line."""
    counts = []
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        r = np.arange(2, rmax)
        ys = np.clip((cy + r * np.sin(a)).astype(int), 0, comp.shape[0] - 1)
        xs = np.clip((cx + r * np.cos(a)).astype(int), 0, comp.shape[1] - 1)
        v = comp[ys, xs].astype(np.int8)
        counts.append(int(np.sum(np.diff(v) == 1)))
    return float(np.median(counts))


def _angular_coverage(comp, cy, cx):
    ys, xs = np.nonzero(comp)
    ang = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360) % 360
    return len(np.unique((ang // 10).astype(int))) / 36


def find_spirals(img, debug=False):
    """img: BGR image of any size. Returns a list of (x0, y0, x1, y1) boxes,
    ordered top-to-bottom then left-to-right, each with a margin."""
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    s = min(s, 1.0)
    sh, sw = small.shape[:2]

    marks = _marks(small)
    # Join the strokes of one drawing (pen line + template) into one shape,
    # without merging separate drawings or lines of text far apart.
    k = max(5, round(0.012 * min(sh, sw)))
    joined = cv2.morphologyEx(marks.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    boxes, info = [], []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        reason = None
        if max(bw, bh) < 0.12 * min(sh, sw):
            reason = "small"
        elif not 0.6 <= bw / bh <= 1.65:
            reason = "not square-ish"
        else:
            # Measured on the raw strokes: closing can fill a tight spiral solid.
            comp = (lab[y:y + bh, x:x + bw] == i) & marks[y:y + bh, x:x + bw]
            cy, cx = bh / 2, bw / 2
            if comp.mean() > 0.35:
                reason = "filled"
            elif _angular_coverage(comp, cy, cx) < 0.85:
                reason = "not all round"
            elif _crossings(comp, cy, cx, int(max(bw, bh) / 2)) < 2:
                reason = "not a spiral"
        info.append((x, y, bw, bh, reason or "SPIRAL"))
        if reason is None:
            m = 0.12 * max(bw, bh)  # margin: the pen line may stray outside
            x0, y0 = max(0, x - m), max(0, y - m)
            x1, y1 = min(sw, x + bw + m), min(sh, y + bh + m)
            boxes.append(tuple(int(round(v / s)) for v in (x0, y0, x1, y1)))

    # Reading order: rows top to bottom, then left to right.
    boxes.sort(key=lambda b: (round(b[1] / (0.25 * h)), b[0]))
    if debug:
        return boxes, [i for i in info if i[2] * i[3] > 0.0005 * sh * sw]
    return boxes


def crops(img):
    """Return [(box, crop_image)] for every spiral found on the page."""
    return [(b, img[b[1]:b[3], b[0]:b[2]]) for b in find_spirals(img)]
