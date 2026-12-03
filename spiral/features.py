"""Measurements a doctor can read, computed from the cleaned 512x512 ink mask.

Each measurement has a plain-language name and description (FEATURES) that the
report shows. All of them are scale-free: they compare the drawing with
itself, so they don't depend on photo size or distance.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize

FEATURES = {
    "wobble": "Small fast wiggles along the line (tremor). Median distance between the line and a smoothed copy of it.",
    "wobble_peak": "The strongest wiggles (90th percentile of the same distance).",
    "direction_flips": "How often the line flips from bending one way to the other, per 100 px. A smooth spiral always bends the same way.",
    "spacing_irregularity": "How uneven the gaps between neighbouring loops are (coefficient of variation).",
    "spacing_trend": "Whether the loops get tighter or wider toward the outside (slope). Negative = tighter outside.",
    "roundness": "Short side divided by long side of the drawing. 1 = round, lower = squashed or slanted.",
    "loops": "Typical number of times a line from the centre crosses the drawing.",
    "thickness_variation": "How much the line thickness changes along the stroke (pressure control).",
}
NAMES = list(FEATURES)
# Used by the model. Thickness is left out: it depends on the pen and on how
# much of the printed template got mixed in, not on the hand (in NewHandPD it
# even points the wrong way), and phone photos blur it.
MODEL_NAMES = [n for n in NAMES if n != "thickness_variation"]


def _contours(skel):
    """Outlines of the line redrawn at a fixed thickness, so pen width doesn't matter."""
    thick = cv2.dilate(skel.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cs, _ = cv2.findContours(thick, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float64) for c in cs if len(c) >= 80]


def _wobble_and_flips(contours):
    resid, flips, length = [], 0, 0.0
    for c in contours:
        fine = gaussian_filter1d(c, 2, axis=0, mode="wrap")     # removes pixel noise
        coarse = gaussian_filter1d(c, 12, axis=0, mode="wrap")  # the intended path
        resid.append(np.linalg.norm(fine - coarse, axis=1))

        d = np.gradient(gaussian_filter1d(c, 4, axis=0, mode="wrap"), axis=0)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        curv = gaussian_filter1d(np.gradient(heading), 2, mode="wrap")
        s = np.sign(curv[np.abs(curv) > 0.01])
        flips += int(np.sum(s[1:] != s[:-1]))
        length += len(c)
    r = np.concatenate(resid) if resid else np.zeros(1)
    return float(np.median(r)), float(np.percentile(r, 90)), 100 * flips / max(length, 1)


def _radial(skel):
    """Cast rays from the centre and measure where they cross the line."""
    ys, xs = np.nonzero(skel)
    cy, cx = ys.mean(), xs.mean()
    r = np.hypot(ys - cy, xs - cx)
    ang = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360) % 360
    bins = (ang // 5).astype(int)  # 72 rays of 5 degrees

    spacings, mid_r, counts = [], [], []
    for b in range(72):
        rr = np.sort(r[bins == b])
        if len(rr) == 0:
            continue
        # Pixels close together belong to the same crossing.
        groups = np.split(rr, np.where(np.diff(rr) > 8)[0] + 1)
        cross = np.array([g.mean() for g in groups])
        counts.append(len(cross))
        if len(cross) >= 2:
            sp = np.diff(cross)
            spacings.extend(sp)
            mid_r.extend((cross[1:] + cross[:-1]) / 2)

    spacings, mid_r = np.array(spacings), np.array(mid_r)
    if len(spacings) < 10:
        return 0.0, 0.0, float(np.median(counts) if counts else 0)
    irregular = spacings.std() / spacings.mean()
    # Slope of spacing against radius, both relative to their means: scale-free.
    trend = np.polyfit(mid_r / mid_r.mean(), spacings / spacings.mean(), 1)[0]
    return float(irregular), float(trend), float(np.median(counts))


def compute(mask):
    """mask: 512x512 bool ink. Returns dict of the measurements in NAMES."""
    skel = skeletonize(mask)
    wob, wob_peak, flips = _wobble_and_flips(_contours(skel))
    irregular, trend, loops = _radial(skel)

    ys, xs = np.nonzero(mask)
    ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
    roundness = float(np.sqrt(ev[0] / ev[1]))

    width = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)[skel]
    thick_var = float(width.std() / width.mean()) if width.size else 0.0

    return dict(wobble=wob, wobble_peak=wob_peak, direction_flips=flips,
                spacing_irregularity=irregular, spacing_trend=trend,
                roundness=roundness, loops=loops, thickness_variation=thick_var)
