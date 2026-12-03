"""Turn any spiral picture (scan or phone photo) into a clean, standard drawing.

Every image goes through the same steps, in training and in the app:

1. flatten the background, removing shadows and uneven light
2. extract the person's own ink:
     - if there is coloured (blue) ink, keep only that. This drops the black
       printed template used by HandPD/NewHandPD.
     - otherwise (pencil or black pen, e.g. Kaggle), keep the dark strokes
3. remove specks, crop to the drawing and pad it to a square
4. outputs:
     mask   512x512 bool, ink = True (for the measurements)
     render 224x224 uint8, black line of fixed thickness on white (for the CNN)

Redrawing the line at a fixed thickness hides differences between pens,
scanners and paper, so the model has to look at the shape of the line itself.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize

MASK_SIZE = 512
CNN_SIZE = 224


def load(path):
    """Read a file (or take a BGR array) and shrink it to at most 900 px."""
    img = path if isinstance(path, np.ndarray) else cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    # Work at a consistent resolution: big phone photos are slow and noisy.
    h, w = img.shape[:2]
    s = 900 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def flatten_background(img):
    """Divide out the paper's brightness so shadows and gradients disappear."""
    k = max(31, (min(img.shape[:2]) // 8) | 1)
    # Closing removes thin dark lines, leaving an estimate of the bare paper.
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    flat = img.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 255
    return np.clip(flat, 0, 255).astype(np.uint8)


def extract_ink(img, fill_template=True):
    """Return (bool mask of the person's ink, mode) where mode is 'colour' or 'dark'.

    fill_template=False returns the visible coloured pen only (used for the
    straight-line test, where printed bars must never be joined to the pen)."""
    flat = flatten_background(img)
    f = flat.astype(np.int16)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    blueness = B - (R + G) // 2
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.int16)
    darkness = 255 - gray

    bd = blueness - np.median(blueness)          # blueness relative to the paper
    marked = darkness > 15                         # anything that is not bare paper
    # Pens differ (dark blue vs pale blue), so pick the colour threshold per
    # image: Otsu between "grey/black" and "blue" among the marked pixels.
    vals = np.clip(bd[marked] + 128, 0, 255).astype(np.uint8)
    otsu = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] - 128 if vals.size else 15
    thr = float(np.clip(0.7 * otsu, 12, 20))
    colour = (bd > thr) & marked
    colour = cv2.morphologyEx(colour.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

    if colour.mean() > 0.003:
        # Phone/JPEG colour bleeding gives the black template a faint blue
        # edge. A blue piece lying almost entirely on the template line is
        # that fringe, not pen. (Real pen drawn on the template is restored by
        # the gap filling below, since it connects to the rest of the pen line.)
        dark_print = (darkness > 80) & (bd <= thr)
        band = cv2.dilate(dark_print.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(colour.astype(np.uint8), connectivity=8)
        on_band = np.bincount(lab[band], minlength=n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
        # Fringe pieces are small. If "fringe" would be most of the blue ink,
        # the person traced right on the template: keep everything.
        small = stats[:, cv2.CC_STAT_AREA] < 0.002 * colour.size
        fringe = (on_band > 0.8) & small
        fringe[0] = False
        if stats[fringe, cv2.CC_STAT_AREA].sum() < 0.3 * colour.sum():
            colour = colour & ~fringe[lab]
        if not fill_template:
            return colour, "colour"

        # Where the pen runs on top of the printed template the ink is hidden.
        template = (darkness > 80) & ~colour
        # 1) template pixels touching the pen (within 2 px) were drawn over.
        #    Kept tight so a pen running just beside the template doesn't
        #    pull the template in as a second line.
        touch = cv2.dilate(colour.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        ink = colour | (template & touch)
        # 2) short uncovered stretches of template between inked parts were
        #    drawn over too (long stretches = the person strayed from it).
        #    Measured along the template's 1-px centre line, so a strip along
        #    one edge of a wide template line can't join all gaps into one.
        centre = skeletonize(template)
        near2 = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        rest = (centre & ~near2).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        max_len = 0.15 * max(img.shape[:2])
        # A hidden stretch bridges two inked parts, so it touches the ink at
        # both ends. Letters, dots and other print touch it nowhere (or once).
        # If the pen is visible running alongside a template stretch, the pen
        # wasn't hidden there: the template is just next to it. Don't fill.
        # Alongside = the pen stays close along the whole (longish) stretch;
        # in a real hidden gap the pen is only close at the two ends.
        pen_dist = cv2.distanceTransform((~colour).astype(np.uint8), cv2.DIST_L2, 3)
        side = 0.02 * max(img.shape[:2])
        keep = np.zeros(n, bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= max_len:   # 1-px line: area = length
                continue
            x, y, w, h = stats[i, :4]
            x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), x + w + 2, y + h + 2
            piece = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
            length = stats[i, cv2.CC_STAT_AREA]
            if length > 3 * side and pen_dist[y0:y1, x0:x1][piece > 0].max() < side:
                continue
            contact = cv2.dilate(piece, np.ones((3, 3), np.uint8)).astype(bool) & near2[y0:y1, x0:x1]
            keep[i] = cv2.connectedComponents(contact.astype(np.uint8))[0] - 1 >= 2
        fill = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return ink | fill, "colour"

    # Pencil or black pen: threshold the darkness (Otsu, but never below 30).
    d = np.clip(darkness, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(cv2.GaussianBlur(d, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return d > max(30, t), "dark"


def clean(mask):
    """Keep the connected pieces of ink that are big enough to be drawing, not dust."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m > 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(30, 0.02 * areas.max())
    return keep[lab]


def crop_square(mask, size, margin=0.06):
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        raise ValueError("no drawing found in the image")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * margin))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.zeros((side, side), np.uint8)
    sy0, sx0 = cy - side // 2, cx - side // 2
    # Copy the part of the bounding square that lies inside the image.
    iy0, ix0 = max(sy0, 0), max(sx0, 0)
    iy1, ix1 = min(sy0 + side, mask.shape[0]), min(sx0 + side, mask.shape[1])
    canvas[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = mask[iy0:iy1, ix0:ix1]
    # Thicken a little first so thin pale lines survive downscaling, and merge
    # ink that runs side by side with the template into one stroke.
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
    return cv2.resize(canvas * 255, (size, size), interpolation=cv2.INTER_AREA) > 40


def render(mask512, thickness=5, size=CNN_SIZE):
    """Black line of fixed thickness on white, from the skeleton of the ink."""
    skel = skeletonize(mask512)
    line = cv2.dilate(skel.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness)))
    img = 255 - line * 255
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def process(path_or_img):
    """Full pipeline. Returns dict(mask=512 bool, render=224 uint8, mode=str)."""
    img = load(path_or_img) if not isinstance(path_or_img, np.ndarray) else path_or_img
    ink, mode = extract_ink(img)
    mask = crop_square(clean(ink), MASK_SIZE)
    return dict(mask=mask, render=render(mask), mode=mode)
