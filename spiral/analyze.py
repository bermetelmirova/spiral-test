"""One call that runs the whole pipeline on a picture and explains the result.

    a = Analyzer()            # loads models/ once
    r = a.run("photo.jpg")    # or a BGR numpy image
    r["prob"]                 # combined P(patient), 0..1
    r["prob_cnn"], r["prob_features"]
    r["heatmap"]              # 224x224 Grad-CAM, 0..1 (where the CNN looked)
    r["findings"]             # plain-language list, measurement vs healthy people

    p = a.run_page("sheet.jpg")   # full page: finds each spiral, checks each
    p["prob"], p["spirals"]       # combined score, per-spiral results
"""

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from . import cnn, features, lines, locate, preprocess

MODELS = Path(__file__).resolve().parent.parent / "models"

# Which direction is "less typical of healthy people" for each measurement.
# None = no clear direction, shown for information only.
WORSE = {"wobble": "high", "wobble_peak": "high", "direction_flips": "high",
         "spacing_irregularity": "high", "roundness": "low",
         "spacing_trend": None, "loops": None}
LABELS = {"wobble": "Line wobble (tremor)", "wobble_peak": "Strongest wobbles",
          "direction_flips": "Bending direction flips", "spacing_irregularity": "Uneven loop spacing",
          "roundness": "Roundness", "spacing_trend": "Loop spacing trend", "loops": "Number of loops"}


class Analyzer:
    def __init__(self, model_dir=MODELS, use_cnn=True):
        self.lr = joblib.load(model_dir / "features_lr.joblib")
        self.ref = json.loads((model_dir / "healthy_reference.json").read_text())
        self.dev = cnn.device()
        self.cnns = cnn.load_ensemble(model_dir, self.dev) if use_cnn else []

    def cam(self, render):
        """Grad-CAM for 'patient', averaged over the ensemble. Run on CPU for stability."""
        x = cnn._norm(cnn.to_tensor(render)).unsqueeze(0)
        maps = []
        for m in self.cnns:
            mc = cnn.build(pretrained=False)
            mc.load_state_dict(m.state_dict())
            mc.eval()
            with GradCAM(model=mc, target_layers=[mc.layer4[-1]]) as gc:
                maps.append(gc(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0])
        h = np.mean(maps, 0)
        return h / h.max() if h.max() > 0 else h

    def findings(self, feats):
        out = []
        for n, direction in WORSE.items():
            v, r = feats[n], self.ref[n]
            item = dict(name=n, label=LABELS[n], value=v, healthy_median=r["median"],
                        healthy_range=(r["p10"], r["p90"]), ratio=v / r["median"] if r["median"] else None)
            if direction == "high":
                item["flag"] = v > r["p90"]
                item["text"] = (f"{LABELS[n]}: {v / r['median']:.1f}x the typical healthy value"
                                + (" (higher than 90% of healthy people)" if item["flag"] else " (within the healthy range)"))
            elif direction == "low":
                item["flag"] = v < r["p10"]
                item["text"] = (f"{LABELS[n]}: {v:.2f} (healthy typical {r['median']:.2f})"
                                + (" - more squashed than 90% of healthy people" if item["flag"] else ""))
            else:
                item["flag"] = False
                item["text"] = f"{LABELS[n]}: {v:.2f} (healthy typical {r['median']:.2f})"
            out.append(item)
        return out

    def run(self, image, with_cam=True):
        pre = preprocess.process(image)
        feats = features.compute(pre["mask"])
        x = np.array([[feats[n] for n in features.MODEL_NAMES]])
        p_feat = float(self.lr.predict_proba(x)[0, 1])
        p_cnn = float(cnn.predict(self.cnns, [pre["render"]], self.dev)[0]) if self.cnns else None
        prob = p_feat if p_cnn is None else (p_feat + p_cnn) / 2
        return dict(prob=prob, prob_cnn=p_cnn, prob_features=p_feat,
                    render=pre["render"], ink_mode=pre["mode"], features=feats,
                    findings=self.findings(feats),
                    heatmap=self.cam(pre["render"]) if (with_cam and self.cnns) else None)

    def run_page(self, image, with_cam=True):
        """Whole page or photo: find every spiral, check each, then combine.

        Returns dict(prob, spirals=[run() result + box + crop], whole_image=bool,
                     lines=[dict(box, measurements, curve)]  # straight-line test, unscored).
        If no spiral shape is found, the whole picture is treated as one spiral.
        """
        img = cv2.imread(str(image), cv2.IMREAD_COLOR) if not isinstance(image, np.ndarray) else image
        if img is None:
            raise ValueError(f"cannot read image: {image}")
        found = locate.crops(img)
        whole = not found
        if whole:
            found = [((0, 0, img.shape[1], img.shape[0]), img)]
        spirals = []
        for box, crop in found:
            try:
                r = self.run(preprocess.load(crop), with_cam=with_cam)
            except ValueError:   # a box with no usable ink
                continue
            spirals.append(dict(r, box=box, crop=crop))
        if not spirals:
            raise ValueError("no spiral drawing found; try cropping the photo to the spiral")
        prob = float(np.mean([s["prob"] for s in spirals]))

        # Straight-line test (e.g. Drawing C), measured only: no training data yet.
        found_lines = []
        if not whole:
            for ln in lines.find_lines(img, exclude=[s["box"] for s in spirals]):
                m, curve = lines.measure(ln["mask"])
                found_lines.append(dict(box=ln["box"], measurements=m, curve=curve))
        return dict(prob=prob, spirals=spirals, whole_image=whole, lines=found_lines)


def phone_like(img, rng):
    """Make a clean scan look like a quick phone photo: tilt, shadow, warm
    light, blur, noise and JPEG. Used to test robustness, not for training."""
    import cv2
    h, w = img.shape[:2]
    # perspective tilt
    d = 0.08 * min(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-d, d, src.shape)).astype(np.float32)
    paper = tuple(int(c) for c in np.median(img.reshape(-1, 3), 0))
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    f = img.astype(np.float32)
    # shadow: brightness falls off across the page
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    g = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    f *= (1 - rng.uniform(0.2, 0.45) * g)[..., None]
    # warm indoor light and overall exposure
    f *= np.array([rng.uniform(0.8, 0.95), rng.uniform(0.92, 1.0), 1.0]) * rng.uniform(0.8, 1.05)
    img = np.clip(f, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 85))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
