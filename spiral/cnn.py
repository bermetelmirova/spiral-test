"""Pretrained ResNet-18 (ImageNet) with a new 2-class head, plus augmentation."""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import v2 as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(pretrained=True):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 2))
    return m


def random_gaps(render, rng, max_gaps=6):
    """Erase a few short pieces of the line, so a broken line isn't a clue to
    which dataset (or pen) the drawing came from."""
    img = render.copy()
    ys, xs = np.nonzero(img < 128)
    for _ in range(rng.integers(0, max_gaps + 1)):
        if len(xs) == 0:
            break
        i = rng.integers(len(xs))
        cv2.circle(img, (int(xs[i]), int(ys[i])), int(rng.integers(3, 8)), 255, -1)
    return img


_train_tf = T.Compose([
    T.RandomRotation(180, fill=1.0),               # a spiral has no "up"
    T.RandomHorizontalFlip(),
    T.RandomPerspective(0.15, p=0.5, fill=1.0),    # phone held at an angle
    T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
    T.RandomApply([T.GaussianBlur(3, (0.1, 1.0))], p=0.3),
])
_norm = T.Normalize(MEAN, STD)


def to_tensor(render):
    """uint8 224x224 grey -> float tensor 3x224x224 in [0, 1]."""
    return torch.from_numpy(render).float().div(255).unsqueeze(0).repeat(3, 1, 1)


class Renders(torch.utils.data.Dataset):
    def __init__(self, renders, labels, train, seed=0):
        self.r, self.y, self.train = renders, labels, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        img = self.r[i]
        if self.train:
            img = random_gaps(img, self.rng) if self.rng.random() < 0.7 else img
            x = _train_tf(to_tensor(img))
        else:
            x = to_tensor(img)
        return _norm(x), int(self.y[i])


def predict(models_, renders, dev, flip_tta=True):
    """Average P(patient) over an ensemble of models (and a flipped copy)."""
    x = torch.stack([_norm(to_tensor(r)) for r in renders]).to(dev)
    out = []
    with torch.no_grad():
        for m in models_:
            m.eval()
            p = m(x).softmax(1)[:, 1]
            if flip_tta:
                p = (p + m(x.flip(3)).softmax(1)[:, 1]) / 2
            out.append(p.cpu().numpy())
    return np.mean(out, 0)


def load_ensemble(model_dir, dev):
    ms = []
    for f in sorted(model_dir.glob("cnn_fold*.pt")):
        m = build(pretrained=False)
        m.load_state_dict(torch.load(f, map_location="cpu"))
        ms.append(m.to(dev).eval())
    if not ms:
        raise FileNotFoundError(f"no cnn_fold*.pt in {model_dir}; run scripts/train_cnn.py")
    return ms
