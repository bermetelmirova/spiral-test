# Spiral test: Parkinson's tremor screening from a photo

Draw a spiral, take a photo, and get a score with an explanation. Image only:
no tablet or special pen. **Research prototype, not a diagnosis.**

## How it works

```
photo ─► preprocess ─► clean drawing (224 px, fixed line width) ─► CNN (ResNet-18, 5-model ensemble) ─┐
          │                                                         └► Grad-CAM heatmap: where it looked ├─► average ─► score + explanation
          └► ink mask (512 px) ─► measurements (wobble, flips, spacing…) ─► logistic regression ────────┘
```

1. **Preprocess** (`spiral/preprocess.py`): flatten shadows, then extract the
   person's own ink. With a blue pen on a printed template, the black template
   is removed and the short stretches where the pen was hidden under it are
   filled back in. With pencil or a black pen, the dark strokes are kept. The
   ink is cropped, and the line is redrawn at a fixed thickness, so all datasets,
   pens and cameras look alike.
2. **Measurements** (`spiral/features.py`): line wobble (tremor), how often the
   bending direction flips, loop spacing, roundness and similar. They are
   compared with healthy people for the explanation.
3. **CNN** (`spiral/cnn.py`): ImageNet-pretrained ResNet-18, fine-tuned on the
   clean drawings. Augmentation includes rotation, tilt, blur and random gaps
   in the line.
4. **Combined score** = average of the CNN and the measurements model.
5. **Full test sheets** (`spiral/locate.py`): on a whole page, each spiral is
   found by shape (big, roughly round, wraps around its centre, has several
   loops). Each is checked separately and the scores are averaged. Text, ID
   numbers and other tests on the page are ignored.
6. **Straight-line test** (`spiral/lines.py`): pen lines like "Drawing C" are
   found and their wobble, drift and direction flips are measured. There's
   **no training data for lines yet**, so they are measured, not scored.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/make_split.py       # data/raw -> data/split (by person)
.venv/bin/python scripts/build_cache.py      # preprocess + measure all images
.venv/bin/python scripts/train_features.py   # measurements model (seconds)
.venv/bin/python scripts/train_cnn.py        # CNN ensemble (~10 min on Apple Silicon)
.venv/bin/python scripts/evaluate.py         # final test-set check, run once
.venv/bin/python scripts/predict.py photo.jpg   # check one picture -> photo_report.png
.venv/bin/python app.py                      # web page at http://localhost:7860 (English / Русский)
```

The datasets (`data/`) and the CNN weights (`models/cnn_fold*.pt`, 5 × 45 MB)
are not in this repository. Download the datasets as described in
`data/README.md` and run the steps above to rebuild them.

## Results (held-out test: 146 drawings from 38 people never seen in training)

| model | AUC | balanced acc. | sensitivity | specificity | AUC on simulated phone photos |
|---|---|---|---|---|---|
| CNN | 0.91 | 0.80 | 0.77 | 0.83 | 0.89 |
| measurements | 0.84 | 0.74 | 0.77 | 0.70 | 0.85 |
| combined | 0.89 | 0.79 | 0.80 | 0.77 | 0.88 |

Small test set: treat these as ±0.05. The phone photos are simulated (tilt,
shadow, warm light, blur, JPEG); real phone photos are still needed. Full
numbers are in `models/test_results.json`.

## Tips for the photo

- Use a **blue pen** if you draw on a printed template, so the template can be
  separated from your line. On blank paper any dark pen or pencil works.
- Fill the frame with the drawing, photograph from straight above, and avoid
  strong shadows.

See `data/README.md` for the datasets and the train/test split.
