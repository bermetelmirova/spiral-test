# Datasets

Image-only project: no pen or tablet signals are used, so the tool works from a phone photo or a scan.

All raw downloads are in `raw/`. The original `.zip` files are kept beside the extracted folders and can be deleted to save space.

| Folder | Source | Drawings | Healthy | Parkinson's | Notes |
|---|---|---|---|---|---|
| `raw/handpd/Spiral_HandPD/` | [HandPD, UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/) | spirals | 72 (`SpiralControl`) | 296 (`SpiralPatients`) | 18 vs 74 people, 4 drawings each. **Imbalanced.** |
| `raw/handpd/Meander_HandPD/` | HandPD | meanders | 72 (`MeanderControl`) | 296 (`MeanderPatients`) | Same people as the spirals. |
| `raw/newhandpd/` | [NewHandPD, UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/) | spirals, meanders, circles | 140 / 140 / 35 (`Healthy*`) | 124 / 124 / 31 (`Patient*`) | 35 vs 31 people. 4 spirals, 4 meanders and 1 circle each. |
| `raw/kaggle_zham/` | [Kaggle: kmader/parkinsons-drawings](https://www.kaggle.com/datasets/kmader/parkinsons-drawings) (Zham et al. 2017) | spirals, waves | 51 + 51 | 51 + 51 | Comes with a training/testing split. Balanced. |
| `raw/uci395/hw_drawings/` | [UCI 395](https://archive.ics.uci.edu/dataset/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet) | spirals (tablet renders) | — | 25 static + 25 dynamic | Labels are not in the folder names, and these are not photos of paper. Lowest priority. |

**Labelled spirals in total:** 734 (263 healthy, 471 Parkinson's), from 186 people.

## Train/test split (`split/`)

Built by `python3 scripts/make_split.py` (seed 42, 20% of people held out for test). Spirals only, split **by person** and stratified by dataset and class:

| | healthy | patient | people |
|---|---|---|---|
| `split/train/` | 210 | 378 | 148 |
| `split/test/` | 53 | 93 | 38 |

`split/manifest.csv` lists each file's split, label, source dataset and person ID; use the person column for `GroupKFold` within train. Kaggle's own training/testing split is **not** used because it puts the same people in both.

## Important when training

- **Split by person, not by image.** Each person has several drawings. The person ID is in the filename (e.g. NewHandPD `sp1-H3.jpg` is person H3; HandPD `0044-4.jpg` is person 0044, drawing 4). Use `GroupKFold`.
- **Account for class imbalance** (mostly from HandPD). Report balanced accuracy, F1 or AUC, and use class weights.
- **Scans vs. phone photos:** these are clean scans. Augment with perspective warp, lighting and shadow changes, and blur, so the model holds up on camera photos.

## Removed

- NewHandPD `HealthySignal.zip` / `PatientSignal.zip` (tablet pen signals). Deleted because the project is image-only.

## Citations

- HandPD: Pereira et al., *CMPB*, 2016. NewHandPD: Pereira et al., *SIBGRAPI*, 2016.
- Zham et al., *Frontiers in Neurology*, 2017.
- Isenkul, Sakar & Kursun, 2014 (UCI 395), DOI 10.24432/C5Q01S.
