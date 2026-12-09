# CamDrive Helmet Classifier Test Report

**Model:** `linear_classifier.pt` (Frozen `EfficientNet-B0` 1280-D L2-normalized feature extractor + regularized `nn.Linear(1280, 3)` head)  
**Training Script:** [`train_model.py`](file:///d:/CamDrive/train_model.py)  
**Runtime Pipeline:** [`vision_tracker.py`](file:///d:/CamDrive/vision_tracker.py) (`VisionTracker._detect_head_box` + `VisionTracker._classify_head_yolo`: `0.55 * full + 0.45 * padded_crop`)

---

## 1. Dataset Split (Strict Train / Val Separation)

| Split | `helmet` | `no_helmet` | `special_case` | Total Images |
|---|---:|---:|---:|---:|
| **`datasets/train/`** (Training only) | 49 | 31 | 14 | **94** |
| **`datasets/val/`** (Testing only) | 34 | 38 | 13 | **85** |

---

## 2. Before vs. After Summary (`datasets/val/`, 85 images)

### Training Configuration Change
- **Before (Baseline):** 4 views/image (`orig`, `flip`, `ColorJitter`, `ColorJitter+flip` = 376 views), full inverse-frequency class weights (`class_weight_power=1.0`), `weight_decay=0.02`, `label_smoothing=0.0`, `dropout=0.0`, `epochs=320`.
- **After (Tuned Lightweight Default):** `augment_mode="mild_geom+headcrop"` (8 views/image = 752 views in **14.0s** on CPU: adds mild `RandomResizedCrop(scale=(0.82, 1.0))` + `RandomAffine(degrees=8, translate=(0.04, 0.04))` + `ColorJitter` and upper-head crops matching runtime framing), `class_weight_power=0.50`, `weight_decay=0.10`, `label_smoothing=0.05`, `dropout=0.20`, `epochs=240`.

### Metrics Comparison

| Evaluation Mode | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| **Standalone `linear_classifier.pt`** | Overall Accuracy | 73/85 (**85.88%**) | 76/85 (**89.41%**) | **+3.53 pp** |
| **Standalone `linear_classifier.pt`** | Macro F1 | 80.53% | **86.40%** | **+5.87 pp** |
| **Standalone `linear_classifier.pt`** | `helmet` Recall / F1 | 34/34 (100.00%) / 98.55% | 34/34 (**100.00%**) / 98.55% | +0.00 pp |
| **Standalone `linear_classifier.pt`** | `no_helmet` Recall / F1 | 31/38 (81.58%) / 83.78% | 31/38 (**81.58%**) / **87.32%** | +0.00 pp / +3.54 pp |
| **Standalone `linear_classifier.pt`** | `special_case` Recall / F1 | 8/13 (61.54%) / 59.26% | 11/13 (**84.62%**) / **73.33%** | **+23.08 pp** / **+14.07 pp** |
| **`VisionTracker` Runtime Pipeline** | Overall Accuracy | 73/85 (**85.88%**) | 76/85 (**89.41%**) | **+3.53 pp** |
| **`VisionTracker` Runtime Pipeline** | Macro F1 | 80.31% | **86.10%** | **+5.79 pp** |
| **`VisionTracker` Runtime Pipeline** | `helmet` Recall / F1 | 34/34 (100.00%) | 34/34 (**100.00%**) / **100.00%** | **0 `no_helmet -> helmet` FP** |
| **`VisionTracker` Runtime Pipeline** | `no_helmet` Recall / F1 | 31/38 (81.58%) | 31/38 (**81.58%**) / **87.32%** | +0.00 pp |
| **`VisionTracker` Runtime Pipeline** | `special_case` Recall / F1 | 8/13 (61.54%) | 11/13 (**84.62%**) / **70.97%** | **+23.08 pp** |

---

## 3. Detailed After Evaluation (`datasets/val/`)

### A. Standalone `linear_classifier.pt`

| Class | Correct / Total | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `helmet` | 34 / 34 | 97.14% | 100.00% | 98.55% |
| `no_helmet` | 31 / 38 | 93.94% | 81.58% | 87.32% |
| `special_case` | 11 / 13 | 64.71% | 84.62% | 73.33% |
| **Macro Avg / Total** | **76 / 85** | **85.26%** | **88.73%** | **86.40%** |

Confusion Matrix (`rows = true`, `cols = pred` in order `[helmet, no_helmet, special_case]`):
```text
helmet       : [34,  0,  0]
no_helmet    : [ 1, 31,  6]
special_case : [ 0,  2, 11]
```

Misclassified (9):
- `no_helmet/ec1b2ce2ea9bb357f23d331a851e0d48.jpg` -> `special_case` (0.443)
- `no_helmet/images (3) copy.jpg` -> `special_case` (0.698)
- `no_helmet/images (5) copy.jpg` -> `special_case` (0.523)
- `no_helmet/images (6) copy.jpg` -> `special_case` (0.713)
- `no_helmet/images (7) copy.jpg` -> `special_case` (0.682)
- `no_helmet/images (7).jpg` -> `helmet` (0.547)
- `no_helmet/images.jpg` -> `special_case` (0.734)
- `special_case/61fhVrciYeL.jpg` -> `no_helmet` (0.689)
- `special_case/QT-Sidhu-Moose-Wala.jpg` -> `no_helmet` (0.611)

### B. `VisionTracker` Runtime Pipeline (`_detect_head_box` + `_classify_head_yolo`)

- Fallback full-frame boxes (no Haar box returned): `1`

| Class | Correct / Total | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `helmet` | 34 / 34 | 100.00% | 100.00% | 100.00% |
| `no_helmet` | 31 / 38 | 93.94% | 81.58% | 87.32% |
| `special_case` | 11 / 13 | 61.11% | 84.62% | 70.97% |
| **Macro Avg / Total** | **76 / 85** | **85.02%** | **88.73%** | **86.10%** |

Confusion Matrix (`rows = true`, `cols = pred` in order `[helmet, no_helmet, special_case]`):
```text
helmet       : [34,  0,  0]
no_helmet    : [ 0, 31,  7]
special_case : [ 0,  2, 11]
```

Misclassified (9):
- `no_helmet/ec1b2ce2ea9bb357f23d331a851e0d48.jpg` -> `special_case` (0.459)
- `no_helmet/images (11).jpg` -> `special_case` (0.396)
- `no_helmet/images (3) copy.jpg` -> `special_case` (0.709)
- `no_helmet/images (5) copy.jpg` -> `special_case` (0.499)
- `no_helmet/images (6) copy.jpg` -> `special_case` (0.597)
- `no_helmet/images (7) copy.jpg` -> `special_case` (0.678)
- `no_helmet/images.jpg` -> `special_case` (0.734)
- `special_case/61fhVrciYeL.jpg` -> `no_helmet` (0.760)
- `special_case/akshay2-1.jpg` -> `no_helmet` (0.476)

*Newly fixed on runtime vs. baseline:* `special_case/51GBNtfnISL._AC_UY1100.jpg`, `special_case/Sidhu-Moose-Wala.jpg`, `special_case/5f91417ba38d41caceee7e963e80ed30.jpg`, `special_case/QT-Sidhu-Moose-Wala.jpg`, and `no_helmet/images (2).jpg`.

---

## 4. Inspected Error Analysis & Concrete Dataset Recommendations

1. **Non-turban headwear missing from `datasets/train/no_helmet/` (`31` images -> target `60+`)**  
   - **Observed errors:** `ec1b2ce2ea9bb357f23d331a851e0d48.jpg` (white fedora + sunglasses), `images (5) copy.jpg` (green/red baseball cap), `images (7) copy.jpg` (purple baseball cap), `images (6) copy.jpg` (grey knit beanie + sunglasses), `images (3) copy.jpg` (patterned headband/bandana with hair visible), `images.jpg` (orange headscarf/dupatta), and `images (7).jpg` (navy hoodie + beanie cutout).  
   - **Fix:** Add **25–35 diverse `no_helmet` training images** specifically showing caps, beanies, hoodies (hood up), fedoras/sun hats, headbands/bandanas, and scarves/hijabs/dupattas, plus studio white-background portraits and webcam-angle portraits with dark coats/jackets (`images (11).jpg` failed softly at 0.396 confidence). Without non-turban headwear negatives in `train/no_helmet/`, any head covering that isn't a hard shell gets pulled into `special_case`.

2. **Framing & studio-cutout gaps in `datasets/train/special_case/` (`14` images -> target `40+`)**  
   - **Observed errors:** `61fhVrciYeL.jpg` (tight white-background studio headshot, green turban + kurta), `QT-Sidhu-Moose-Wala.jpg` (black turban with dark hoodie), and `akshay2-1.jpg` (wide upper-body portrait in outdoor mustard field where white turban is small in frame).  
   - **Fix:** Add **25–30 `special_case` training images** covering: (a) clean studio/white-background portraits with dark green/black/navy/white turbans, (b) wide/full-body and driver/dashcam shots where the turban occupies only the top 15–30% of the frame, and (c) patka / dastar / casual turban wraps under varied lighting.

3. **Reproducing Training & Tuning**
   ```bash
   python train_model.py --compare
   # Custom options available:
   # python train_model.py --augment-mode mild_geom+headcrop --class-weight-power 0.50 --weight-decay 0.10 --label-smoothing 0.05 --dropout 0.20 --epochs 240 --compare
   ```
