# MotoSafe AI — An Offline Edge-Vision & Progressive Speed-Buffering System for Two-Wheeler Helmet Compliance

**Developed by:** Pranav Shah

MotoSafe AI is an offline, handlebar/dashboard-mounted computer-vision and progressive speed-buffering safety system (paired with a live gesture-controlled virtual riding simulator) built with **FastAPI**, **PyTorch / EfficientNet-B0**, **Ultralytics YOLO11n-cls**, **OpenCV**, and **MediaPipe**. It enforces continuous two-wheeler headgear compliance without intrusive in-helmet hardware, abrupt mid-ride engine cutoffs, or cloud connectivity.

---

## Abstract & System Overview

Two-wheeler road fatalities remain a critical public safety crisis—accounting for roughly **40–45% of annual road deaths in India**—driven largely by helmet non-compliance and mid-ride helmet removal. Conventional smart-helmet concepts typically rely on wireless helmet-mounted sensors that riders easily bypass, or enforce abrupt ignition cutoffs during transit that introduce severe mechanical and traffic hazards. To overcome these limitations, MotoSafe AI presents an **offline, handlebar-mounted computer-vision and progressive speed-buffering safety system** designed to enforce continuous headgear compliance without compromising rider stability or requiring cloud connectivity.

MotoSafe AI operates locally at the edge using lightweight deep-learning image classification (evolving from a baseline **Ultralytics YOLO11n-cls** model to a frozen **EfficientNet-B0** feature extractor with a regularized linear head) integrated with **OpenCV** and a **Python FastAPI** backend. Rather than requiring hardware inside the helmet, a forward-facing dashboard/handlebar camera verifies rider headgear across **three operational stages**:

1. **Pre-Ride Ignition Gate (`IGNITE`)**
   - Prevents engine start until compliant headgear is verified (`helmet` or `special_case` turban/pagri exemption).
   - Non-compliant states (`no_helmet` or unverified head) keep ignition locked at `0 km/h` and trigger an audio/visual warning.
2. **Automated Periodic Mid-Ride Compliance Scans**
   - **Production / Real-World Design:** Executes automated compliance verification every **5 minutes** while in motion to confirm the rider has not removed their helmet mid-journey.
   - **Simulator / Testing Mode:** Uses a **30-second (`00:30`)** countdown scan cycle by default, with a **`DEMO 10x SPEED`** toggle on the HUD that accelerates scans to every **10 seconds**.
3. **Progressive Speed Buffering (Non-Disruptive Enforcement)**
   - If non-compliance is detected mid-ride, MotoSafe AI avoids dangerous abrupt engine shutoff and instead triggers **progressive speed buffering**, smoothly throttling and capping vehicle speed within a safe **20–30 km/h range** (`20 km/h` cap in the simulator). This allows the rider to maintain balance, signal, and exit high-speed traffic safely before stopping to restore compliance.

### Culturally Inclusive Classification & Virtual Riding Validation
- **3-Class Cultural Compliance:** Classifies riders into **`helmet`**, **`no_helmet`**, and **`special_case`** (legally exempted religious headwear such as Sikh turbans and traditional *pagris*), while actively rejecting non-protective headwear such as baseball caps, hoodies, beanies, and scarves.
- **Interactive Gesture-Controlled Simulator:** Validated prior to embedded hardware deployment (e.g., Raspberry Pi wired to an ignition relay and electronic speed limiter) using **MediaPipe** two-hand tracking, **HTML5 Canvas**, **JavaScript**, and **FastAPI Server-Sent Events (`/stream`)**. Riders control acceleration (`BOTH OPEN`), braking (`BOTH FISTS`), steering (`LEFT FIST` / `RIGHT FIST`), and ignition (`INDEX FINGER` air cursor) in real time.

---

## Algorithms & Methods Used to Improve Accuracy

Starting from an end-to-end `YOLO11n-cls` baseline (`best.pt`), limited per-class training data caused overfitting and low recall on `special_case` (`61.54%`) plus confusion between non-turban headwear (`no_helmet`) and turbans (`special_case`). The following algorithms and training/inference methods in [`train_model.py`](file:///d:/CamDrive/train_model.py) and [`vision_tracker.py`](file:///d:/CamDrive/vision_tracker.py) raised validation accuracy from **85.88% → 89.41%** (**+3.53 pp**), Macro F1 from **80.53% → 86.40%** (**+5.87 pp**), and `special_case` recall from **61.54% → 84.62%** (**+23.08 pp**) while keeping laptop CPU training at **~14.0 seconds**:

### 1. Architecture & Representation Learning
- **Frozen `EfficientNet-B0` Feature Extractor (`linear_classifier.pt`):** Uses pretrained `torchvision.models.efficientnet_b0` (`EfficientNet_B0_Weights.DEFAULT`, `requires_grad=False`) as a frozen backbone to extract 1280-D visual embeddings (`features` → `avgpool` → `Flatten`), preventing full-network overfitting on small datasets. Legacy `YOLO11n-cls` (`best.pt`) remains supported in [`train_model.py`](file:///d:/CamDrive/train_model.py).
- **L2 Embedding Normalization:** Applies `nn.functional.normalize(backbone(batch), dim=1)` before classification so linear decision boundaries depend on angular feature similarity rather than raw activation magnitude.
- **Lightweight Regularized Linear Head:** Trains a single `nn.Linear(1280, 3)` classifier with **AdamW** (`lr=0.05`, `epochs=240`) saved alongside backbone weights in a self-contained checkpoint (`linear_classifier.pt`).

### 2. Multi-View Data Augmentation (`augment_mode="mild_geom+headcrop"`)
Generates **8 training views per image** (`752` total views from `94` training images):
- **Mirroring & Photometric Jitter:** Original + horizontal flip (`FLIP_LEFT_RIGHT`) and `ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12)` + flip for lighting invariance.
- **Mild Geometric Augmentation:** `RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.9, 1.1))` + `RandomAffine(degrees=8, translate=(0.04, 0.04))` + `ColorJitter` (original & flipped) for camera-angle and head-tilt robustness.
- **Domain-Matched Upper-Head Crops (`_upper_head_crop`):** Crops the upper head/torso region (`12%–88%` width × `0%–78%` height, plus flip) during training so classifier features align with zoomed head crops used at inference time.

### 3. Imbalance Handling & Regularization
- **Square-Root Inverse Class Weighting (`class_weight_power=0.50`):** Replaces harsh full inverse-frequency weights (`pow=1.0`, which over-penalized majority classes and pulled caps/beanies into `special_case`) with mean-normalized weights $(N / (C \cdot n_c))^{0.5}$.
- **Weight Decay (`weight_decay=0.10`), Label Smoothing (`label_smoothing=0.05`), & Feature Dropout (`dropout=0.20`):** Penalizes overly large linear weights, softens over-confident logits on visually ambiguous hats/hoodies/scarves, and prevents co-adaptation of frozen backbone channels during training.

### 4. Runtime Head Detection & Dual-Scale Inference Fusion ([`vision_tracker.py`](file:///d:/CamDrive/vision_tracker.py))
- **Head Localization (`_detect_head_box`):** Uses OpenCV **Haar Frontal Face Cascade** (`haarcascade_frontalface_default.xml`) with a structured upper-center Region of Interest (`24%–76%` W × `12%–82%` H) fallback when full-face visors or dark shells occlude facial landmarks.
- **Dual-Scale Probability Blending (`_classify_head_yolo`):** Generously pads detected face boxes (`+28%` left/right, `+32%` top, `+16%` bottom) to include full helmet shells and tall turbans, then blends full-frame and cropped probabilities (`0.55 * full + 0.45 * padded_crop`), eliminating standalone `no_helmet → helmet` false positives (**100.00% runtime helmet precision & recall**).
- **Temporal Hysteresis & Supplementary Heuristics:** Combines Exponential Moving Average (EMA) smoothing, sustained-violation timers before speed buffering triggers, and secondary crown-occlusion / Laplacian smoothness / dome-edge scoring (`_estimate_helmet_score`).

---

## Validation Benchmark (`datasets/val/`, 85 Images)

Trained strictly on **`datasets/train/`** (`94` images: `49` `helmet`, `31` `no_helmet`, `14` `special_case`) and evaluated strictly on **`datasets/val/`** (`85` images: `34` `helmet`, `38` `no_helmet`, `13` `special_case`). Full confusion matrices and error analysis are documented in [`TEST_REPORT.md`](file:///d:/CamDrive/TEST_REPORT.md).

| Evaluation Mode | Metric | Baseline (`pow=1.0`, 4 views) | Tuned (`mild_geom+headcrop`, `pow=0.50`) | Improvement |
|---|---|---:|---:|---:|
| **Standalone (`linear_classifier.pt`)** | **Overall Top-1 Accuracy** | 73/85 (`85.88%`) | **76/85 (`89.41%`)** | **+3.53 pp** |
| **Standalone (`linear_classifier.pt`)** | **Macro F1** | `80.53%` | **`86.40%`** | **+5.87 pp** |
| **Standalone (`linear_classifier.pt`)** | `helmet` Accuracy | 34/34 (`100.00%`) | **34/34 (`100.00%`)** | `0.00 pp` |
| **Standalone (`linear_classifier.pt`)** | `no_helmet` Accuracy | 31/38 (`81.58%`) | **31/38 (`81.58%`)** | `F1: 83.78% → 87.32%` |
| **Standalone (`linear_classifier.pt`)** | `special_case` (Turban / Pagri) | 8/13 (`61.54%`) | **11/13 (`84.62%`)** | **+23.08 pp** |
| **`VisionTracker` Runtime Pipeline** | **Overall Top-1 Accuracy** | 73/85 (`85.88%`) | **76/85 (`89.41%`)** | **+3.53 pp** |
| **`VisionTracker` Runtime Pipeline** | **Macro F1** | `80.31%` | **`86.10%`** | **+5.79 pp** |
| **`VisionTracker` Runtime Pipeline** | `helmet` Precision / Recall | `100.00%` Recall | **100.00% P / 100.00% R** | **0 `no_helmet → helmet` FP** |

---

## Tech Stack Used

- **Backend & Streaming:** Python 3.12, FastAPI, Uvicorn, Pydantic, Server-Sent Events (`/stream`), MJPEG (`/video_feed`)
- **Computer Vision & Deep Learning:**
  - **PyTorch & Torchvision (`EfficientNet-B0` frozen backbone + regularized linear head → `linear_classifier.pt`)**
  - **Ultralytics YOLO (`yolo11n-cls.pt` → `best.pt`)** baseline classifier workflow
  - **MediaPipe** (`Hands` 21-point two-hand landmark tracking)
  - **OpenCV** (`VideoCapture`, Haar Frontal Face Cascade, dual-crop ROI extraction, overlays)
- **Frontend UI & Simulator:** HTML5 Canvas, Vanilla JavaScript (ES Modules), CSS3, Web Audio API (alert beeps), `getUserMedia` browser webcam fallback

---

## Real-World Hardware Requirements

For deploying MotoSafe AI physically on a two-wheeler, the following hardware components are required:

1. **Camera** — To capture live rider images at ignition and periodic mid-ride checks.
2. **ESP32 Microcontroller** — To deploy/run the quantized edge classification model (or interface with the edge vision unit) and control hardware logic.
3. **Speed Limiter** — To progressively limit/cap vehicle speed (`20–30 km/h` safe buffer) when mid-ride non-compliance is detected.
4. **Wires** — For hardware connections between the camera, microcontroller, speed limiter, buzzer, and vehicle ignition circuit.
5. **Buzzer** — For audible alert sounds during ignition lock or speed-buffering warnings.

---

## Quick Start

```bash
pip install -r requirements.txt

# Optional: retrain & compare classifier metrics on datasets/train -> datasets/val
python train_model.py --compare

# Start FastAPI server & virtual simulator at http://127.0.0.1:8000
python app.py
```

Open `http://127.0.0.1:8000` in your browser and allow camera access if prompted.


---

## Online Website

Open `https://motosafe-ai.onrender.com/` in your browser and allow camera access if prompted.