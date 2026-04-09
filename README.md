# Diabetic Retinopathy Detection — Retina Image Analysis (PyTorch)

> **Clinical note**: This repository is a **research & educational** implementation. It is **not** a medical device and must **not** be used for clinical diagnosis without proper validation and regulatory approval.

## 1. What this project does
- Classifies retinal fundus images into **5 DR grades (0–4)** or into **binary referable DR** (≥2).
- Provides a **robust imaging pipeline** (crop, shade correction, CLAHE, normalization).
- Trains **pretrained CNN backbones** (EfficientNet) with class-imbalance handling.
- Adds **explainability** (Grad‑CAM) and **calibration** (temperature scaling).
- Exposes a **FastAPI** inference endpoint for demo/PoC deployment.
- Includes **validation utilities** (ROC, confusion matrix, kappa, sensitivity/specificity at chosen thresholds).

## 2. Folder layout
```
dr_retinopathy_project/
├─ configs/                 # YAML configs (model, training, data paths)
├─ data/                    # Put datasets/CSV here (not tracked)
├─ notebooks/               # EDA and experiments
├─ sample_data/             # Tiny fixtures (no real images)
├─ scripts/                 # Utilities to build splits from folders
├─ serving/                 # FastAPI server for inference
├─ src/
│  ├─ datasets.py           # DRDataset + transforms
│  ├─ models.py             # Model factory (timm EfficientNet) + temperature scaling
│  ├─ train.py              # Training loop with early stopping & class weights
│  ├─ evaluate.py           # Metrics (AUC, kappa), threshold search, calibration
│  ├─ explain.py            # Grad-CAM with overlays
│  └─ utils/
│     ├─ imaging.py         # Crop, shade correction, CLAHE, quality checks
│     └─ metrics.py         # Helper metrics & plots
├─ tests/                   # Minimal tests
├─ weights/                 # Saved checkpoints (.pth)
├─ requirements.txt
└─ README.md
```

## 3. Quickstart

### 3.1. Install
```bash
# Python 3.10+ recommended
python -m venv venv
source venv/bin/activate   # (Windows) venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2. Prepare your data
- Create a CSV like:
```
image_path,label
/path/to/img1.png,0
/path/to/img2.png,2
...
```
- Or use `scripts/build_split_from_folder.py` if your data is in folders `train_images/` and a `labels.csv` (Kaggle-like).

### 3.3. Train
```bash
python -m src.train --config configs/effb0_512.yaml
```
This will:
- build datasets & dataloaders
- fine‑tune EfficientNet‑B0
- save best checkpoint to `weights/best_effb0_512.pth`

### 3.4. Evaluate & choose threshold (binary referable ≥ 2)
```bash
python -m src.evaluate --config configs/effb0_512.yaml --task binary
```
Outputs ROC/AUC and the threshold that achieves a target **sensitivity** (e.g. 0.90).

### 3.5. Generate Grad‑CAM explanations
```bash
python -m src.explain --config configs/effb0_512.yaml --n 16 --out_dir outputs/cam
```

### 3.6. Serve a demo API
```bash
uvicorn serving.server:app --reload --port 8000
# POST /predict with form-data 'file=@some_fundus.jpg'
```

## 4. Clinical alignment (how-to)
1) Align your labels with **ETDRS** grades (we use 0–4 convention).  
2) Define **referable DR** as grade ≥2 (modifiable in config).  
3) Optimize for **high sensitivity** at acceptable specificity; publish ROC and calibration curves.  
4) Add a **quality gate** to reject non‑gradable images.  
5) Route **uncertain** cases (high predictive entropy / low confidence) for **human review**.

## 5. Configuration
Main options live in `configs/effb0_512.yaml`. You can copy/modify this file to try other backbones, sizes, or loss functions.

## 6. Notes on data sources
You can use public datasets such as EyePACS (Kaggle), APTOS 2019, or Messidor-2. Ensure you respect licenses/terms of use and **never** store PHI/PII.

## 7. Disclaimer
This code is provided "as is" without any warranty. It is meant for **learning and research**.
