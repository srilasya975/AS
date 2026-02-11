# AS MRI Diagnostic System

> AI-powered diagnostic framework for detecting and staging **Ankylosing Spondylitis** from lumbar spine MRI scans using deep learning with explainable AI visualizations.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)

---

## Overview

This system provides an end-to-end pipeline for Ankylosing Spondylitis (AS) diagnosis from MRI images. It combines two deep learning models — an **Attention U-Net** for sacroiliac joint segmentation and a **CNN classifier** for AS detection and disease staging — served through a Flask web interface with Grad-CAM explainability.

### Key Metrics (Test Set)

| Task                  | Metric   | Score  |
|-----------------------|----------|--------|
| Binary Classification | Accuracy | 97%    |
| Disease Staging       | Accuracy | 82%    |
| Joint Segmentation    | IoU      | 56.52% |

---

## Features

- **Binary AS Detection** — Classifies MRI scans as AS Positive or AS Negative
- **Multi-Stage Classification** — Stages disease progression: Normal → Early → Moderate → Advanced
- **Sacroiliac Joint Segmentation** — Attention U-Net isolates the region of interest
- **Grad-CAM Visualization** — Focused heatmaps show which regions influenced the diagnosis
- **User Authentication** — Secure signup/login with hashed passwords
- **Prediction History** — All diagnoses are stored per-user in SQLite

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/srilasya975/AS.git
cd AS_MRI
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

The server starts at **http://localhost:8000**

### 5. Usage

1. Navigate to `http://localhost:8000`
2. Create an account (Signup) or Login
3. Upload a lumbar spine MRI image (PNG, JPG, or JPEG)
4. View diagnostic results with AI visualizations

---

## Project Structure

```
AS_MRI/
├── app.py                        # Flask application & routes
├── predict.py                    # Prediction pipeline & Grad-CAM
├── model_loader.py               # Model loading & image preprocessing
├── database.py                   # SQLite database operations
├── requirements.txt              # Python dependencies
├── ankylosing_spondylitis.db     # SQLite database (auto-created)
│
├── models/                       # Trained model weights
│   ├── attention_unet_model.keras
│   ├── cnn_classifier_model.keras
│   ├── classifier_best_model.keras
│   ├── hybrid_cnn_transformer_model.keras
│   └── unet_best_model.keras
│
├── templates/                    # Jinja2 HTML templates
│   ├── index.html                # Landing page
│   ├── login.html                # Login page
│   ├── signup.html               # Registration page
│   ├── upload.html               # MRI upload interface
│   └── results.html              # Diagnostic results display
│
├── Dataset/                      # Training dataset
│   ├── images/                   # 900 MRI scan images (256×256 grayscale PNG)
│   ├── masks/                    # Corresponding segmentation masks
│   ├── annotations/              # CSV labels and metadata
│   └── dataset_info.txt          # Dataset documentation
│
├── uploads/                      # User-uploaded MRI images
├── static/results/               # Generated visualization outputs
├── ankylosings.ipynb             # Model training notebook
└── docs/                         # Extended documentation
    └── TECHNICAL.md              # Architecture & API reference
```

---

## How It Works

```
MRI Image Upload
       │
       ▼
┌──────────────┐     ┌───────────────────┐
│  Preprocess   │────▶│  Attention U-Net   │──▶ Segmentation Mask
│  (256×256)    │     └───────────────────┘
│  Grayscale    │
│  Normalize    │     ┌───────────────────┐
│               │────▶│  CNN Classifier    │──▶ AS Status + Stage
└──────────────┘     └───────────────────┘
                              │
                              ▼
                     ┌───────────────────┐
                     │  Grad-CAM Engine   │──▶ Explainability Heatmap
                     └───────────────────┘
```

---

## Model Performance

Five models were trained and evaluated during development. The **Simple CNN (dual-head)** was selected for production:

| # | Model                      | Binary Acc (Val) | Stage Acc (Val) | Status          |
|---|----------------------------|------------------|-----------------|------------------|
| 1 | Attention U-Net            | 89.35%           | —               | ✅ Segmentation  |
| 2 | Simplified Classifier      | 52.22%           | 62.78%          | ❌ Discarded     |
| 3 | **Simple CNN (dual-head)** | **96.11%**       | **82.22%**      | ✅ **Production** |
| 4 | Hybrid CNN-Transformer     | 52.22%           | 57.78%          | ❌ Discarded     |
| 5 | EfficientNet-based v2      | 56.67%           | 47.78%          | ❌ Discarded     |

### Test Set Classification Report (Production Model)

**Binary Classification (AS+/AS−)** — 97% accuracy

| Class        | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| AS Negative | 0.99      | 0.95   | 0.97     | 94      |
| AS Positive | 0.94      | 0.99   | 0.97     | 86      |

**Stage Classification** — 82% accuracy

| Class    | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Normal   | 0.87      | 1.00   | 0.93     | 104     |
| Early    | 0.00      | 0.00   | 0.00     | 18      |
| Moderate | 0.61      | 0.73   | 0.67     | 26      |
| Advanced | 0.93      | 0.78   | 0.85     | 32      |

> **Note:** The Early stage class has 0% recall due to limited training samples (only 90 images of 900 after rebalancing). See [`docs/TECHNICAL.md`](docs/TECHNICAL.md) for full details.

---

## Dataset

- **900 images** — 256×256 grayscale PNG MRI scans
- **Binary split** — 469 AS Positive (52.1%) / 431 AS Negative (47.9%)
- **Stage distribution** — Normal: 557, Early: 111, Moderate: 129, Advanced: 103
- **Source** — Lumbar Coordinate Pretraining Dataset (Kaggle), augmented 3× per image
- **Annotations** — Bounding boxes, binary labels, stage labels in CSV

> See [`Dataset/dataset_info.txt`](Dataset/dataset_info.txt) for full metadata.

---

## Tech Stack

| Component       | Technology                     |
|-----------------|--------------------------------|
| Backend         | Flask 3.1                      |
| Deep Learning   | TensorFlow 2.19 / Keras 3.10   |
| Image Processing| OpenCV 4.12, NumPy 2.0         |
| Database        | SQLite3                        |
| Frontend        | HTML5, Tailwind CSS (CDN)      |
| Visualization   | Grad-CAM, Matplotlib, Seaborn  |
