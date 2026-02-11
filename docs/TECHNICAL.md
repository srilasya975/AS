# Technical Documentation

> In-depth architecture, model details, API reference, and database schema for the AS MRI Diagnostic System.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Model Architecture](#model-architecture)
  - [Attention U-Net (Segmentation)](#attention-u-net-segmentation)
  - [CNN Classifier (Detection & Staging)](#cnn-classifier-detection--staging)
  - [Grad-CAM (Explainability)](#grad-cam-explainability)
- [Prediction Pipeline](#prediction-pipeline)
- [Image Preprocessing](#image-preprocessing)
- [API Routes](#api-routes)
- [Database Schema](#database-schema)
- [Configuration](#configuration)
- [Model Files](#model-files)
- [Dataset Specification](#dataset-specification)
- [Dependencies](#dependencies)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Client (Browser)                      │
├─────────────────────────────────────────────────────────────┤
│                     Flask Web Server (app.py)                │
│  ┌──────────┐  ┌──────────┐  ┌────────┐  ┌──────────────┐  │
│  │  Auth     │  │  Upload  │  │ Results│  │  Static File │  │
│  │  Routes   │  │  Handler │  │ View   │  │  Serving     │  │
│  └────┬─────┘  └────┬─────┘  └───┬────┘  └──────────────┘  │
│       │              │            │                          │
├───────┼──────────────┼────────────┼──────────────────────────┤
│       ▼              ▼            ▼                          │
│  ┌─────────┐  ┌───────────┐  ┌──────────────┐              │
│  │database │  │ predict   │  │ model_loader │              │
│  │  .py    │  │   .py     │  │    .py       │              │
│  └────┬────┘  └─────┬─────┘  └──────┬───────┘              │
│       │             │               │                       │
│       ▼             ▼               ▼                       │
│  ┌─────────┐  ┌───────────────────────────┐                │
│  │ SQLite  │  │   TensorFlow / Keras      │                │
│  │   DB    │  │  ┌────────┐ ┌──────────┐  │                │
│  └─────────┘  │  │ U-Net  │ │   CNN    │  │                │
│               │  └────────┘ └──────────┘  │                │
│               └───────────────────────────┘                │
└─────────────────────────────────────────────────────────────┘
```

---

## Model Architecture

### Attention U-Net (Segmentation)

**Purpose:** Segment the sacroiliac (SI) joint region from lumbar spine MRI scans.

| Property         | Value                              |
|------------------|------------------------------------|
| Model file       | `models/attention_unet_model.keras`|
| Input shape      | `(1, 256, 256, 1)` — grayscale    |
| Output shape     | `(1, 256, 256, 1)` — binary mask  |
| Architecture     | U-Net with attention gates         |
| Best val accuracy| 89.35% (epoch 14)                  |
| Test IoU score   | 56.52%                             |
| File size        | ~90 MB                             |

**How it works:**
- Encoder path extracts hierarchical features from the MRI image
- Attention gates learn to focus on the SI joint region, suppressing irrelevant features
- Decoder path reconstructs a pixel-wise segmentation mask
- Output is thresholded at 0.5 to produce a binary mask
- Training: 22 epochs (early stopped at epoch 14), LR reduced from 0.001 → 0.00025

---

### CNN Classifier (Detection & Staging)

**Purpose:** Dual-head classification — binary AS detection and 4-class disease staging.

| Property             | Value                                  |
|----------------------|----------------------------------------|
| Model file           | `models/cnn_classifier_model.keras`    |
| Input shape          | `(1, 256, 256, 1)` — grayscale        |
| Output heads         | 2 (binary + multi-class)              |
| Binary output        | `(1, 2)` — [AS Negative, AS Positive] |
| Stage output         | `(1, 4)` — [Normal, Early, Moderate, Advanced] |
| Val binary accuracy  | 96.11%                                 |
| Val stage accuracy   | 82.22%                                 |
| Test binary accuracy | 97%                                    |
| Test stage accuracy  | 82%                                    |
| File size            | ~193 MB                                |

**Output interpretation:**

| Binary Class | Label        |
|-------------|--------------|
| 0           | AS Negative  |
| 1           | AS Positive  |

| Stage Class | Label    | Description                      |
|------------|----------|----------------------------------|
| 0          | Normal   | No signs of AS                   |
| 1          | Early    | Initial inflammatory changes     |
| 2          | Moderate | Progressive bone changes         |
| 3          | Advanced | Significant structural damage    |

---

### Grad-CAM (Explainability)

**Purpose:** Generate visual explanations of classifier decisions using Gradient-weighted Class Activation Mapping.

**Implementation details:**
- Targets the last convolutional layer (`conv2d_49`) of the CNN classifier
- Computes gradients of the predicted class w.r.t. the target layer's activations
- Applies **focused ROI masking** to restrict attention to the lower-center region (likely SI joint location):
  - Y range: 50%–90% of heatmap height
  - X range: 30%–70% of heatmap width
- Overlay alpha: 0.4 (40% heatmap, 60% original image)

```python
# ROI focus region (approximate SI joint location)
roi_y_start = int(h * 0.5)    # Lower half
roi_y_end   = int(h * 0.9)
roi_x_start = int(w * 0.3)    # Center region
roi_x_end   = int(w * 0.7)
```

---

## Prediction Pipeline

The full prediction workflow in `predict.py → predict_as()`:

```
Input Image (any size)
        │
        ▼
 ┌──────────────┐
 │  Preprocess   │  Read grayscale → Resize 256×256 → Normalize [0,1]
 └──────┬───────┘  → Expand dims to (1, 256, 256, 1)
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
 ┌──────────────┐                  ┌──────────────┐
 │  U-Net        │                  │  CNN          │
 │  Segmentation │                  │  Classifier   │
 └──────┬───────┘                  └──────┬───────┘
        │                                  │
        ├─── Segmentation Mask (.png)      ├─── AS Status (Pos/Neg)
        ├─── Segmentation Overlay (.png)   ├─── Disease Stage (0–3)
        │                                  ├─── Binary Confidence (%)
        │                                  ├─── Stage Confidence (%)
        │                                  │
        │                                  ▼
        │                          ┌──────────────┐
        │                          │  Grad-CAM     │
        │                          │  Heatmap      │
        │                          └──────┬───────┘
        │                                  │
        │                                  ├─── Grad-CAM Overlay (.png)
        ▼                                  ▼
 ┌──────────────────────────────────────────────┐
 │              Result Dictionary                │
 │  {                                            │
 │    as_status:            "AS Positive"         │
 │    stage:                "Early"               │
 │    binary_confidence:    97.0                  │
 │    stage_confidence:     82.2                  │
 │    segmentation_mask:    "static/results/..."  │
 │    gradcam_overlay:      "static/results/..."  │
 │    segmentation_overlay: "static/results/..."  │
 │  }                                            │
 └──────────────────────────────────────────────┘
```

**Output files** (saved to `static/results/`):

| File                       | Description                                           |
|----------------------------|-------------------------------------------------------|
| `segmentation_mask.png`    | Raw binary mask from U-Net prediction                 |
| `segmentation_overlay.png` | Original MRI with segmented SI joint region in red    |
| `gradcam_overlay.png`      | Original MRI with Grad-CAM heatmap overlay (JET colormap) |

---

## Image Preprocessing

Defined in `model_loader.py → preprocess_image()`:

```python
def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load as grayscale
    img = cv2.resize(img, (256, 256))                    # Resize to 256×256
    img = img / 255.0                                    # Normalize to [0, 1]
    img = np.expand_dims(img, axis=-1)                   # Add channel dim → (256, 256, 1)
    img = np.expand_dims(img, axis=0)                    # Add batch dim → (1, 256, 256, 1)
    return img
```

**Accepted formats:** PNG, JPG, JPEG

---

## API Routes

All routes are defined in `app.py`.

| Method     | Route               | Auth Required | Description                          |
|-----------|----------------------|---------------|--------------------------------------|
| `GET`     | `/`                  | No            | Landing page                         |
| `GET/POST`| `/signup`            | No            | User registration                    |
| `GET/POST`| `/login`             | No            | User login                           |
| `GET`     | `/logout`            | No            | Clear session & redirect             |
| `GET/POST`| `/upload`            | Yes           | MRI image upload & trigger prediction|
| `GET`     | `/results`           | Yes           | Display prediction results           |
| `GET`     | `/uploads/<filename>`| No            | Serve uploaded image files           |

### Route Details

#### `POST /signup`

| Parameter  | Type   | Required | Description         |
|-----------|--------|----------|---------------------|
| `email`   | string | Yes      | User email address  |
| `password`| string | Yes      | User password       |

**Response:** Redirect to `/login` on success, flash error on duplicate email.

#### `POST /login`

| Parameter  | Type   | Required | Description         |
|-----------|--------|----------|---------------------|
| `email`   | string | Yes      | User email address  |
| `password`| string | Yes      | User password       |

**Response:** Redirect to `/upload` on success, flash error on invalid credentials.

#### `POST /upload`

| Parameter   | Type | Required | Description                       |
|------------|------|----------|-----------------------------------|
| `mri_image`| file | Yes      | MRI image file (PNG/JPG/JPEG)     |

**Response:** Redirect to `/results` with prediction stored in session.

---

## Database Schema

SQLite database at `ankylosing_spondylitis.db`, managed by `database.py`.

### `users` table

| Column       | Type      | Constraints                    |
|-------------|-----------|--------------------------------|
| `id`        | INTEGER   | PRIMARY KEY, AUTOINCREMENT     |
| `email`     | TEXT      | UNIQUE, NOT NULL               |
| `password`  | TEXT      | NOT NULL (SHA-256 hashed)      |
| `created_at`| TIMESTAMP | DEFAULT CURRENT_TIMESTAMP      |

### `predictions` table

| Column       | Type      | Constraints                    |
|-------------|-----------|--------------------------------|
| `id`        | INTEGER   | PRIMARY KEY, AUTOINCREMENT     |
| `user_id`   | INTEGER   | NOT NULL, FK → users.id        |
| `image_path`| TEXT      | NOT NULL                       |
| `as_status` | TEXT      | NOT NULL                       |
| `stage`     | TEXT      | NOT NULL                       |
| `confidence`| REAL      |                                |
| `timestamp` | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP      |

**Password hashing:** SHA-256 via `hashlib.sha256(password.encode()).hexdigest()`

---

## Configuration

Key configuration constants across the codebase:

| Constant            | File            | Value                     | Description                          |
|--------------------|-----------------|---------------------------|--------------------------------------|
| `SECRET_KEY`       | `app.py`        | Hardcoded string          | Flask session signing key            |
| `UPLOAD_FOLDER`    | `app.py`        | `uploads/`                | User upload storage directory        |
| `RESULTS_FOLDER`   | `app.py`        | `static/results/`         | Generated visualization output       |
| `ALLOWED_EXTENSIONS`| `app.py`       | `{png, jpg, jpeg}`        | Accepted upload file types           |
| `HOST`             | `app.py`        | `0.0.0.0`                 | Server bind address                  |
| `PORT`             | `app.py`        | `8000`                    | Server port                          |
| `MODEL_DIR`        | `model_loader.py`| `models/`                | Model weights directory              |
| `DB_PATH`          | `database.py`   | `ankylosing_spondylitis.db`| SQLite database file path          |
| `IMAGE_SIZE`       | `model_loader.py`| `256 × 256`              | Input image dimensions               |
| `GRADCAM_LAYER`    | `predict.py`    | `conv2d_49`              | Target conv layer for Grad-CAM       |
| `GRADCAM_ALPHA`    | `predict.py`    | `0.4`                    | Heatmap overlay opacity              |

---

## Model Files

All models are stored in the `models/` directory:

| File                                 | Size    | Purpose                               | Val Accuracy      | Status            |
|--------------------------------------|---------|---------------------------------------|-------------------|-------------------|
| `attention_unet_model.keras`         | ~90 MB  | SI joint segmentation                 | 89.35%            | ✅ Production     |
| `cnn_classifier_model.keras`         | ~193 MB | AS detection + staging (dual-head)    | 96.11% / 82.22%   | ✅ Production     |
| `unet_best_model.keras`              | ~90 MB  | Best U-Net checkpoint from training   | 89.35%            | ❌ Backup         |
| `classifier_best_model.keras`        | ~155 MB | Best classifier checkpoint            | 52.22% / 62.78%   | ❌ Discarded      |
| `hybrid_cnn_transformer_model.keras` | ~25 MB  | Experimental hybrid model             | 52.22% / 57.78%   | ❌ Discarded      |

Models are **lazily loaded** — initialized on first prediction request and cached in memory via `model_loader.py`.

---

## Training Results Summary

Five architectures were evaluated. Only the **Simple CNN (dual-head)** achieved production-quality results:

| # | Architecture                 | Binary Val Acc | Stage Val Acc | Epochs | Outcome          |
|---|------------------------------|----------------|---------------|--------|------------------|
| 1 | Attention U-Net              | 89.35%         | —             | 22     | ✅ Segmentation  |
| 2 | Simplified Classifier        | 52.22%         | 62.78%        | 17     | ❌ Overfitting   |
| 3 | **Simple CNN (dual-head)**   | **96.11%**     | **82.22%**    | 20     | ✅ Production    |
| 4 | Hybrid CNN-Transformer       | 52.22%         | 57.78%        | 17     | ❌ Underfitting  |
| 5 | EfficientNet-based v2        | 56.67%         | 47.78%        | 20     | ❌ Overfitting   |

### Test Set Report (Production CNN)

**Binary (AS+/AS−) — 97% accuracy:**

| Class        | Precision | Recall | F1     | Support |
|-------------|-----------|--------|--------|---------|
| AS Negative | 0.99      | 0.95   | 0.97   | 94      |
| AS Positive | 0.94      | 0.99   | 0.97   | 86      |

**Stage — 82% accuracy:**

| Class    | Precision | Recall | F1     | Support |
|----------|-----------|--------|--------|---------|
| Normal   | 0.87      | 1.00   | 0.93   | 104     |
| Early    | 0.00      | 0.00   | 0.00   | 18      |
| Moderate | 0.61      | 0.73   | 0.67   | 26      |
| Advanced | 0.93      | 0.78   | 0.85   | 32      |

> **Known limitation:** Early stage (Stage 1) has 0% recall due to class imbalance — only 90 of 900 images after rebalancing.

---

## Dataset Specification

Located in `Dataset/`:

| Property          | Value                                            |
|-------------------|--------------------------------------------------|
| Total images      | 900                                              |
| Resolution        | 256 × 256 pixels                                 |
| Color space       | Grayscale (single channel)                       |
| Format            | PNG                                              |
| AS Positive       | 469 (52.1%)                                      |
| AS Negative       | 431 (47.9%)                                      |
| Normal (Stage 0)  | 557                                              |
| Early (Stage 1)   | 111                                              |
| Moderate (Stage 2)| 129                                              |
| Advanced (Stage 3)| 103                                              |
| Source             | Lumbar Coordinate Pretraining Dataset (Kaggle)   |
| Augmentation       | 3× per image (rotation, flip, brightness, noise) |

### CSV annotation columns (`annotations/dataset.csv`)

| Column     | Type    | Description                                     |
|-----------|---------|------------------------------------------------ |
| `image_id`| string  | Unique identifier                               |
| `image_path`| string | Relative path to MRI image                     |
| `mask_path`| string  | Relative path to segmentation mask              |
| `AS_status`| int     | 0 = Negative, 1 = Positive                     |
| `stage`   | int     | 0 = Normal, 1 = Early, 2 = Moderate, 3 = Advanced |
| `stage_name`| string | Human-readable label                           |
| `bbox_x1` | int     | Bounding box left                               |
| `bbox_y1` | int     | Bounding box top                                |
| `bbox_x2` | int     | Bounding box right                              |
| `bbox_y2` | int     | Bounding box bottom                             |

---

## Dependencies

Core dependencies from `requirements.txt`:

| Package          | Version  | Purpose                          |
|-----------------|----------|----------------------------------|
| `tensorflow`    | 2.19.0   | Deep learning framework          |
| `keras`         | 3.10.0   | High-level model API             |
| `opencv-python` | 4.12.0   | Image processing & I/O           |
| `numpy`         | 2.0.2    | Numerical operations             |
| `flask`         | 3.1.2    | Web framework                    |
| `werkzeug`      | 3.1.5    | WSGI utilities & file handling   |
| `matplotlib`    | 3.10.0   | Plotting (training notebook)     |
| `seaborn`       | 0.13.2   | Statistical visualization        |
| `scikit-learn`  | 1.6.1    | Metrics & evaluation             |
| `pandas`        | 2.2.2    | Data manipulation                |
| `pillow`        | 11.3.0   | Image format support             |
| `h5py`          | 3.15.1   | HDF5 model weight storage        |
