# Kidney Guard — AI-Based Kidney Stone Detection & Localization System

[![Project Status](https://img.shields.io/badge/Project%20Status-End--to--End%20Tested-brightgreen.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](#)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8%20Classify%20%2B%20Detect-00FFFF.svg)](#)
[![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-9b59b6.svg)](#)
[![License](https://img.shields.io/badge/Academic%20License-Research%20Only-orange.svg)](#)

> **⚠️ Medical Disclaimer**: Research prototype only. Not certified as a clinical medical device.
> Not intended for direct medical diagnosis or treatment planning. All AI outputs must be
> verified by a board-certified radiologist.

---

## 📌 Project Overview

**Kidney Guard** is an end-to-end medical AI web application for kidney stone (nephrolithiasis) screening
from abdominal CT scans. The system supports two AI engines:

| Engine | Model | Capability |
|--------|-------|-----------|
| **YOLOv8 Classification Baseline** | `backend/model/clean_best.pt` | Binary whole-image classification: Normal vs Stone |
| **YOLOv8 Object Detection + SAHI** | `backend/model/detect_best.pt` | Multi-stone localization with bounding boxes, SAHI sliced inference for sub-centimeter calculi |

---

## 🚀 System Features

1. **Dual AI Engine with Mode Switcher**
   - Toggle between Classification Baseline and Detection + SAHI modes in the UI.
   - Standard YOLOv8 detection (fast, full-frame inference).
   - SAHI Sliced Inference (slower, finds smaller calculi via patch-level analysis).
   - Confidence threshold slider (0.10–0.80, default 0.25).

2. **Out-of-Distribution (OOD) Guard**
   - Multi-heuristic CT validation rejects: Excel spreadsheets, office documents, color photographs, UI screenshots.
   - Checks: color channel divergence, border luminance, document white-fraction, dark scanner field.
   - Rejected images return `UNCERTAIN_RESULT` with no fake stone predictions.

3. **Stone Localization Table**
   - Per-stone bounding boxes, pixel dimensions, area, and confidence.
   - Annotated image with labeled bounding boxes rendered in the viewport.
   - Side-by-side Standard YOLO vs SAHI comparison modal.

4. **Clinical PDF Reports**
   - Sections: metadata, verdict banner, heuristic warnings, original + annotated images, stone table, methodology notes, and disclaimer.
   - Generated on-demand via `/api/report/{scan_id}`.

5. **Persistent Scan History**
   - SQLite database (`backend/kidney_guard.db`) using Python's built-in `sqlite3`.
   - History view with per-scan detail modal showing bounding box data.

---

## 🏗️ Architecture

```
Browser (HTML5 / CSS3 / Vanilla JS)
        │  HTTP / REST
        ▼
FastAPI Backend (Port 8000)
├── POST /api/predict         → YOLOv8 Classification
├── POST /api/detect          → YOLOv8 Detection + SAHI Localization
├── POST /api/compare         → Side-by-side YOLO vs SAHI comparison
├── GET  /api/health          → System + model status
├── GET  /api/history         → Scan records (SQLite)
├── GET  /api/history/{id}    → Single scan record
├── DELETE /api/history       → Clear scan history
├── GET  /api/image/{id}/{type} → Serve original / annotated image
└── GET  /api/report/{id}     → Download PDF clinical report

Backend Modules
├── main.py                   → FastAPI routes, lifespan, CORS
├── model_loader.py           → YOLOv8 classification model (clean_best.pt)
├── sahi_detector.py          → YOLOv8 detection + SAHI (detect_best.pt)
├── image_validation.py       → Extension check, Pillow decode, OOD heuristics
├── database.py               → SQLite schema and scan history CRUD
└── report_generator.py       → ReportLab PDF generation
```

---

## 📂 Project Structure

```
Kidney_Guard/
├── backend/
│   ├── main.py
│   ├── model_loader.py
│   ├── sahi_detector.py
│   ├── image_validation.py
│   ├── database.py
│   ├── report_generator.py
│   ├── requirements.txt
│   ├── kidney_guard.db          ← SQLite scan history
│   ├── model/
│   │   ├── clean_best.pt        ← YOLOv8n Classification (2.83 MB)
│   │   └── detect_best.pt       ← YOLOv8n Detection (6.1 MB)
│   └── uploads/                 ← Cached scan thumbnails for PDF reports
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── dataset/
│   ├── kidney_stone_detect.yaml
│   ├── images/
│   │   ├── train/   (1,236 images)
│   │   ├── val/     (255 images)
│   │   └── test/
│   └── labels/
├── colab/
│   └── Kidney_Guard_YOLOv8_Detection_Training.ipynb
├── tests/
├── .venv/                       ← Python 3.12 virtual environment
├── Dockerfile
├── render.yaml
├── run_app.bat
└── run_app.ps1
```

---

## ⚙️ Running the Application

### Prerequisites
- Python 3.12
- Virtual environment `.venv` already set up with all dependencies

### Start the Backend Server

**Windows (PowerShell)**:
```powershell
Set-Location "C:\Users\Meghashree\OneDrive\Desktop\Kidney_Guard\backend"
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**Or use the batch script**:
```
run_app.bat
```

### Open the Dashboard

Open your browser and go to:
```
http://127.0.0.1:8000
```

---

## 🔌 API Reference

### Health Check
```
GET /api/health
```
Returns model load status, classes, and system info.

### Classification (Baseline)
```
POST /api/predict
Content-Type: multipart/form-data
Body: file = <image.jpg|png>
```
Returns: `verdict`, `confidence`, `class_probabilities`, `scan_id`, `report_download_url`.

### Detection + SAHI Localization
```
POST /api/detect?use_sahi=true&confidence_threshold=0.25
Content-Type: multipart/form-data
Body: file = <image.jpg|png>
```
Returns: `verdict`, `stone_count`, `detections[]` (bbox, confidence per stone), `annotated_image_url`.

### Side-by-Side YOLO vs SAHI Comparison
```
POST /api/compare
Content-Type: multipart/form-data
Body: file = <image.jpg|png>
```
Returns: `standard_yolo.stone_count`, `sahi_sliced.stone_count`, `small_stones_delta`, `latency_overhead_ms`.

### Scan History
```
GET  /api/history?limit=50
GET  /api/history/{scan_id}
DELETE /api/history
```

### PDF Report
```
GET /api/report/{scan_id}
```
Downloads a PDF report with original + annotated images and the stone localization table.

---

## 🤖 Model Information

### Classification Model (`clean_best.pt`)
- **Architecture**: YOLOv8n-cls (nano classification)
- **Task**: Binary whole-image classification
- **Classes**: `0 = normal`, `1 = stone`
- **Training Dataset**: Cleaned CT scan dataset
- **Reported Accuracy**: 99.84% on 633-image test set
- **⚠️ Note**: Preliminary evaluation only. Independent clinical validation is required.

### Detection Model (`detect_best.pt`)
- **Architecture**: YOLOv8n-det (nano object detection)
- **Task**: Kidney stone localization with bounding boxes
- **Classes**: `0 = kidney_stone`
- **Training**: 3 CPU epochs, 1,236 train / 255 val images
- **mAP@50**: 0.411 after 3 epochs (serviceable for academic prototype)
- **⚠️ Note**: Limited training (3 epochs, CPU). Not intended for clinical use.

### SAHI Sliced Inference
- **Library**: SAHI v0.14.0
- **Slice size**: 256×256 px with 20% overlap
- **Benefit**: Detects sub-centimeter calculi missed by full-frame inference
- **Example**: Standard YOLO: 2 stones → SAHI: 9 stones on same test image

---

## 🛡️ OOD (Out-of-Distribution) Guard

The system uses 4 heuristics to reject non-CT images:

| Heuristic | Threshold | Detects |
|-----------|-----------|---------|
| Color divergence | inter-channel mean > 5.0 | Color photos, colorful screenshots |
| Border/corner brightness | border mean > 65 or max corner > 180 | White-bordered documents |
| Document luminance profile | bright fraction > 20% or mean > 125 | Excel, Word, PDF screenshots |
| Missing CT dark field | dark fraction < 15% | Everyday photos, non-CT images |

If **any** heuristic triggers → `UNCERTAIN_RESULT` with `confidence = 0.0`, no stone prediction.

---

## 📋 Dependencies

```
fastapi>=0.110.0
uvicorn[standard]>=0.28.0
ultralytics>=8.1.0
torch>=2.2.0
torchvision>=0.17.0
Pillow>=10.2.0
python-multipart>=0.0.9
reportlab>=4.1.0
pydantic>=2.6.0
httpx>=0.27.0
sahi>=0.14.0
```

> **Note**: SQLAlchemy is intentionally excluded. Python's built-in `sqlite3` is used for database functionality to avoid Windows AppControl DLL conflicts.

---

## 🔬 Ethical Commitments

1. **No fabricated predictions**: Bounding boxes and confidence scores are always genuine model outputs.
2. **No clinical claims**: mAP@50 = 0.411 is not presented as clinical-grade accuracy.
3. **OOD transparency**: Non-CT images explicitly flagged as uncertain, not silently classified.
4. **Clinician loop**: Human review panel maintains clear separation between AI predictions and expert corrections.
5. **Disclaimer everywhere**: "Research prototype only. Not intended for medical diagnosis."

---

## 🏆 College Project Context

**Project Name**: Kidney Guard — AI-Based Kidney Stone Detection and Localization System  
**Type**: Engineering Mini-Project / Research Prototype  
**Domain**: Medical Computer Vision, Deep Learning, Full-Stack Development

---

*Last updated: November 2026 | End-to-end tested with all API endpoints verified.*
