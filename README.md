# Kidney Guard – AI-Based Kidney Stone Classification & Analysis System

[![Project Status: Complete](https://img.shields.io/badge/Project%20Status-Complete%20%26%20Tested-brightgreen.svg)](#)
[![Python Version](https://img.shields.io/badge/Python-3.12-blue.svg)](#)
[![Framework](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](#)
[![Model](https://img.shields.io/badge/Ultralytics-YOLOv8%20Classify-00FFFF.svg)](#)
[![License](https://img.shields.io/badge/Academic%20License-Research%20Only-orange.svg)](#)

> **Important Medical Disclaimer**: Research prototype only. Not certified as a clinical medical device. Not intended for direct medical diagnosis or treatment planning. All AI-assisted triage outputs must be verified by a board-certified radiologist.

---

## 📌 Project Overview
**Kidney Guard** is an end-to-end medical AI application for rapid screening and triage of kidney stones (nephrolithiasis) from abdominal computed tomography (CT) scans. Built using a fine-tuned **YOLOv8 image classification** model (`clean_best.pt`), the system processes coronal/axial CT scans, predicts the presence or absence of calculi, calculates calibrated confidence scores, and produces downloadable clinical PDF reports.

### Key Capabilities & Scientific Integrity
1. **Ultralytics YOLOv8 Classification Engine**:
   - Class 0: `Normal` (No calculi detected)
   - Class 1: `Stone` (Nephrolithiasis calculi present)
   - *Academic Scope Note*: This model performs **whole-image classification**, not spatial object detection. To maintain medical ethics and scientific honesty, **no fabricated bounding boxes or artificial coordinates are rendered**.
2. **Out-of-Distribution (OOD) & Excel Screenshot Defense**:
   - Real-world clinical AI models are often misled by non-medical images (e.g. users uploading spreadsheets, photos, or documents).
   - Kidney Guard incorporates dual-layer validation:
     - **File Integrity**: Magic byte validation rejecting corrupted files, PDFs, or office documents disguised as images.
     - **CT Heuristic Analyzer**: Color channel variance testing ($< 25$) and corner luminance checks ($< 210$) to flag white-bordered documents, desktop screenshots, and colorful photographs as *Uncertain/Non-CT Scans*.
3. **Persistent Scan History**:
   - Built using Python's native `sqlite3` engine (`backend/kidney_guard.db`).
   - Compliant with strict security policies (no compiled external C/C++ DLLs required).
4. **Automated Clinical PDF Generator**:
   - Generates multi-section, publication-grade patient summary reports with ReportLab.
   - Embeds image thumbnails, class probability breakdown charts, technical telemetry, and medical disclaimers.
5. **Modern Dark Navy & Purple Glassmorphism Dashboard**:
   - Responsive UI built with semantic HTML5, modern CSS3, and vanilla JavaScript.
   - Dynamic tabs: Dashboard, Scan CT, Scan History, and Academic About.

---

## 🏗️ System Architecture

```text
                               +----------------------------------------+
                               |        Client Web Browser              |
                               | (HTML5 / Vanilla JS / Glassmorphism)   |
                               +-------------------+--------------------+
                                                   | HTTP / REST
                                                   v
+---------------------------------------------------------------------------------------------------+
| FastAPI Backend Server (Port 8000 / 7860)                                                         |
|                                                                                                   |
|  [Static Files Handler]          [Input Image Validation]            [Model Inference Service]   |
|  - GET / (Dashboard)             - Extension & Magic Bytes           - YOLOv8 Classification     |
|  - GET /style.css                - Integrity & Dimension Check       - Probability Softmax       |
|  - GET /script.js                - Non-CT / Excel Heuristics         - Telemetry & Timing        |
|                                                                                                   |
|  [SQLite Database Engine]        [PDF Report Engine]                 [REST API Endpoints]         |
|  - Python sqlite3                - ReportLab Flowable Canvas         - GET /api/health           |
|  - backend/kidney_guard.db       - Thumbnail rendering               - POST /api/predict         |
|  - Full scan audit logs          - Instant PDF Streaming             - GET /api/history          |
+---------------------------------------------------------------------------------------------------+
```

---

## 📂 Project Structure

```text
Kidney_Guard/
├── backend/
│   ├── model/
│   │   └── clean_best.pt          # Fine-tuned YOLOv8 classification model weights (~2.96 MB)
│   ├── database.py                # Native Python sqlite3 scan history persistence
│   ├── image_validation.py        # File integrity, MIME checks, & CT/Excel heuristic filters
│   ├── model_loader.py            # Singleton YOLOv8 loader & inference runner
│   ├── report_generator.py        # ReportLab automated PDF clinical report generator
│   ├── main.py                    # FastAPI application, route handlers, & static file serving
│   └── requirements.txt           # Python dependency specifications
│
├── frontend/
│   ├── index.html                 # Dark navy glassmorphism dashboard UI
│   ├── style.css                  # Responsive styles, glowing orbs, & probability bars
│   └── script.js                  # Frontend controllers, API fetch requests, & DOM handlers
│
├── dataset/
│   ├── raw/                       # RenSeg-KidneyCT raw scans (Normal, Stone, Tumor)
│   ├── processed/                 # Processed & cleaned evaluation subsets
│   └── images/                    # YOLO split directories
│
├── documentation/
│   ├── PROJECT_SETUP.md           # Step-by-step local setup guide for beginners
│   ├── API_DOCUMENTATION.md       # Comprehensive REST API reference & curl examples
│   ├── TESTING_REPORT.md          # Full test suite report & OOD validation results
│   └── DEPLOYMENT_GUIDE.md        # Hugging Face Spaces & Render deployment instructions
│
├── Dockerfile                     # Container definition optimized for CPU PyTorch & Hugging Face
├── .dockerignore                  # Docker exclusion rules (prevents dataset copying)
├── render.yaml                    # 1-Click Render configuration
├── Procfile                       # Process launcher for cloud PaaS
├── run_app.bat                    # 1-Click Windows Batch launcher
├── run_app.ps1                    # 1-Click Windows PowerShell launcher
├── start_public_tunnel.bat        # 1-Click Cloudflare/LocalTunnel HTTPS public exposure
├── .gitignore                     # Git tracking rules (tracks weights, ignores big raw data)
└── README.md                      # Primary project documentation
```

---

## 🚀 Quick Start Guide (Local Setup)

### Option 1: 1-Click Windows Launcher (Easiest)
Simply double-click:
```bat
run_app.bat
```
This automatically activates `.venv`, boots the FastAPI server on port 8000, and opens `http://127.0.0.1:8000` in your default browser.

### Option 2: Manual Terminal Setup
1. **Open PowerShell in the project root**:
   ```powershell
   cd C:\Users\Meghashree\OneDrive\Desktop\Kidney_Guard
   ```
2. **Activate the Python virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. **Verify installed packages**:
   ```powershell
   pip install -r backend/requirements.txt
   ```
4. **Launch the FastAPI application**:
   ```powershell
   uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload
   ```
5. **Open your browser**:
   Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000).

---

## 🌐 Public Deployment

Kidney Guard is pre-configured for free cloud hosting with zero cold-start database friction.

### Method A: Hugging Face Spaces (Recommended — 100% Free HTTPS)
1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Space Name: `kidney-guard-ai`.
3. Select SDK: **Docker** (Blank).
4. Clone the space repository locally or push your files via Git:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/kidney-guard-ai
   git push space master:main
   ```
5. Hugging Face automatically builds the provided `Dockerfile` and deploys the live app to:
   `https://<your-username>-kidney-guard-ai.hf.space`

### Method B: Render / Railway
1. Push this repository to GitHub.
2. In [Render](https://render.com), click **New Web Service** and select your GitHub repo.
3. Render automatically reads `render.yaml` or `Dockerfile`.
4. Deploy — your app is live on a secure `https://kidney-guard-ai.onrender.com` URL.

### Method C: Instant Public HTTPS Tunnel (Live Demo from your Laptop)
To show a working live URL immediately without waiting for cloud builds:
1. Start the app via `run_app.bat`.
2. Double-click `start_public_tunnel.bat`.
3. Cloudflare or LocalTunnel will generate an instant public HTTPS link (e.g., `https://xxxxx.trycloudflare.com`) accessible from anywhere.

---

## 📡 REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Kidney Guard web dashboard |
| `GET` | `/api/health` | Returns service status, model readiness, and classes |
| `POST` | `/api/predict` | Uploads CT image, returns classification & probabilities |
| `GET` | `/api/history` | Returns the recent scan history list from SQLite |
| `GET` | `/api/history/{scan_id}` | Retrieves detailed telemetry for a single scan |
| `DELETE` | `/api/history` | Clears all stored scan records |
| `GET` | `/api/report/{scan_id}` | Generates and streams a professional ReportLab PDF |

For complete request and response schemas, see [documentation/API_DOCUMENTATION.md](file:///c:/Users/Meghashree/OneDrive/Desktop/Kidney_Guard/documentation/API_DOCUMENTATION.md).

---

## 🧪 Scientific Validation & Out-Of-Distribution Robustness

During evaluation, pure neural network classifiers can mistakenly assign high stone confidence to non-medical images (such as Excel spreadsheets) because the softmax distribution must sum to 1.0.

Kidney Guard addresses this through a layered heuristic defense:
```text
           [Uploaded File]
                 |
     (Format & Magic Bytes Valid?) ---> NO ---> Reject (HTTP 400)
                 | YES
     (Corner Brightness > 210?)    ---> YES --> Flag: UNCERTAIN_RESULT (Document/Screenshot)
                 | NO
     (Color Variance > 25.0?)      ---> YES --> Flag: UNCERTAIN_RESULT (Non-CT Color Photo)
                 | NO
     [Pass to YOLOv8 Classification Engine]
                 |
     Returns calibrated probabilities: P(Normal) vs P(Stone)
```

See [documentation/TESTING_REPORT.md](file:///c:/Users/Meghashree/OneDrive/Desktop/Kidney_Guard/documentation/TESTING_REPORT.md) for full empirical benchmarks.

---

## 📄 License & Academic Attribution
Developed as an engineering mini-project for kidney stone triage research.
Dataset attribution: RenSeg-KidneyCT Abdominal CT Dataset.
Model Architecture: Ultralytics YOLOv8.
Report Generation: ReportLab Open-Source Toolkit.
