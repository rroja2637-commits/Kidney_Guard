# Kidney Guard – Project Setup & Execution Guide

This guide provides beginner-friendly, step-by-step instructions to configure, run, and test Kidney Guard on a local Windows development machine.

---

## 📋 Prerequisites

Ensure the following tools are installed on your system:
- **Operating System**: Windows 10 or 11 (64-bit)
- **Python**: Version 3.12 (or 3.10+)
- **Git**: For version control
- **Web Browser**: Google Chrome, Mozilla Firefox, or Microsoft Edge

---

## 📁 Project Directory Verification

Your workspace should be located at:
`C:\Users\Meghashree\OneDrive\Desktop\Kidney_Guard`

Key directories and files:
- `backend/model/clean_best.pt` : YOLOv8 classification weights (~2.96 MB)
- `backend/main.py` : FastAPI server
- `frontend/index.html` : Dashboard user interface
- `run_app.bat` : 1-click startup batch script

---

## 🚀 Setup Instructions

### Step 1: Open PowerShell / Command Prompt
Press `Win + R`, type `powershell`, and press Enter. Navigate to the project root:
```powershell
cd C:\Users\Meghashree\OneDrive\Desktop\Kidney_Guard
```

### Step 2: Virtual Environment Configuration
If `.venv` already exists in your workspace:
```powershell
# Activate existing virtual environment in PowerShell
.\.venv\Scripts\Activate.ps1
```
*(If you encounter an execution policy error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and then run the command again).*

If creating a new virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies
Run:
```powershell
pip install --upgrade pip
pip install -r backend/requirements.txt
```

> **Important Note on SQLAlchemy**:
> Do NOT install or re-add SQLAlchemy. On certain Windows systems, Windows Application Control (WDAC) blocks compiled DLLs required by SQLAlchemy. Kidney Guard uses Python's built-in `sqlite3` library, which requires zero external binary drivers and runs natively without security blocks.

---

## 🏃 Running the Application

### Method 1: Using the 1-Click Launcher (Recommended)
Double-click `run_app.bat` inside the project folder.
This will:
1. Automatically activate the virtual environment.
2. Launch the FastAPI Uvicorn web server on `http://127.0.0.1:8000`.
3. Open your web browser directly to the Kidney Guard dashboard.

### Method 2: Manual Terminal Command
With the virtual environment activated, run:
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload
```

Output should show:
```text
INFO:     Started server process
INFO:     Waiting for application startup.
2026-11-11 ... [INFO] Initializing Kidney Guard backend...
2026-11-11 ... [INFO] Database schema initialized.
2026-11-11 ... [INFO] Loading YOLOv8 classification model...
2026-11-11 ... [INFO] Model loaded successfully. Task: classify
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

---

## 🖥️ Using the Kidney Guard Dashboard

1. Open your browser and go to: `http://127.0.0.1:8000`
2. **Dashboard Overview**: Check recent scan metrics and system status (a glowing green indicator indicates active connection to the YOLOv8 model).
3. **Scan CT**:
   - Drag and drop or browse to select a CT image (`.jpg`, `.jpeg`, `.png`, or `.webp`).
   - Click **Run Kidney Stone Analysis**.
   - Review classification result (`STONE DETECTED`, `NO STONE CLASSIFIED`, or `UNCERTAIN RESULT`).
   - Inspect the calibrated class probability distribution bars.
   - Click **Download Clinical Summary (PDF)** to generate an official ReportLab medical report.
4. **Scan History**:
   - View past records stored in the SQLite database.
   - Re-download reports or click **Clear All Scans** to reset history.

---

## 🛑 Stopping the Server
In the PowerShell/Command Prompt window where Uvicorn is running, press:
```text
Ctrl + C
```
