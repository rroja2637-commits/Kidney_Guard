# Kidney Guard – Public Cloud Deployment Guide

This guide describes how to deploy Kidney Guard to a public cloud environment to obtain a live, publicly accessible **HTTPS** website for project reviews, college evaluations, and remote demonstrations.

---

## 🌟 Recommended Option 1: Hugging Face Spaces (100% Free, Permanent HTTPS)

[Hugging Face Spaces](https://huggingface.co/spaces) is the optimal platform for machine learning applications. It provides:
- **Free CPU Tier**: 2 vCPUs, 16 GB RAM (ideal for PyTorch/YOLO inference)
- **Automatic HTTPS**: Custom subdomain `https://<your-username>-kidney-guard.hf.space`
- **Zero Cold-Start DB Friction**: Runs SQLite directly in the container
- **No Credit Card Required**

### Step-by-Step Instructions:

1. **Sign up or log in to Hugging Face**:
   Visit [https://huggingface.co/join](https://huggingface.co/join).

2. **Create a New Space**:
   - Go to [https://huggingface.co/new-space](https://huggingface.co/new-space).
   - **Space Name**: `kidney-guard-ai`
   - **License**: `mit` or `apache-2.0`
   - **Space SDK**: Select **Docker** -> **Blank**
   - **Space Hardware**: Free (2 vCPU · 16GB RAM)
   - Click **Create Space**.

3. **Deploy from Your Local Repository**:
   Hugging Face provides a Git remote URL for your Space:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/kidney-guard-ai
   ```
   *(When prompted for credentials, use your Hugging Face username and an Access Token generated from [Settings -> Access Tokens](https://huggingface.co/settings/tokens)).*

4. **Push the Workspace to Hugging Face**:
   ```bash
   git add .
   git commit -m "Deploy Kidney Guard AI to Hugging Face Spaces"
   git push space master:main
   ```

5. **Live Verification**:
   Hugging Face will automatically build using the included `Dockerfile` and launch your application at:
   `https://<your-username>-kidney-guard-ai.hf.space`

---

## 🌐 Option 2: Render (Free Web Service)

[Render](https://render.com) offers free web hosting with automatic continuous deployment from GitHub.

### Step-by-Step Instructions:

1. **Push your code to GitHub**:
   - Create a new repository on [GitHub](https://github.com/new) named `Kidney_Guard`.
   - In your local terminal:
     ```bash
     git remote add origin https://github.com/<your-github-username>/Kidney_Guard.git
     git branch -M main
     git push -u origin main
     ```

2. **Connect to Render**:
   - Log in at [https://dashboard.render.com](https://dashboard.render.com).
   - Click **New +** and select **Web Service**.
   - Choose **Build and deploy from a Git repository** and connect your `Kidney_Guard` repo.

3. **Configure Service**:
   - **Name**: `kidney-guard`
   - **Runtime**: **Docker** (Render will detect the root `Dockerfile` automatically)
     *OR* **Python 3** with:
     - **Build Command**: `pip install -r backend/requirements.txt`
     - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT --app-dir backend`
   - **Instance Type**: **Free**

4. **Deploy**:
   - Click **Create Web Service**.
   - Render compiles the image and provides an HTTPS URL like:
     `https://kidney-guard.onrender.com`

---

## ⚡ Option 3: Instant Public HTTPS Tunnel (Live Demo from Local Laptop)

If you need a live public HTTPS link immediately for an evaluator without waiting for cloud builds:

1. Double-click `run_app.bat` to ensure Kidney Guard is running locally on port 8000.
2. In a second window, double-click:
   ```bat
   start_public_tunnel.bat
   ```
3. The script will initialize a secure HTTPS tunnel via **Cloudflare Quick Tunnel** or **LocalTunnel** and print a temporary public URL:
   ```text
   +--------------------------------------------------------------------------------------------+
   |  Your quick tunnel has been created! Visit it at:                                          |
   |  https://unique-subdomain.trycloudflare.com                                                |
   +--------------------------------------------------------------------------------------------+
   ```
4. Share this HTTPS link with your college guide or external reviewers; it connects directly and securely to your local FastAPI backend!

---

## 🔒 Security & Deployment Checklist
- [x] Model weights (`clean_best.pt`) tracked in Git (< 3 MB).
- [x] Large raw image datasets (`dataset/raw/*`) excluded from git and Docker context via `.gitignore` and `.dockerignore`.
- [x] Database uses native zero-DLL `sqlite3` (`backend/kidney_guard.db`).
- [x] CORS middleware configured to accept standard local and cloud origin headers.
- [x] Disclaimers prominently displayed across UI, API, and PDF downloads.
