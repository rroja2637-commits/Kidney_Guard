# ==============================================================================
# Kidney Guard - Production Dockerfile
# Optimized for Hugging Face Spaces, Render, Fly.io, and Local Docker
# ==============================================================================

FROM python:3.12-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Install minimal OS dependencies required for OpenCV / Ultralytics image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-optimized PyTorch first for fast layer caching and small image footprint
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy backend requirements and install dependencies
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application and trained model
COPY backend/ ./backend/

# Copy frontend static files
COPY frontend/ ./frontend/

# Ensure runtime directories exist with appropriate permissions
RUN mkdir -p /app/backend/uploads && chmod -R 777 /app/backend/uploads

WORKDIR /app/backend

# Expose default port (7860 for Hugging Face Spaces, compatible with Render $PORT)
EXPOSE 7860

# Launch FastAPI server using Uvicorn
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
