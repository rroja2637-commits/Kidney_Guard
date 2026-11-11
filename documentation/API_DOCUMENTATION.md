# Kidney Guard – REST API Documentation

Kidney Guard provides a complete RESTful API built on **FastAPI** with automatic Swagger documentation available at `/docs` when the server is running.

- **Base URL (Local)**: `http://127.0.0.1:8000`
- **Interactive Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc UI**: `http://127.0.0.1:8000/redoc`

---

## 1. System Health & Readiness

### `GET /api/health`
Checks whether the backend service is operational and if the YOLOv8 classification model is loaded in memory.

#### Request
```bash
curl -X GET http://127.0.0.1:8000/api/health
```

#### Response (200 OK)
```json
{
  "status": "online",
  "service": "Kidney Guard Medical AI API",
  "model_loaded": true,
  "model_task": "classify",
  "classes": {
    "0": "normal",
    "1": "stone"
  },
  "disclaimer": "Research prototype only. Not intended for medical diagnosis."
}
```

---

## 2. CT Image Classification & Inference

### `POST /api/predict`
Accepts a multipart file upload (`image`), validates image integrity and CT visual heuristics, runs YOLOv8 classification inference, and persists the audit record in SQLite.

#### Request
- **Content-Type**: `multipart/form-data`
- **Parameter**: `file` (Binary image file: `.jpg`, `.jpeg`, `.png`, or `.webp`)

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@sample_ct_scan.jpg"
```

#### Response (200 OK) — Stone Detected
```json
{
  "scan_id": "KG-8E7D1A9F",
  "filename": "sample_ct_scan.jpg",
  "timestamp": "2026-11-11T20:45:10Z",
  "status": "STONE_DETECTED",
  "prediction": "stone",
  "confidence": 0.9984,
  "confidence_percentage": 99.84,
  "class_probabilities": {
    "normal": 0.0016,
    "stone": 0.9984
  },
  "processing_time_ms": 32.4,
  "clinical_note": "Calculi pattern identified by YOLOv8 classification. Immediate radiological review recommended.",
  "heuristic_warning": null,
  "report_download_url": "/api/report/KG-8E7D1A9F",
  "disclaimer": "Research prototype only. Not intended for medical diagnosis."
}
```

#### Response (200 OK) — Out-of-Distribution / Excel Screenshot Detected
When an Excel spreadsheet, white-bordered document, or non-CT image is submitted:
```json
{
  "scan_id": "KG-2F109C4B",
  "filename": "screenshot_excel.png",
  "timestamp": "2026-11-11T20:46:02Z",
  "status": "UNCERTAIN_RESULT",
  "prediction": "uncertain",
  "confidence": 0.50,
  "confidence_percentage": 50.0,
  "class_probabilities": {
    "normal": 0.50,
    "stone": 0.50
  },
  "processing_time_ms": 14.1,
  "clinical_note": "Potential out-of-distribution image or document screenshot detected. Manual clinical scan required.",
  "heuristic_warning": "Uploaded image exhibits visual characteristics inconsistent with abdominal CT (e.g., white background borders or non-grayscale color distribution).",
  "report_download_url": "/api/report/KG-2F109C4B",
  "disclaimer": "Research prototype only. Not intended for medical diagnosis."
}
```

#### Error Response (400 Bad Request) — Unsupported Format
```json
{
  "detail": "Invalid file format (.xlsx). Supported formats: .jpg, .jpeg, .png, .webp"
}
```

---

## 3. Scan History Retrieval

### `GET /api/history`
Retrieves stored scan logs from the SQLite database.

#### Query Parameters
- `limit` (optional, integer, default: `50`): Maximum records to retrieve.

```bash
curl -X GET "http://127.0.0.1:8000/api/history?limit=10"
```

#### Response (200 OK)
```json
[
  {
    "id": "KG-8E7D1A9F",
    "filename": "sample_ct_scan.jpg",
    "timestamp": "2026-11-11T20:45:10Z",
    "status": "STONE_DETECTED",
    "prediction": "stone",
    "confidence": 0.9984,
    "prob_normal": 0.0016,
    "prob_stone": 0.9984,
    "processing_time_ms": 32.4,
    "image_filename": "KG-8E7D1A9F_sample_ct_scan.jpg",
    "notes": "Calculi pattern identified by YOLOv8 classification."
  }
]
```

---

## 4. Single Scan Inspection

### `GET /api/history/{scan_id}`
Fetches telemetry and database records for an individual scan identifier.

```bash
curl -X GET http://127.0.0.1:8000/api/history/KG-8E7D1A9F
```

---

## 5. Clear History

### `DELETE /api/history`
Purges all scan logs and cached thumbnails from the local database.

#### Request
```bash
curl -X DELETE http://127.0.0.1:8000/api/history
```

#### Response (200 OK)
```json
{
  "status": "success",
  "message": "Scan history cleared successfully."
}
```

---

## 6. PDF Clinical Summary Report

### `GET /api/report/{scan_id}`
Generates and downloads a multi-section PDF document compiled dynamically with ReportLab.

#### Request
```bash
curl -X GET http://127.0.0.1:8000/api/report/KG-8E7D1A9F --output report.pdf
```

#### Response Headers
- `Content-Type`: `application/pdf`
- `Content-Disposition`: `attachment; filename="KidneyGuard_Report_KG-8E7D1A9F.pdf"`
