"""
Kidney Guard - Database Module (SQLite)
Uses Python's built-in sqlite3 (no external ORM or compiled DLLs needed).
Stores scan history, model predictions, confidence scores, and timestamps.
"""

import sqlite3
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

# Resolve absolute path to the database file inside the backend directory
BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "kidney_guard.db"


def get_db_connection() -> sqlite3.Connection:
    """Creates a connection to the SQLite database with Row factory enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initializes the database schema if it doesn't already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            prob_normal REAL NOT NULL,
            prob_stone REAL NOT NULL,
            processing_time_ms REAL NOT NULL,
            image_filename TEXT,
            notes TEXT,
            detections_json TEXT
        )
    """)
    try:
        cursor.execute("ALTER TABLE scan_history ADD COLUMN detections_json TEXT")
    except sqlite3.OperationalError:
        pass
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_inference_results (
            scan_id TEXT NOT NULL,
            method TEXT NOT NULL CHECK (method IN ('standard_yolo', 'sahi_sliced')),
            detections_json TEXT NOT NULL,
            annotated_image_filename TEXT,
            confidence_threshold REAL NOT NULL,
            processing_time_ms REAL NOT NULL,
            inference_time_ms REAL DEFAULT 0.0,
            preprocess_time_ms REAL DEFAULT 0.0,
            postprocess_time_ms REAL DEFAULT 0.0,
            stone_count INTEGER DEFAULT 0,
            device TEXT DEFAULT 'CPU',
            analysis_status TEXT DEFAULT 'SUCCESS',
            error_message TEXT,
            model_name TEXT,
            model_version TEXT,
            original_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (scan_id, method),
            FOREIGN KEY (scan_id) REFERENCES scan_history(id) ON DELETE CASCADE
        )
    """)
    extra_cols = [
        ("inference_time_ms", "REAL DEFAULT 0.0"),
        ("preprocess_time_ms", "REAL DEFAULT 0.0"),
        ("postprocess_time_ms", "REAL DEFAULT 0.0"),
        ("stone_count", "INTEGER DEFAULT 0"),
        ("device", "TEXT DEFAULT 'CPU'"),
        ("analysis_status", "TEXT DEFAULT 'SUCCESS'"),
        ("error_message", "TEXT"),
        ("model_name", "TEXT"),
        ("model_version", "TEXT"),
    ]
    for col_name, col_type in extra_cols:
        try:
            cursor.execute(f"ALTER TABLE scan_inference_results ADD COLUMN {col_name} {col_type}")
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()


def _upsert_scan_inference_result(
    cursor: sqlite3.Cursor,
    scan_id: str,
    method: str,
    detections_json: str,
    annotated_image_filename: Optional[str],
    confidence_threshold: float,
    processing_time_ms: float,
    original_sha256: str,
    inference_time_ms: float = 0.0,
    preprocess_time_ms: float = 0.0,
    postprocess_time_ms: float = 0.0,
    stone_count: int = 0,
    device: str = "CPU",
    analysis_status: str = "SUCCESS",
    error_message: Optional[str] = None,
    model_name: Optional[str] = None,
    model_version: Optional[str] = None,
) -> None:
    if method not in ("standard_yolo", "sahi_sliced"):
        raise ValueError(f"Unsupported inference method: {method}")

    cursor.execute("""
        INSERT INTO scan_inference_results (
            scan_id, method, detections_json, annotated_image_filename,
            confidence_threshold, processing_time_ms, original_sha256, created_at,
            inference_time_ms, preprocess_time_ms, postprocess_time_ms,
            stone_count, device, analysis_status, error_message, model_name, model_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(scan_id, method) DO UPDATE SET
            detections_json = excluded.detections_json,
            annotated_image_filename = excluded.annotated_image_filename,
            confidence_threshold = excluded.confidence_threshold,
            processing_time_ms = excluded.processing_time_ms,
            original_sha256 = excluded.original_sha256,
            created_at = excluded.created_at,
            inference_time_ms = excluded.inference_time_ms,
            preprocess_time_ms = excluded.preprocess_time_ms,
            postprocess_time_ms = excluded.postprocess_time_ms,
            stone_count = excluded.stone_count,
            device = excluded.device,
            analysis_status = excluded.analysis_status,
            error_message = excluded.error_message,
            model_name = excluded.model_name,
            model_version = excluded.model_version
    """, (
        scan_id,
        method,
        detections_json,
        annotated_image_filename,
        round(confidence_threshold, 4),
        round(processing_time_ms, 2),
        original_sha256,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        round(inference_time_ms, 2),
        round(preprocess_time_ms, 2),
        round(postprocess_time_ms, 2),
        stone_count,
        device,
        analysis_status,
        error_message,
        model_name,
        model_version,
    ))


def add_scan_record(
    scan_id: str,
    filename: str,
    status: str,
    prediction: str,
    confidence: float,
    prob_normal: float,
    prob_stone: float,
    processing_time_ms: float,
    image_filename: Optional[str] = None,
    notes: Optional[str] = None,
    timestamp: Optional[str] = None,
    detections_json: Optional[str] = None,
    inference_method: Optional[str] = None,
    annotated_image_filename: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
    original_sha256: Optional[str] = None,
    inference_time_ms: float = 0.0,
    preprocess_time_ms: float = 0.0,
    postprocess_time_ms: float = 0.0,
    stone_count: int = 0,
    device: str = "CPU",
    analysis_status: str = "SUCCESS",
    error_message: Optional[str] = None,
    model_name: Optional[str] = None,
    model_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves a new scan record to the database."""
    if inference_method is not None:
        if inference_method not in ("standard_yolo", "sahi_sliced"):
            raise ValueError(f"Unsupported inference method: {inference_method}")
        if detections_json is None or confidence_threshold is None or original_sha256 is None:
            raise ValueError("Method results require detections, threshold, and original image hash")

    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO scan_history (
            id, filename, timestamp, status, prediction,
            confidence, prob_normal, prob_stone, processing_time_ms,
            image_filename, notes, detections_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        scan_id,
        filename,
        timestamp,
        status,
        prediction,
        round(confidence, 4),
        round(prob_normal, 4),
        round(prob_stone, 4),
        round(processing_time_ms, 2),
        image_filename,
        notes,
        detections_json
    ))
    if inference_method is not None:
        _upsert_scan_inference_result(
            cursor,
            scan_id,
            inference_method,
            detections_json,
            annotated_image_filename,
            confidence_threshold,
            processing_time_ms,
            original_sha256,
            inference_time_ms=inference_time_ms,
            preprocess_time_ms=preprocess_time_ms,
            postprocess_time_ms=postprocess_time_ms,
            stone_count=stone_count,
            device=device,
            analysis_status=analysis_status,
            error_message=error_message,
            model_name=model_name,
            model_version=model_version,
        )
    conn.commit()
    conn.close()

    return {
        "id": scan_id,
        "filename": filename,
        "timestamp": timestamp,
        "status": status,
        "prediction": prediction,
        "confidence": confidence,
        "prob_normal": prob_normal,
        "prob_stone": prob_stone,
        "processing_time_ms": processing_time_ms,
        "image_filename": image_filename,
        "notes": notes,
        "detections_json": detections_json
    }


def get_scan_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves recent scan records ordered by date descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, filename, timestamp, status, prediction,
               confidence, prob_normal, prob_stone, processing_time_ms,
               image_filename, notes, detections_json
        FROM scan_history
        ORDER BY timestamp DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    history = []
    for r in rows:
        history.append({
            "id": r["id"],
            "filename": r["filename"],
            "timestamp": r["timestamp"],
            "status": r["status"],
            "prediction": r["prediction"],
            "confidence": float(r["confidence"]),
            "prob_normal": float(r["prob_normal"]),
            "prob_stone": float(r["prob_stone"]),
            "processing_time_ms": float(r["processing_time_ms"]),
            "image_filename": r["image_filename"],
            "notes": r["notes"],
            "detections_json": r["detections_json"] if "detections_json" in r.keys() else None
        })
    return history


def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a single scan record by its unique ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, filename, timestamp, status, prediction,
               confidence, prob_normal, prob_stone, processing_time_ms,
               image_filename, notes, detections_json
        FROM scan_history
        WHERE id = ?
    """, (scan_id,))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    record = {
        "id": row["id"],
        "filename": row["filename"],
        "timestamp": row["timestamp"],
        "status": row["status"],
        "prediction": row["prediction"],
        "confidence": float(row["confidence"]),
        "prob_normal": float(row["prob_normal"]),
        "prob_stone": float(row["prob_stone"]),
        "processing_time_ms": float(row["processing_time_ms"]),
        "image_filename": row["image_filename"],
        "notes": row["notes"],
        "detections_json": row["detections_json"] if "detections_json" in row.keys() else None
    }
    record["method_results"] = get_scan_inference_results(scan_id)
    return record


def get_scan_inference_results(scan_id: str) -> List[Dict[str, Any]]:
    """Returns the independently stored inference results for one scan."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT scan_id, method, detections_json, annotated_image_filename,
               confidence_threshold, processing_time_ms, original_sha256, created_at,
               inference_time_ms, preprocess_time_ms, postprocess_time_ms,
               stone_count, device, analysis_status, error_message, model_name, model_version
        FROM scan_inference_results
        WHERE scan_id = ?
        ORDER BY CASE method WHEN 'standard_yolo' THEN 0 ELSE 1 END
    """, (scan_id,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def save_scan_inference_result(
    scan_id: str,
    method: str,
    detections_json: str,
    annotated_image_filename: Optional[str],
    confidence_threshold: float,
    processing_time_ms: float,
    original_sha256: str,
    inference_time_ms: float = 0.0,
    preprocess_time_ms: float = 0.0,
    postprocess_time_ms: float = 0.0,
    stone_count: int = 0,
    device: str = "CPU",
    analysis_status: str = "SUCCESS",
    error_message: Optional[str] = None,
    model_name: Optional[str] = None,
    model_version: Optional[str] = None,
) -> None:
    """Adds or replaces only the selected method's result for an existing scan."""
    if method not in ("standard_yolo", "sahi_sliced"):
        raise ValueError(f"Unsupported inference method: {method}")
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM scan_history WHERE id = ?", (scan_id,))
    if cursor.fetchone() is None:
        conn.close()
        raise ValueError(f"Scan record does not exist: {scan_id}")
    _upsert_scan_inference_result(
        cursor,
        scan_id,
        method,
        detections_json,
        annotated_image_filename,
        confidence_threshold,
        processing_time_ms,
        original_sha256,
        inference_time_ms=inference_time_ms,
        preprocess_time_ms=preprocess_time_ms,
        postprocess_time_ms=postprocess_time_ms,
        stone_count=stone_count,
        device=device,
        analysis_status=analysis_status,
        error_message=error_message,
        model_name=model_name,
        model_version=model_version,
    )
    conn.commit()
    conn.close()


def clear_scan_history() -> int:
    """Clears all records in scan_history. Returns the number of deleted rows."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM scan_inference_results")
    cursor.execute("DELETE FROM scan_history")
    deleted_count = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted_count
