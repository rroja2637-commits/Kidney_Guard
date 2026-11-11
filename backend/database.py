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
            notes TEXT
        )
    """)
    conn.commit()
    conn.close()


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
    timestamp: Optional[str] = None
) -> Dict[str, Any]:
    """Saves a new scan record to the database."""
    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO scan_history (
            id, filename, timestamp, status, prediction,
            confidence, prob_normal, prob_stone, processing_time_ms,
            image_filename, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        notes
    ))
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
        "notes": notes
    }


def get_scan_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves recent scan records ordered by date descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, filename, timestamp, status, prediction,
               confidence, prob_normal, prob_stone, processing_time_ms,
               image_filename, notes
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
            "notes": r["notes"]
        })
    return history


def get_scan_by_id(scan_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a single scan record by its unique ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, filename, timestamp, status, prediction,
               confidence, prob_normal, prob_stone, processing_time_ms,
               image_filename, notes
        FROM scan_history
        WHERE id = ?
    """, (scan_id,))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None

    return {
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
        "notes": row["notes"]
    }


def clear_scan_history() -> int:
    """Clears all records in scan_history. Returns the number of deleted rows."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM scan_history")
    deleted_count = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted_count
