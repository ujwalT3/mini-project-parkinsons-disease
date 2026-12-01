"""SQLite persistence layer for patient voice screening history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "screening_history.db"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS screenings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    patient_id TEXT NOT NULL,
    patient_name TEXT NOT NULL,
    age INTEGER,
    sex TEXT,
    audio_source TEXT NOT NULL,
    audio_duration_s REAL,
    risk_probability REAL NOT NULL,
    risk_tier TEXT NOT NULL,
    predicted_label INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    features_json TEXT NOT NULL,
    shap_json TEXT NOT NULL,
    drivers_json TEXT NOT NULL,
    notes TEXT DEFAULT ''
);
"""


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the screenings table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(_CREATE_TABLE_SQL)
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["features"] = json.loads(d.pop("features_json"))
    d["shap_values"] = json.loads(d.pop("shap_json"))
    d["drivers"] = json.loads(d.pop("drivers_json"))
    return d


def save_screening(
    patient_id: str,
    patient_name: str,
    age: Optional[int],
    sex: str,
    audio_source: str,
    audio_duration_s: float,
    risk_probability: float,
    risk_tier: str,
    model_name: str,
    features: Dict[str, float],
    shap_values: Dict[str, float],
    drivers: List[Dict[str, Any]],
    notes: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a completed screening record and return its new row ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    predicted_label = int(risk_probability >= 0.5)
    pid = (patient_id or "").strip() or f"PT-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    pname = (patient_name or "").strip() or "Anonymous Subject"

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO screenings (
                created_at, patient_id, patient_name, age, sex, audio_source,
                audio_duration_s, risk_probability, risk_tier, predicted_label,
                model_name, features_json, shap_json, drivers_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                pid,
                pname,
                int(age) if age is not None else None,
                sex or "Unspecified",
                audio_source,
                float(audio_duration_s),
                float(risk_probability),
                risk_tier,
                predicted_label,
                model_name,
                json.dumps(features),
                json.dumps(shap_values),
                json.dumps(drivers),
                notes or "",
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_all_screenings(
    limit: int = 200, db_path: Path = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Fetch screening records ordered newest-first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM screenings ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_screening_by_id(
    screening_id: int, db_path: Path = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Fetch a single screening record by primary key ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM screenings WHERE id = ?", (int(screening_id),)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_patient_history(
    patient_id: str, db_path: Path = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """Fetch chronological history for a given patient_id for longitudinal tracking."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM screenings WHERE patient_id = ? ORDER BY id ASC",
            (patient_id.strip(),),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def delete_screening(screening_id: int, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Delete a screening record by ID. Returns True if a row was removed."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM screenings WHERE id = ?", (int(screening_id),))
        conn.commit()
        return cur.rowcount > 0


def clear_history(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Delete all screening records. Returns number of deleted rows."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM screenings")
        conn.commit()
        return int(cur.rowcount)
