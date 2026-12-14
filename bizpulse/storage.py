"""SQLite metadata and filesystem storage for separate raw/clean uploads."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_HOME = Path(os.environ.get("BIZPULSE_DATA_DIR", PROJECT_ROOT / ".bizpulse"))
DB_PATH = DATA_HOME / "bizpulse.sqlite3"
UPLOAD_DIR = DATA_HOME / "uploads"


def get_connection() -> sqlite3.Connection:
    DATA_HOME.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY, dataset_type TEXT NOT NULL, original_name TEXT NOT NULL,
                raw_path TEXT NOT NULL, clean_path TEXT NOT NULL, uploaded_at TEXT NOT NULL,
                row_count INTEGER NOT NULL, quality_json TEXT NOT NULL, mapping_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS saved_configs (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, config_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS report_history (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, format TEXT NOT NULL,
                created_at TEXT NOT NULL, filter_json TEXT NOT NULL, summary_json TEXT NOT NULL,
                file_path TEXT
            );
            CREATE TABLE IF NOT EXISTS analysis_history (
                id TEXT PRIMARY KEY, analysis_type TEXT NOT NULL, created_at TEXT NOT NULL, result_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS contact_requests (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                topic TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL
            );
        """)
        report_columns = {row["name"] for row in conn.execute("PRAGMA table_info(report_history)").fetchall()}
        if "file_path" not in report_columns:
            conn.execute("ALTER TABLE report_history ADD COLUMN file_path TEXT")


def save_dataset(dataset_type: str, filename: str, raw_bytes: bytes, raw_frame: pd.DataFrame,
                 clean_frame: pd.DataFrame, quality: dict[str, Any], mapping: dict[str, Any]) -> dict[str, Any]:
    init_db()
    dataset_id = uuid.uuid4().hex
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:100] or "upload.csv"
    suffix = Path(filename).suffix.lower() if Path(filename).suffix else ".csv"
    raw_path = UPLOAD_DIR / f"{dataset_id}_{safe_name}"
    if suffix not in {".csv", ".xlsx", ".xlsm"}:
        suffix = ".csv"
        raw_path = raw_path.with_suffix(suffix)
    clean_path = UPLOAD_DIR / f"{dataset_id}_{dataset_type}_clean.csv"
    raw_path.write_bytes(raw_bytes)
    clean_frame.to_csv(clean_path, index=False)
    created = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("UPDATE datasets SET active=0 WHERE dataset_type=?", (dataset_type,))
        conn.execute("INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?,?,1)",
                     (dataset_id, dataset_type, safe_name, str(raw_path), str(clean_path), created,
                      int(len(raw_frame)), json.dumps(quality, default=str), json.dumps(mapping, default=str)))
    return {"id": dataset_id, "dataset_type": dataset_type, "original_name": safe_name,
            "raw_path": str(raw_path), "clean_path": str(clean_path), "uploaded_at": created,
            "row_count": len(raw_frame), "quality": quality, "mapping": mapping}


def load_active_datasets() -> dict[str, dict[str, Any]]:
    init_db()
    result: dict[str, dict[str, Any]] = {}
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM datasets WHERE active=1 ORDER BY uploaded_at DESC").fetchall()
    for row in rows:
        try:
            clean = pd.read_csv(row["clean_path"])
            if "transaction_date" in clean: clean["transaction_date"] = pd.to_datetime(clean["transaction_date"], errors="coerce")
            if "expense_date" in clean: clean["expense_date"] = pd.to_datetime(clean["expense_date"], errors="coerce")
            path = Path(row["raw_path"])
            mapping = json.loads(row["mapping_json"])
            sheet_name = mapping.get("__sheet_name__", 0)
            raw = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl") if path.suffix.lower() in {".xlsx", ".xlsm"} else pd.read_csv(path)
            result[row["dataset_type"]] = {"raw": raw, "clean": clean, "quality": json.loads(row["quality_json"]),
                                            "mapping": mapping, "filename": row["original_name"],
                                            "persisted": True, "id": row["id"]}
        except (OSError, ValueError, pd.errors.ParserError):
            continue
    return result


def save_config(name: str, config: dict[str, Any]) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("INSERT INTO saved_configs VALUES (?,?,?,?)",
                     (uuid.uuid4().hex, name, json.dumps(config, default=str), datetime.now(timezone.utc).isoformat()))


def list_configs() -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM saved_configs ORDER BY created_at DESC").fetchall()
    return [dict(row) | {"config": json.loads(row["config_json"])} for row in rows]


def save_report_history(title: str, fmt: str, filters: dict[str, Any], summary: dict[str, Any],
                        content: bytes | None = None, extension: str = ".pdf") -> str:
    init_db()
    report_id = uuid.uuid4().hex
    report_dir = DATA_HOME / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    file_path = None
    if content is not None:
        normalized_extension = extension if extension.startswith(".") else f".{extension}"
        file_path = str(report_dir / f"{report_id}{normalized_extension}")
        Path(file_path).write_bytes(content)
    with get_connection() as conn:
        conn.execute("INSERT INTO report_history (id,title,format,created_at,filter_json,summary_json,file_path) VALUES (?,?,?,?,?,?,?)",
                     (report_id, title, fmt, datetime.now(timezone.utc).isoformat(),
                      json.dumps(filters, default=str), json.dumps(summary, default=str), file_path))
    return report_id


def list_report_history(limit: int = 30) -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM report_history ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(row) for row in rows]


def read_saved_report(path: str) -> bytes | None:
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def save_analysis_history(analysis_type: str, result: dict[str, Any]) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("INSERT INTO analysis_history VALUES (?,?,?,?)",
                     (uuid.uuid4().hex, analysis_type, datetime.now(timezone.utc).isoformat(), json.dumps(result, default=str)))


def save_contact_request(name: str, email: str, topic: str, message: str) -> str:
    """Save a contact form message locally; no email is sent by this demo app."""
    init_db()
    request_id = uuid.uuid4().hex
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO contact_requests VALUES (?,?,?,?,?,?)",
            (request_id, name.strip(), email.strip(), topic.strip(), message.strip(), datetime.now(timezone.utc).isoformat()),
        )
    return request_id


def reset_demo_environment() -> None:
    """Remove app-owned uploaded data and saved metadata; leave bundled sample_data intact."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT raw_path, clean_path FROM datasets").fetchall()
        for row in rows:
            for key in ("raw_path", "clean_path"):
                try:
                    Path(row[key]).unlink(missing_ok=True)
                except OSError:
                    pass
        conn.executescript("DELETE FROM datasets; DELETE FROM saved_configs; DELETE FROM report_history; DELETE FROM analysis_history; DELETE FROM contact_requests;")
        report_dir = DATA_HOME / "reports"
        if report_dir.exists():
            for report_path in report_dir.glob("*"):
                try:
                    report_path.unlink(missing_ok=True)
                except OSError:
                    pass
