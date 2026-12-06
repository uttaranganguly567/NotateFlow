"""Job store abstraction and SQLite implementation for tracking transcription jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .schemas import JobParameters, JobStatus


@dataclass
class JobRecord:
    """Internal representation of a transcription job."""

    job_id: str
    status: JobStatus
    original_filename: str
    parameters: JobParameters
    created_at: datetime
    completed_at: Optional[datetime] = None
    stage_timings: Dict[str, float] = field(default_factory=dict)
    musicxml_path: Optional[str] = None
    midi_path: Optional[str] = None
    error_message: Optional[str] = None


class JobStore(ABC):
    """Abstract interface for job persistence."""

    @abstractmethod
    def create_job(self, record: JobRecord) -> JobRecord:
        """Insert a new job record."""

    @abstractmethod
    def get_job(self, job_id: str) -> Optional[JobRecord]:
        """Retrieve a job record by ID."""

    @abstractmethod
    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        completed_at: Optional[datetime] = None,
        stage_timings: Optional[Dict[str, float]] = None,
        musicxml_path: Optional[str] = None,
        midi_path: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Optional[JobRecord]:
        """Update mutable fields on an existing job record."""

    @abstractmethod
    def list_jobs(self, limit: int = 20, offset: int = 0) -> Tuple[List[JobRecord], int]:
        """Return (jobs_page, total_count) ordered newest first."""


class SQLiteJobStore(JobStore):
    """Thread-safe SQLite implementation of JobStore for local development."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    stage_timings_json TEXT NOT NULL,
                    musicxml_path TEXT,
                    midi_path TEXT,
                    error_message TEXT
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=row["job_id"],
            status=JobStatus(row["status"]),
            original_filename=row["original_filename"],
            parameters=JobParameters.model_validate_json(row["parameters_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"]
                else None
            ),
            stage_timings=json.loads(row["stage_timings_json"]),
            musicxml_path=row["musicxml_path"],
            midi_path=row["midi_path"],
            error_message=row["error_message"],
        )

    def create_job(self, record: JobRecord) -> JobRecord:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, original_filename, parameters_json,
                    created_at, completed_at, stage_timings_json,
                    musicxml_path, midi_path, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.status.value,
                    record.original_filename,
                    record.parameters.model_dump_json(),
                    record.created_at.isoformat(),
                    record.completed_at.isoformat() if record.completed_at else None,
                    json.dumps(record.stage_timings),
                    record.musicxml_path,
                    record.midi_path,
                    record.error_message,
                ),
            )
            conn.commit()
        return record

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        completed_at: Optional[datetime] = None,
        stage_timings: Optional[Dict[str, float]] = None,
        musicxml_path: Optional[str] = None,
        midi_path: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Optional[JobRecord]:
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not existing:
                return None

            new_status = status.value if status is not None else existing["status"]
            new_completed = (
                completed_at.isoformat()
                if completed_at is not None
                else existing["completed_at"]
            )
            new_timings = (
                json.dumps(stage_timings)
                if stage_timings is not None
                else existing["stage_timings_json"]
            )
            new_musicxml = (
                musicxml_path
                if musicxml_path is not None
                else existing["musicxml_path"]
            )
            new_midi = midi_path if midi_path is not None else existing["midi_path"]
            new_error = (
                error_message
                if error_message is not None
                else existing["error_message"]
            )

            conn.execute(
                """
                UPDATE jobs
                SET status = ?, completed_at = ?, stage_timings_json = ?,
                    musicxml_path = ?, midi_path = ?, error_message = ?
                WHERE job_id = ?
                """,
                (
                    new_status,
                    new_completed,
                    new_timings,
                    new_musicxml,
                    new_midi,
                    new_error,
                    job_id,
                ),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_record(updated) if updated else None

    def list_jobs(self, limit: int = 20, offset: int = 0) -> Tuple[List[JobRecord], int]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_record(r) for r in rows], int(total)
