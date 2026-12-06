"""Storage abstraction for uploaded audio and generated notation artifacts.

Provides a clean interface so local filesystem storage can be swapped for
cloud object storage (e.g., S3 / GCS / R2) without changing API routes.
"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from .schemas import ArtifactType


class StorageBackend(ABC):
    """Abstract interface for job-scoped audio and artifact storage."""

    @abstractmethod
    def save_upload(self, job_id: str, filename: str, content: bytes) -> Path:
        """Persist an uploaded audio file and return its local/accessible path."""

    @abstractmethod
    def get_work_dir(self, job_id: str) -> Path:
        """Return a working directory path for intermediate pipeline files."""

    @abstractmethod
    def save_artifact(self, job_id: str, artifact_type: ArtifactType, source_path: Path) -> str:
        """Store a generated MusicXML or MIDI artifact and return its storage key/path."""

    @abstractmethod
    def get_artifact_path(self, job_id: str, artifact_type: ArtifactType, stored_ref: str) -> Optional[Path]:
        """Resolve a stored artifact reference to a readable local Path."""

    @abstractmethod
    def cleanup_work_dir(self, job_id: str) -> None:
        """Remove temporary working files for a job."""


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage organized by job ID."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _job_dir(self, job_id: str) -> Path:
        job_dir = self.base_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def save_upload(self, job_id: str, filename: str, content: bytes) -> Path:
        job_dir = self._job_dir(job_id)
        safe_name = Path(filename).name
        dest = job_dir / f"input_{safe_name}"
        dest.write_bytes(content)
        return dest

    def get_work_dir(self, job_id: str) -> Path:
        work_dir = self._job_dir(job_id) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        return work_dir

    def save_artifact(self, job_id: str, artifact_type: ArtifactType, source_path: Path) -> str:
        artifacts_dir = self._job_dir(job_id) / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        dest = artifacts_dir / source_path.name
        if source_path.resolve() != dest.resolve():
            shutil.copy2(source_path, dest)
        return str(dest)

    def get_artifact_path(self, job_id: str, artifact_type: ArtifactType, stored_ref: str) -> Optional[Path]:
        path = Path(stored_ref)
        return path if path.is_file() else None

    def cleanup_work_dir(self, job_id: str) -> None:
        work_dir = self._job_dir(job_id) / "work"
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
