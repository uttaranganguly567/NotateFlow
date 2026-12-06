"""Storage abstraction for uploaded audio and generated notation artifacts.

Provides a clean interface so local filesystem storage can be swapped for
cloud object storage (e.g., S3 / GCS / R2) without changing API routes.
"""

from __future__ import annotations

import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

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


class S3StorageBackend(StorageBackend):
    """S3-compatible object storage adapter (AWS S3 & Cloudflare R2) using Boto3."""

    def __init__(
        self,
        bucket_name: str,
        endpoint_url: Optional[str] = None,
        region_name: str = "auto",
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        s3_client: Optional[Any] = None,
        local_cache_dir: Optional[Path] = None,
    ) -> None:
        if not bucket_name:
            raise ValueError("S3 bucket_name must be provided for S3StorageBackend.")
        self.bucket_name = bucket_name
        self.local_cache_dir = (
            Path(local_cache_dir).resolve()
            if local_cache_dir
            else Path(tempfile.gettempdir()) / "notateflow_s3_cache"
        )
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)

        if s3_client is not None:
            self.client = s3_client
        else:
            import boto3

            self.client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=region_name,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
            )

    def _job_cache_dir(self, job_id: str) -> Path:
        d = self.local_cache_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_upload(self, job_id: str, filename: str, content: bytes) -> Path:
        safe_name = Path(filename).name
        key = f"jobs/{job_id}/input_{safe_name}"
        self.client.put_object(Bucket=self.bucket_name, Key=key, Body=content)
        local_copy = self._job_cache_dir(job_id) / f"input_{safe_name}"
        local_copy.write_bytes(content)
        return local_copy

    def get_work_dir(self, job_id: str) -> Path:
        work_dir = self._job_cache_dir(job_id) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        return work_dir

    def save_artifact(self, job_id: str, artifact_type: ArtifactType, source_path: Path) -> str:
        key = f"jobs/{job_id}/artifacts/{source_path.name}"
        self.client.upload_file(str(source_path), self.bucket_name, key)
        return key

    def get_artifact_path(self, job_id: str, artifact_type: ArtifactType, stored_ref: str) -> Optional[Path]:
        dest = self._job_cache_dir(job_id) / "downloads" / Path(stored_ref).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client.download_file(self.bucket_name, stored_ref, str(dest))
        except Exception:
            return None
        return dest if dest.is_file() else None

    def cleanup_work_dir(self, job_id: str) -> None:
        job_cache = self._job_cache_dir(job_id)
        if job_cache.exists():
            shutil.rmtree(job_cache, ignore_errors=True)
