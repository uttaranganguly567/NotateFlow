"""Centralized API configuration loaded from environment variables with local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set


def _parse_cors_origins(raw: str) -> List[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins if origins else ["*"]


def _parse_extensions(raw: str) -> Set[str]:
    exts = set()
    for item in raw.split(","):
        cleaned = item.strip().lower()
        if cleaned:
            exts.add(cleaned if cleaned.startswith(".") else f".{cleaned}")
    return exts


@dataclass(frozen=True)
class APISettings:
    """Application settings for the NotateFlow REST API."""

    max_upload_bytes: int = field(
        default_factory=lambda: int(
            os.environ.get("NOTATEFLOW_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024))
        )
    )
    allowed_extensions: Set[str] = field(
        default_factory=lambda: _parse_extensions(
            os.environ.get(
                "NOTATEFLOW_ALLOWED_EXTENSIONS",
                ".mp3,.wav,.flac,.m4a,.ogg,.aac,.wma,.aiff,.aif,.opus",
            )
        )
    )
    storage_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("NOTATEFLOW_STORAGE_DIR", "./api_storage")
        ).resolve()
    )
    database_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("NOTATEFLOW_DATABASE_PATH", "./api_storage/notateflow_jobs.db")
        ).resolve()
    )
    default_model_size: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_DEFAULT_MODEL", "small")
    )
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_cors_origins(
            os.environ.get("NOTATEFLOW_CORS_ORIGINS", "*")
        )
    )

    # Storage backend selection: "local" (default) or "s3"
    storage_backend: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_STORAGE_BACKEND", "local").lower()
    )
    s3_endpoint_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_S3_ENDPOINT_URL") or None
    )
    s3_bucket: Optional[str] = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_S3_BUCKET") or None
    )
    s3_region: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_S3_REGION", "auto")
    )
    s3_access_key_id: Optional[str] = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_S3_ACCESS_KEY_ID") or None
    )
    s3_secret_access_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_S3_SECRET_ACCESS_KEY") or None
    )

    # Worker backend selection: "local" (default) or "modal"
    worker_backend: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_WORKER_BACKEND", "local").lower()
    )
    modal_app_name: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_MODAL_APP_NAME", "notateflow-gpu")
    )
    modal_function_name: str = field(
        default_factory=lambda: os.environ.get("NOTATEFLOW_MODAL_FUNCTION_NAME", "transcribe_remote")
    )


def get_settings() -> APISettings:
    """Return a fresh APISettings instance."""
    return APISettings()
