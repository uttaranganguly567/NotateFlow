"""Centralized API configuration loaded from environment variables with local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set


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


def get_settings() -> APISettings:
    """Return a fresh APISettings instance."""
    return APISettings()
