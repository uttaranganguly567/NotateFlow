"""Pydantic request and response schemas for the NotateFlow REST API."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    """Lifecycle states of an asynchronous transcription job."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ArtifactType(str, Enum):
    """Downloadable output artifact types."""

    MUSICXML = "musicxml"
    MIDI = "midi"


class JobParameters(BaseModel):
    """Validated parameters submitted with a transcription job."""

    model_size: str = Field(default="small", pattern="^(small|medium|large)$")
    instruments: Optional[List[str]] = None
    bpm: Optional[float] = Field(default=None, gt=0.0, le=400.0)
    time_signature: str = Field(default="4/4", pattern=r"^\d+/\d+$")
    quantize_grid: int = Field(default=16, ge=1, le=64)
    keep_drums: bool = False


class JobSubmitResponse(BaseModel):
    """HTTP 202 response returned immediately upon job submission."""

    job_id: str
    status: JobStatus
    status_url: str


class JobDetailResponse(BaseModel):
    """Full job status, metadata, timings, and download URLs."""

    job_id: str
    status: JobStatus
    original_filename: str
    parameters: JobParameters
    created_at: datetime
    completed_at: Optional[datetime] = None
    stage_timings: Dict[str, float] = Field(default_factory=dict)
    error_message: Optional[str] = None
    musicxml_url: Optional[str] = None
    midi_url: Optional[str] = None


class JobListResponse(BaseModel):
    """Paginated list of recent transcription jobs."""

    total: int
    limit: int
    offset: int
    jobs: List[JobDetailResponse]


class HealthResponse(BaseModel):
    """System health and dependency readiness check."""

    status: str
    ffmpeg_available: bool
    hf_auth_configured: bool


class ErrorResponse(BaseModel):
    """Structured JSON error response."""

    error: str
    detail: str
    stage: Optional[str] = None
