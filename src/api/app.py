"""FastAPI application and REST routes for NotateFlow."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Ensure src/ is on sys.path so `pipeline.*` imports resolve cleanly
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.exceptions import (
    CorruptedAudioError,
    DurationExceededError,
    EngravingError,
    FFmpegNotFoundError,
    HuggingFaceAuthError,
    InvalidInstrumentError,
    NotateFlowError,
    PipelineOutOfMemoryError,
    TranscriptionError,
    UnsupportedFormatError,
)
from pipeline.ingest import verify_ffmpeg
from pipeline.runner import run_pipeline
from pipeline.transcribe import check_huggingface_auth

from .config import APISettings, get_settings
from .job_store import JobRecord, JobStore, SQLiteJobStore
from .schemas import (
    ArtifactType,
    ErrorResponse,
    HealthResponse,
    JobDetailResponse,
    JobListResponse,
    JobParameters,
    JobStatus,
    JobSubmitResponse,
)
from .storage import LocalStorageBackend, S3StorageBackend, StorageBackend
from .worker import (
    PipelineRunnerFn,
    execute_modal_transcription_job,
    execute_transcription_job,
)


def _record_to_detail(record: JobRecord) -> JobDetailResponse:
    musicxml_url = (
        f"/api/v1/jobs/{record.job_id}/artifacts/musicxml"
        if record.status == JobStatus.COMPLETED and record.musicxml_path
        else None
    )
    midi_url = (
        f"/api/v1/jobs/{record.job_id}/artifacts/midi"
        if record.status == JobStatus.COMPLETED and record.midi_path
        else None
    )
    return JobDetailResponse(
        job_id=record.job_id,
        status=record.status,
        original_filename=record.original_filename,
        parameters=record.parameters,
        created_at=record.created_at,
        completed_at=record.completed_at,
        stage_timings=record.stage_timings,
        error_message=record.error_message,
        musicxml_url=musicxml_url,
        midi_url=midi_url,
    )


def _map_pipeline_exception(exc: NotateFlowError) -> int:
    if isinstance(
        exc,
        (
            UnsupportedFormatError,
            CorruptedAudioError,
            DurationExceededError,
            InvalidInstrumentError,
        ),
    ):
        return status.HTTP_400_BAD_REQUEST
    if isinstance(exc, HuggingFaceAuthError):
        return status.HTTP_401_UNAUTHORIZED
    if isinstance(exc, (FFmpegNotFoundError, PipelineOutOfMemoryError)):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    if isinstance(exc, (TranscriptionError, EngravingError)):
        return status.HTTP_500_INTERNAL_SERVER_ERROR
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def create_storage_backend(cfg: APISettings) -> StorageBackend:
    """Instantiate local or S3-compatible storage based on configuration."""
    if cfg.storage_backend == "s3":
        return S3StorageBackend(
            bucket_name=cfg.s3_bucket or "",
            endpoint_url=cfg.s3_endpoint_url,
            region_name=cfg.s3_region,
            aws_access_key_id=cfg.s3_access_key_id,
            aws_secret_access_key=cfg.s3_secret_access_key,
            local_cache_dir=cfg.storage_dir / "s3_cache",
        )
    return LocalStorageBackend(cfg.storage_dir)


def create_app(
    settings: Optional[APISettings] = None,
    job_store: Optional[JobStore] = None,
    storage: Optional[StorageBackend] = None,
    pipeline_runner: PipelineRunnerFn = run_pipeline,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    store = job_store or SQLiteJobStore(cfg.database_path)
    store_backend = storage or create_storage_backend(cfg)

    application = FastAPI(
        title="NotateFlow API",
        description="Asynchronous REST API for multi-instrument audio-to-MusicXML & MIDI transcription.",
        version="0.2.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(NotateFlowError)
    async def notateflow_exception_handler(
        request: Request, exc: NotateFlowError
    ) -> JSONResponse:
        http_status = _map_pipeline_exception(exc)
        payload = ErrorResponse(
            error=type(exc).__name__,
            detail=str(exc),
            stage=exc.stage,
        )
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        ffmpeg_ok = True
        try:
            verify_ffmpeg()
        except FFmpegNotFoundError:
            ffmpeg_ok = False

        hf_ok = True
        try:
            check_huggingface_auth()
        except HuggingFaceAuthError:
            hf_ok = False

        return HealthResponse(
            status="ok",
            ffmpeg_available=ffmpeg_ok,
            hf_auth_configured=hf_ok,
        )

    @application.post(
        "/api/v1/jobs",
        response_model=JobSubmitResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["Jobs"],
    )
    async def submit_job(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(..., description="Audio file (.mp3, .wav, .flac, .m4a, etc.)"),
        model_size: Optional[str] = Form(default=None),
        instruments: Optional[str] = Form(default=None),
        bpm: Optional[float] = Form(default=None),
        time_signature: str = Form(default="4/4"),
        quantize_grid: int = Form(default=16),
        keep_drums: bool = Form(default=False),
    ) -> JobSubmitResponse:
        filename = file.filename or "upload.wav"
        ext = Path(filename).suffix.lower()
        if ext not in cfg.allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported audio format '{ext}'. Allowed: {', '.join(sorted(cfg.allowed_extensions))}",
            )

        content = await file.read()
        if len(content) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty (0 bytes).",
            )
        if len(content) > cfg.max_upload_bytes:
            max_mb = cfg.max_upload_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.",
            )

        parsed_instruments = (
            [item.strip().lower() for item in instruments.split(",") if item.strip()]
            if instruments
            else None
        )
        try:
            params = JobParameters(
                model_size=model_size or cfg.default_model_size,
                instruments=parsed_instruments or None,
                bpm=bpm,
                time_signature=time_signature,
                quantize_grid=quantize_grid,
                keep_drums=keep_drums,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid job parameters: {exc}",
            ) from exc

        job_id = str(uuid.uuid4())
        saved_input = store_backend.save_upload(job_id, filename, content)

        record = JobRecord(
            job_id=job_id,
            status=JobStatus.QUEUED,
            original_filename=filename,
            parameters=params,
            created_at=datetime.now(timezone.utc),
        )
        store.create_job(record)

        if cfg.worker_backend == "modal":
            background_tasks.add_task(
                execute_modal_transcription_job,
                job_id=job_id,
                input_audio_path=saved_input,
                parameters=params,
                job_store=store,
                storage=store_backend,
                modal_app_name=cfg.modal_app_name,
                modal_function_name=cfg.modal_function_name,
            )
        else:
            background_tasks.add_task(
                execute_transcription_job,
                job_id=job_id,
                input_audio_path=saved_input,
                parameters=params,
                job_store=store,
                storage=store_backend,
                pipeline_runner=pipeline_runner,
            )

        return JobSubmitResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            status_url=f"/api/v1/jobs/{job_id}",
        )

    @application.get(
        "/api/v1/jobs/{job_id}",
        response_model=JobDetailResponse,
        tags=["Jobs"],
    )
    async def get_job_status(job_id: str) -> JobDetailResponse:
        record = store.get_job(job_id)
        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return _record_to_detail(record)

    @application.get(
        "/api/v1/jobs",
        response_model=JobListResponse,
        tags=["Jobs"],
    )
    async def list_jobs(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> JobListResponse:
        records, total = store.list_jobs(limit=limit, offset=offset)
        return JobListResponse(
            total=total,
            limit=limit,
            offset=offset,
            jobs=[_record_to_detail(r) for r in records],
        )

    @application.get(
        "/api/v1/jobs/{job_id}/artifacts/{artifact_type}",
        tags=["Artifacts"],
    )
    async def download_artifact(
        job_id: str, artifact_type: ArtifactType
    ) -> FileResponse:
        record = store.get_job(job_id)
        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        if record.status != JobStatus.COMPLETED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Job '{job_id}' is not completed (current status: {record.status.value}).",
            )

        stored_ref = (
            record.musicxml_path
            if artifact_type == ArtifactType.MUSICXML
            else record.midi_path
        )
        if not stored_ref:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artifact '{artifact_type.value}' not found for job '{job_id}'.",
            )

        artifact_path = store_backend.get_artifact_path(
            job_id, artifact_type, stored_ref
        )
        if not artifact_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artifact file missing on storage for job '{job_id}'.",
            )

        media_type = (
            "application/vnd.recordare.musicxml+xml"
            if artifact_type == ArtifactType.MUSICXML
            else "audio/midi"
        )
        stem = Path(record.original_filename).stem
        ext = ".musicxml" if artifact_type == ArtifactType.MUSICXML else ".mid"
        download_name = f"{stem}{ext}"

        return FileResponse(
            path=str(artifact_path),
            media_type=media_type,
            filename=download_name,
        )

    return application


app = create_app()
