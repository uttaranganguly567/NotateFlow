"""Background worker adapter for executing NotateFlow pipeline jobs asynchronously."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pipeline.exceptions import NotateFlowError
from pipeline.runner import PipelineConfig, PipelineResult, run_pipeline

from .job_store import JobStore
from .schemas import ArtifactType, JobParameters, JobStatus
from .storage import StorageBackend

logger = logging.getLogger("notateflow.api.worker")

PipelineRunnerFn = Callable[[PipelineConfig], PipelineResult]


def execute_transcription_job(
    job_id: str,
    input_audio_path: Path,
    parameters: JobParameters,
    job_store: JobStore,
    storage: StorageBackend,
    pipeline_runner: PipelineRunnerFn = run_pipeline,
) -> None:
    """Run the NotateFlow pipeline for a queued job and update state/artifacts.

    Designed to be dispatched via FastAPI BackgroundTasks or a cloud worker queue.
    """
    job_store.update_job(job_id, status=JobStatus.PROCESSING)
    work_dir = storage.get_work_dir(job_id)

    config = PipelineConfig(
        input_path=input_audio_path,
        output_dir=work_dir,
        model_size=parameters.model_size,
        instruments=parameters.instruments,
        bpm=parameters.bpm,
        time_signature=parameters.time_signature,
        quantize_grid=parameters.quantize_grid,
        keep_drums=parameters.keep_drums,
    )

    try:
        result = pipeline_runner(config)
        musicxml_ref = storage.save_artifact(
            job_id, ArtifactType.MUSICXML, result.musicxml_path
        )
        midi_ref = storage.save_artifact(
            job_id, ArtifactType.MIDI, result.midi_path
        )
        job_store.update_job(
            job_id,
            status=JobStatus.COMPLETED,
            completed_at=datetime.now(timezone.utc),
            stage_timings=result.stage_timings,
            musicxml_path=musicxml_ref,
            midi_path=midi_ref,
        )
        logger.info("Job %s completed successfully.", job_id)
    except NotateFlowError as nfe:
        logger.error("Job %s failed with pipeline error: %s", job_id, nfe)
        job_store.update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=datetime.now(timezone.utc),
            error_message=str(nfe),
        )
    except Exception as exc:
        logger.exception("Job %s failed with unexpected error: %s", job_id, exc)
        job_store.update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=datetime.now(timezone.utc),
            error_message=f"Unexpected internal error: {exc}",
        )
    finally:
        storage.cleanup_work_dir(job_id)
