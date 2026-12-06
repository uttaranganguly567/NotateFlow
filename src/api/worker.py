"""Background worker adapter for executing NotateFlow pipeline jobs asynchronously."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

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


def execute_modal_transcription_job(
    job_id: str,
    input_audio_path: Path,
    parameters: JobParameters,
    job_store: JobStore,
    storage: StorageBackend,
    modal_app_name: str = "notateflow-gpu",
    modal_function_name: str = "transcribe_remote",
    remote_fn_lookup: Optional[Callable[[str, str], Any]] = None,
) -> None:
    """Dispatch a transcription job to the remote Modal serverless GPU worker."""
    job_store.update_job(job_id, status=JobStatus.PROCESSING)
    work_dir = storage.get_work_dir(job_id)

    try:
        audio_bytes = input_audio_path.read_bytes()
        if remote_fn_lookup is not None:
            remote_fn = remote_fn_lookup(modal_app_name, modal_function_name)
        else:
            import modal

            remote_fn = modal.Function.from_name(modal_app_name, modal_function_name)

        remote_result = remote_fn.remote(
            audio_bytes=audio_bytes,
            filename=input_audio_path.name,
            model_size=parameters.model_size,
            instruments=parameters.instruments,
            bpm=parameters.bpm,
            time_signature=parameters.time_signature,
            quantize_grid=parameters.quantize_grid,
            keep_drums=parameters.keep_drums,
        )

        stem = input_audio_path.stem
        xml_path = work_dir / f"{stem}.musicxml"
        mid_path = work_dir / f"{stem}.mid"
        xml_path.write_bytes(remote_result["musicxml_bytes"])
        mid_path.write_bytes(remote_result["midi_bytes"])

        musicxml_ref = storage.save_artifact(job_id, ArtifactType.MUSICXML, xml_path)
        midi_ref = storage.save_artifact(job_id, ArtifactType.MIDI, mid_path)

        job_store.update_job(
            job_id,
            status=JobStatus.COMPLETED,
            completed_at=datetime.now(timezone.utc),
            stage_timings=remote_result.get("stage_timings", {}),
            musicxml_path=musicxml_ref,
            midi_path=midi_ref,
        )
        logger.info("Remote Modal job %s completed successfully.", job_id)

    except TimeoutError as exc:
        logger.error("Modal job %s timed out: %s", job_id, exc)
        job_store.update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=datetime.now(timezone.utc),
            error_message="Remote GPU transcription timed out. Please try a shorter audio clip.",
        )
    except Exception as exc:
        err_str = str(exc)
        if "out of memory" in err_str.lower() or "cuda" in err_str.lower() and "memory" in err_str.lower():
            user_msg = "Remote GPU ran out of memory. Try a smaller model size or shorter audio clip."
        elif "connection" in err_str.lower() or "modal" in err_str.lower():
            user_msg = f"Failed to communicate with Modal GPU worker: {err_str}"
        else:
            user_msg = f"Remote GPU transcription failed: {err_str}"
        logger.error("Modal job %s failed: %s", job_id, err_str)
        job_store.update_job(
            job_id,
            status=JobStatus.FAILED,
            completed_at=datetime.now(timezone.utc),
            error_message=user_msg,
        )
    finally:
        storage.cleanup_work_dir(job_id)
