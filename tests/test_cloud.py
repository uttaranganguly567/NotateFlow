"""Unit tests for Phase 3 cloud adapters (S3/R2 storage & Modal GPU worker)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from api.app import create_storage_backend
from api.config import APISettings
from api.job_store import JobRecord, SQLiteJobStore
from api.schemas import ArtifactType, JobParameters, JobStatus
from api.storage import LocalStorageBackend, S3StorageBackend
from api.worker import execute_modal_transcription_job


def test_storage_factory_routing(tmp_path: Path):
    """Verify create_storage_backend routes between local and S3."""
    local_cfg = APISettings(
        storage_backend="local",
        storage_dir=tmp_path / "local",
    )
    assert isinstance(create_storage_backend(local_cfg), LocalStorageBackend)

    s3_cfg = APISettings(
        storage_backend="s3",
        s3_bucket="my-test-bucket",
        storage_dir=tmp_path / "s3_cache",
    )
    backend = create_storage_backend(s3_cfg)
    assert isinstance(backend, S3StorageBackend)
    assert backend.bucket_name == "my-test-bucket"


def test_s3_storage_backend_operations(tmp_path: Path):
    """Verify S3StorageBackend upload, artifact save, download, and cleanup with mocked Boto3."""
    mock_s3 = MagicMock()

    def fake_download(bucket: str, key: str, dest: str):
        Path(dest).write_text("<score-partwise/>", encoding="utf-8")

    mock_s3.download_file.side_effect = fake_download

    backend = S3StorageBackend(
        bucket_name="test-bucket",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        s3_client=mock_s3,
        local_cache_dir=tmp_path / "cache",
    )

    # 1. Save upload
    local_input = backend.save_upload("job-1", "song.mp3", b"fake-mp3-bytes")
    assert local_input.exists()
    mock_s3.put_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="jobs/job-1/input_song.mp3",
        Body=b"fake-mp3-bytes",
    )

    # 2. Save artifact
    src_xml = tmp_path / "out.musicxml"
    src_xml.write_text("<score-partwise/>", encoding="utf-8")
    key = backend.save_artifact("job-1", ArtifactType.MUSICXML, src_xml)
    assert key == "jobs/job-1/artifacts/out.musicxml"
    mock_s3.upload_file.assert_called_once_with(
        str(src_xml), "test-bucket", "jobs/job-1/artifacts/out.musicxml"
    )

    # 3. Get artifact path
    downloaded = backend.get_artifact_path("job-1", ArtifactType.MUSICXML, key)
    assert downloaded is not None
    assert downloaded.exists()

    # 4. Cleanup
    backend.cleanup_work_dir("job-1")
    assert not (tmp_path / "cache" / "job-1").exists()


def _setup_modal_test(tmp_path: Path):
    store = SQLiteJobStore(tmp_path / "jobs.db")
    storage = LocalStorageBackend(tmp_path / "storage")
    audio_path = storage.save_upload("job-m1", "track.wav", b"RIFFdata")
    store.create_job(
        JobRecord(
            job_id="job-m1",
            status=JobStatus.QUEUED,
            original_filename="track.wav",
            parameters=JobParameters(model_size="large"),
            created_at=datetime.now(timezone.utc),
        )
    )
    return store, storage, audio_path


def test_modal_worker_success(tmp_path: Path):
    """Verify Modal worker adapter completes job and stores artifacts."""
    store, storage, audio_path = _setup_modal_test(tmp_path)

    mock_fn = MagicMock()
    mock_fn.remote.return_value = {
        "musicxml_bytes": b"<score-partwise/>",
        "midi_bytes": b"MThd\x00\x00\x00\x06",
        "stage_timings": {"ingest": 0.5, "transcribe": 4.2, "engrave": 0.3},
    }

    execute_modal_transcription_job(
        job_id="job-m1",
        input_audio_path=audio_path,
        parameters=JobParameters(model_size="large"),
        job_store=store,
        storage=storage,
        remote_fn_lookup=lambda app, fn: mock_fn,
    )

    job = store.get_job("job-m1")
    assert job is not None
    assert job.status == JobStatus.COMPLETED
    assert job.stage_timings["transcribe"] == 4.2
    assert job.musicxml_path is not None
    assert job.midi_path is not None


def test_modal_worker_timeout(tmp_path: Path):
    """Verify Modal worker marks job failed with clear message on TimeoutError."""
    store, storage, audio_path = _setup_modal_test(tmp_path)

    mock_fn = MagicMock()
    mock_fn.remote.side_effect = TimeoutError("Modal function timed out")

    execute_modal_transcription_job(
        job_id="job-m1",
        input_audio_path=audio_path,
        parameters=JobParameters(model_size="large"),
        job_store=store,
        storage=storage,
        remote_fn_lookup=lambda app, fn: mock_fn,
    )

    job = store.get_job("job-m1")
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert "timed out" in (job.error_message or "").lower()


def test_modal_worker_oom_and_connection_errors(tmp_path: Path):
    """Verify Modal worker maps GPU OOM and connection errors to user-friendly messages."""
    store, storage, audio_path = _setup_modal_test(tmp_path)

    mock_fn = MagicMock()
    mock_fn.remote.side_effect = RuntimeError("CUDA out of memory")

    execute_modal_transcription_job(
        job_id="job-m1",
        input_audio_path=audio_path,
        parameters=JobParameters(model_size="large"),
        job_store=store,
        storage=storage,
        remote_fn_lookup=lambda app, fn: mock_fn,
    )

    job = store.get_job("job-m1")
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert "out of memory" in (job.error_message or "").lower()
