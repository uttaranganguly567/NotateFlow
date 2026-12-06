"""Automated test suite for the NotateFlow FastAPI REST API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from api.job_store import JobRecord, SQLiteJobStore
from api.schemas import JobParameters, JobStatus
from api.storage import LocalStorageBackend
from pipeline.exceptions import HuggingFaceAuthError
from pipeline.runner import PipelineConfig, PipelineResult


def _make_mock_runner(should_fail: bool = False):
    """Return a fast mock pipeline runner that writes dummy MusicXML and MIDI files."""

    def _runner(config: PipelineConfig) -> PipelineResult:
        if should_fail:
            raise HuggingFaceAuthError("Missing HF_TOKEN in test")

        out_dir = Path(config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        xml_path = out_dir / "score.musicxml"
        mid_path = out_dir / "score.mid"
        xml_path.write_text("<score-partwise version='4.0'/>", encoding="utf-8")
        mid_path.write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0")

        return PipelineResult(
            musicxml_path=xml_path,
            midi_path=mid_path,
            raw_midi_path=mid_path,
            normalized_audio_path=Path(config.input_path),
            estimated_bpm=120.0,
            estimated_key="C major",
            total_measures=2,
            parts_engraved=["Acoustic Piano (Grand Staff: Treble & Bass)"],
            stripped_drum_parts=[],
            model_size=config.model_size,
            stage_timings={"ingest": 0.01, "transcribe": 0.02, "engrave": 0.01, "total": 0.04},
            total_time_seconds=0.04,
        )

    return _runner


@pytest.fixture()
def api_client(tmp_path: Path):
    """Create a TestClient backed by temporary storage and SQLite DB."""
    settings = APISettings(
        max_upload_bytes=1024 * 1024,  # 1 MB for fast oversized test
        storage_dir=tmp_path / "storage",
        database_path=tmp_path / "jobs.db",
    )
    app = create_app(
        settings=settings,
        pipeline_runner=_make_mock_runner(should_fail=False),
    )
    with TestClient(app) as client:
        yield client


def test_health_check(api_client: TestClient):
    """Verify /health returns system readiness flags."""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["ffmpeg_available"], bool)
    assert isinstance(data["hf_auth_configured"], bool)


def test_submit_job_invalid_extension(api_client: TestClient):
    """Verify unsupported file extensions are rejected with 400."""
    resp = api_client.post(
        "/api/v1/jobs",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400
    assert "Unsupported audio format" in resp.json()["detail"]


def test_submit_job_empty_file(api_client: TestClient):
    """Verify 0-byte uploads are rejected with 400."""
    resp = api_client.post(
        "/api/v1/jobs",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_submit_job_oversized_file(api_client: TestClient):
    """Verify files exceeding max_upload_bytes are rejected with 413."""
    oversized = b"0" * (1024 * 1024 + 10)
    resp = api_client.post(
        "/api/v1/jobs",
        files={"file": ("huge.wav", oversized, "audio/wav")},
    )
    assert resp.status_code == 413
    assert "exceeds maximum allowed size" in resp.json()["detail"]


def test_submit_poll_list_and_download_artifacts(api_client: TestClient):
    """Verify full async job lifecycle: 202 submit -> poll -> list -> download."""
    resp = api_client.post(
        "/api/v1/jobs",
        files={"file": ("trio.wav", b"RIFFfakewavdata", "audio/wav")},
        data={
            "model_size": "small",
            "instruments": "violin,acoustic_piano",
            "time_signature": "3/4",
            "quantize_grid": "8",
            "keep_drums": "false",
        },
    )
    assert resp.status_code == 202
    submit_data = resp.json()
    job_id = submit_data["job_id"]
    assert submit_data["status"] == "queued"
    assert submit_data["status_url"] == f"/api/v1/jobs/{job_id}"

    # Poll status (TestClient runs BackgroundTasks synchronously before returning)
    status_resp = api_client.get(f"/api/v1/jobs/{job_id}")
    assert status_resp.status_code == 200
    detail = status_resp.json()
    assert detail["status"] == "completed"
    assert detail["original_filename"] == "trio.wav"
    assert detail["parameters"]["instruments"] == ["violin", "acoustic_piano"]
    assert detail["stage_timings"]["total"] == 0.04
    assert detail["musicxml_url"] == f"/api/v1/jobs/{job_id}/artifacts/musicxml"
    assert detail["midi_url"] == f"/api/v1/jobs/{job_id}/artifacts/midi"

    # List jobs
    list_resp = api_client.get("/api/v1/jobs?limit=10&offset=0")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] == 1
    assert list_data["jobs"][0]["job_id"] == job_id

    # Download MusicXML
    xml_resp = api_client.get(detail["musicxml_url"])
    assert xml_resp.status_code == 200
    assert "score-partwise" in xml_resp.text
    assert 'filename="trio.musicxml"' in xml_resp.headers.get("content-disposition", "")

    # Download MIDI
    mid_resp = api_client.get(detail["midi_url"])
    assert mid_resp.status_code == 200
    assert mid_resp.content.startswith(b"MThd")
    assert 'filename="trio.mid"' in mid_resp.headers.get("content-disposition", "")


def test_get_missing_job_returns_404(api_client: TestClient):
    """Verify 404 for unknown job IDs."""
    resp = api_client.get("/api/v1/jobs/nonexistent-id")
    assert resp.status_code == 404


def test_download_incomplete_job_returns_409(tmp_path: Path):
    """Verify 409 Conflict when downloading artifacts for a queued/processing job."""
    settings = APISettings(
        storage_dir=tmp_path / "storage",
        database_path=tmp_path / "jobs.db",
    )
    store = SQLiteJobStore(settings.database_path)
    store.create_job(
        JobRecord(
            job_id="pending-123",
            status=JobStatus.PROCESSING,
            original_filename="song.mp3",
            parameters=JobParameters(),
            created_at=datetime.now(timezone.utc),
        )
    )
    app = create_app(settings=settings, job_store=store)
    with TestClient(app) as client:
        resp = client.get("/api/v1/jobs/pending-123/artifacts/musicxml")
        assert resp.status_code == 409


def test_failed_job_records_error_message(tmp_path: Path):
    """Verify pipeline errors transition job to failed with a user-friendly message."""
    settings = APISettings(
        storage_dir=tmp_path / "storage",
        database_path=tmp_path / "jobs.db",
    )
    app = create_app(
        settings=settings,
        pipeline_runner=_make_mock_runner(should_fail=True),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            files={"file": ("song.wav", b"RIFFdata", "audio/wav")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        detail = client.get(f"/api/v1/jobs/{job_id}").json()
        assert detail["status"] == "failed"
        assert "Missing HF_TOKEN in test" in detail["error_message"]
