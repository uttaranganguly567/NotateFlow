# Architecture Decision Record (ADR): MuScriptor + music21 Pipeline

## Status
Accepted

## Context
NotateFlow requires converting polyphonic, multi-instrument audio files (`.mp3`, `.wav`, `.flac`, `.m4a`, etc.) into clean, readable, multi-staff MusicXML scores and MIDI files. Training a custom end-to-end multi-instrument audio-to-score transformer from scratch requires massive curated paired audio-score datasets, significant GPU compute, and months of iteration.

## Decision
We selected **MuScriptor** (`muscriptor`) for end-to-end multi-instrument audio-to-MIDI transcription paired with **music21** for symbolic score engraving, metric quantization, key/clef assignment, and MusicXML/MIDI export.

### Rationale
1. **End-to-End Multi-Instrument Capability**: MuScriptor natively handles polyphonic multi-instrument audio and supports optional instrument conditioning (`MT3_FULL_PLUS` vocabulary) without requiring a separate source-separation stage.
2. **Symbolic Engraving Control**: `music21` provides mature, deterministic control over MusicXML 4.0 output, Grand Staff splitting (e.g., Piano at C4), clef assignment, key signature estimation, and enharmonic spelling.
3. **Decoupled Architecture**: Separating `ingest.py`, `transcribe.py`, and `engrave.py` from `main.py` allows the pipeline to run locally on CPU (`--model small`) and scale to serverless GPUs (Modal/RunPod with `--model large` via FastAPI) in Week 2 without refactoring.

## License & Compliance Note
- **MuScriptor Weights**: Gated on Hugging Face under **CC BY-NC 4.0** (Attribution-NonCommercial 4.0 International).
- **Usage Scope**: Intended strictly for non-commercial prototyping, research, and evaluation. Users must accept the license terms on Hugging Face and authenticate via `HF_TOKEN` or `huggingface-cli login`.

---

# ADR-002: Asynchronous Job-Polling Architecture for the REST API

## Status
Accepted

## Context
Audio transcription with MuScriptor and score engraving with `music21` takes several seconds to minutes depending on audio length and hardware (CPU vs. GPU). Holding an HTTP connection open synchronously for the entire duration risks client/proxy timeouts (e.g., 30–60s gateway limits on mobile networks, Cloudflare, or serverless platforms) and blocks server worker threads.

## Decision
We implemented an **asynchronous submit-and-poll** pattern (`POST /api/v1/jobs` returning `202 Accepted` + `GET /api/v1/jobs/{job_id}` polling + `GET /api/v1/jobs/{job_id}/artifacts/{artifact_type}` download) backed by two clean abstractions:
1. **`JobStore` (`src/api/job_store.py`)**: Abstract interface with a local `SQLiteJobStore` implementation, swappable for PostgreSQL/Redis in production.
2. **`StorageBackend` (`src/api/storage.py`)**: Abstract interface with a local `LocalStorageBackend` organized by `job_id`, swappable for S3/GCS/R2 object storage.
3. **`worker.py`**: Decoupled background execution adapter that invokes `run_pipeline` and cleans up temporary working directories.

## Consequences
- Mobile clients (e.g., React Native) and web frontends never hit HTTP request timeouts.
- Swapping local SQLite/filesystem/BackgroundTasks for Postgres/S3/Modal/RunPod in Phase 3 requires zero changes to the FastAPI routes or schemas.

---

# ADR-003: Hybrid Local-and-Serverless-GPU Adapter Pattern

## Status
Accepted

## Context
Running `muscriptor` (`large` or `medium`) in production requires an NVIDIA GPU, whereas keeping a dedicated GPU VM running 24/7 is expensive when traffic is intermittent. Meanwhile, developers need to run and test the full API locally on a laptop without cloud credentials.

## Decision
We implemented a **hybrid adapter pattern** controlled entirely by environment variables (`NOTATEFLOW_WORKER_BACKEND` and `NOTATEFLOW_STORAGE_BACKEND`):
- **Local Mode (Default)**: Uses `LocalStorageBackend`, `SQLiteJobStore`, and `execute_transcription_job` in-process.
- **Cloud Mode**: Uses `S3StorageBackend` (AWS S3 / Cloudflare R2 via Boto3) and `execute_modal_transcription_job`, which dispatches inference to a serverless Modal L4 GPU container (`src/cloud/modal_worker.py`) with a persistent `modal.Volume` caching Hugging Face weights.

## Consequences
- **Zero Idle GPU Cost**: Modal scales to zero when no transcription jobs are running.
- **Fast Local Development**: Developers iterate locally with zero cloud setup required.
- **Lean API Gateway**: The FastAPI `Dockerfile` excludes PyTorch/CUDA when acting as a gateway to Modal.
