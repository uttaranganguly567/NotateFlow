# NotateFlow

A modular Python 3.11 CLI pipeline managed with **uv** that converts multi-instrument audio files (`.mp3`, `.wav`, `.flac`, `.m4a`, etc.) into clean, multi-staff MusicXML scores (`.musicxml`) and MIDI files (`.mid`) using **MuScriptor** and **music21**.

---

## Architecture Overview

NotateFlow executes in three decoupled, high-performance stages:

```
Audio (.mp3 / .wav / .flac / .m4a)
                │
                ▼
┌───────────────────────────────┐
│ 1. Ingest (ingest.py)         │ ➔ FFmpeg verification, format integrity, 180s cap, 44.1kHz WAV normalization
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│ 2. Transcribe (transcribe.py) │ ➔ MuScriptor (TranscriptionModel) with optional instrument conditioning
└───────────────┬───────────────┘   Autodetects CUDA/MPS or CPU; exports raw multi-track MIDI
                │
                ▼
┌───────────────────────────────┐
│ 3. Engrave (engrave.py)       │ ➔ music21 multi-staff score: drum stripping, 60ms micro-note filter,
└───────────────┬───────────────┘   BPM & key estimation, grid quantization, intelligent clef assignment
                │
                ▼
Clean Multi-staff MusicXML (.musicxml) + Master MIDI (.mid)
```

### Stage Details

1. **`ingest.py`**:
   - Verifies system FFmpeg availability on PATH (with automatic resolution for Windows environments like Shotcut or WinGet).
   - Validates audio container readability across formats (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.aac`, etc.).
   - Enforces a 180-second maximum duration cap.
   - Normalizes audio to a standardized 44.1 kHz stereo 16-bit PCM WAV.

2. **`transcribe.py`**:
   - Validates Hugging Face authentication (required for gated CC BY-NC 4.0 weights).
   - Loads MuScriptor via `TranscriptionModel.load_model(model_size)`.
   - Runs `model.transcribe_to_midi(audio_path, instruments=instruments_list)` (only passing instruments if provided).
   - Automatically uses CUDA/MPS acceleration if available, otherwise falls back cleanly to CPU.
   - Validates conditioning instruments against MuScriptor's vocabulary (`MT3_FULL_PLUS_GROUP_NAMES`) and fails fast on typos.

3. **`engrave.py`**:
   - Loads the raw multi-track MIDI into a `music21.stream.Score`.
   - **Strips drum and percussion tracks** by default (unless `--keep-drums` is specified) to keep sheet notation clean.
   - **Filters out micro-notes (< 60 ms)** to eliminate AI onset artifacts and vibrato blips.
   - Estimates global BPM via Librosa (or applies manual `--bpm` override).
   - Quantizes note onsets and durations to the `--quantize` grid (default `16` = 16th-note resolution).
   - Estimates the global key signature (Krumhansl-Schmuckler) and harmonizes enharmonic spellings ($B\flat$ vs. $A\sharp$).
   - Assigns proper clefs per instrument part automatically:
     - **Bass Clef**: Bass, Cello, Contrabass, Tuba, Trombone, Bassoon.
     - **Treble Clef**: Violin, Viola, Vocals, Guitars, Flutes, Clarinet, Trumpet, Saxophones.
     - **Grand Staff (Treble + Bass split at C4)**: Piano, Keyboards, Organ, Harp.
   - Strips empty leading and trailing measures.
   - Exports clean `.musicxml` and `.mid` files to `--output-dir`.

---

## Hugging Face Authentication

MuScriptor model weights are hosted on Hugging Face under the **CC BY-NC 4.0** license.

1. **Accept License**: Visit [huggingface.co/MuScriptor/muscriptor-small](https://huggingface.co/MuScriptor/muscriptor-small) and accept the terms.
2. **Set Token**: Provide your Hugging Face Access Token:
   - **PowerShell**: `$env:HF_TOKEN = "hf_your_token_here"`
   - **Bash/Linux**: `export HF_TOKEN="hf_your_token_here"`
   - Or run `huggingface-cli login`

If authentication is missing, NotateFlow will fail fast with a human-readable setup message before attempting model downloads.

---

## CLI Usage

Run the pipeline using `uv run main.py`:

```bash
uv run main.py --input path/to/song.mp3 --output-dir ./output --model small
```

### Command-Line Arguments

| Flag | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | *Required* | Path to input audio file (`.mp3`, `.wav`, `.flac`, `.m4a`, etc.) |
| `--output-dir` | `-o` | *Required* | Directory to save `.musicxml` and `.mid` outputs |
| `--model` | `-m` | `"small"` | MuScriptor model size (`"small"`, `"medium"`, or `"large"`) |
| `--instruments` | | `None` (auto) | Optional comma-separated expected instruments (e.g. `"violin,acoustic_piano,voice"`) |
| `--bpm` | `-b` | `None` (auto) | Override auto-detected tempo (e.g. `120.0`) |
| `--time-sig` | `-t` | `"4/4"` | Time signature for the engraved score (e.g. `"4/4"`, `"3/4"`, `"6/8"`) |
| `--quantize` | `-q` | `16` | Rhythmic grid resolution (`16` = 16th notes, `8` = 8th notes) |
| `--keep-drums` | | `False` | Retain percussion/drum tracks instead of stripping them |
| `--verbose` | `-v` | `False` | Enable detailed debug logging |

### Example CLI Commands

```bash
# Auto-detect all instruments on CPU
uv run main.py --input song.wav --output-dir ./output --model small

# Condition on specific instruments
uv run main.py --input trio.m4a --output-dir ./output --instruments "violin,cello,acoustic_piano"

# Custom time signature and quantization
uv run main.py --input waltz.mp3 --output-dir ./output --time-sig 3/4 --quantize 8 --bpm 135
```

---

## FastAPI & Serverless GPU Deployment (Week 2)

NotateFlow includes a modular FastAPI REST API (`src/api/`) that wraps the transcription pipeline behind an asynchronous submit-and-poll job workflow.

### Starting the Local API Server

```bash
uv run uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

Once running, open the interactive Swagger UI documentation at:
- **Swagger UI**: `http://localhost:8000/docs`
- **Health Check**: `GET http://localhost:8000/health`

### Key API Endpoints
- `POST /api/v1/jobs`: Submit an audio file + optional parameters (`model_size`, `instruments`, `bpm`, `time_signature`, `quantize_grid`, `keep_drums`). Returns `202 Accepted` with `job_id` and `status_url`.
- `GET /api/v1/jobs/{job_id}`: Poll job status (`queued`, `processing`, `completed`, `failed`), stage timings, and artifact download URLs.
- `GET /api/v1/jobs`: List recent jobs (paginated, newest first).
- `GET /api/v1/jobs/{job_id}/artifacts/{artifact_type}`: Download `musicxml` or `midi` output.

### Deploying the Modal Serverless GPU Worker (Cloud Mode)

1. **Authenticate with Modal**:
   ```bash
   uv run modal setup
   ```
2. **Create the Hugging Face Secret in Modal**:
   ```bash
   uv run modal secret create notateflow-hf-secret HF_TOKEN=hf_your_token_here
   ```
3. **Deploy the GPU Worker**:
   ```bash
   uv run modal deploy src/cloud/modal_worker.py
   ```
4. **Toggle Between Local Mode and Cloud Mode**:
   Copy `.env.example` to `.env` and set:
   - **Local Mode (default)**: `NOTATEFLOW_WORKER_BACKEND=local`, `NOTATEFLOW_STORAGE_BACKEND=local`
   - **Cloud GPU + S3/R2 Mode**: `NOTATEFLOW_WORKER_BACKEND=modal`, `NOTATEFLOW_STORAGE_BACKEND=s3` (plus your `NOTATEFLOW_S3_*` credentials).
