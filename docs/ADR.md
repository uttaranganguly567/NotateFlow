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
