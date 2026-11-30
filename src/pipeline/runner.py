"""Pipeline Orchestrator for NotateFlow.

Executes the three decoupled stages:
1. Ingest: Audio validation, FFmpeg check, 180s cap, 44.1kHz normalization.
2. Transcribe: MuScriptor end-to-end transcription to raw multi-track MIDI.
3. Engrave: music21 multi-staff score engraving, clefs, quantization, MusicXML & MIDI.

Measures execution time for every stage and returns a structured PipelineResult.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from .engrave import engrave_midi_to_score
from .exceptions import NotateFlowError
from .ingest import ingest_audio
from .transcribe import transcribe_audio_to_midi

logger = logging.getLogger("notateflow")


@dataclass
class PipelineConfig:
    """Configuration options for pipeline execution."""

    input_path: Union[str, Path]
    output_dir: Union[str, Path]
    model_size: str = "small"
    instruments: Optional[List[str]] = None
    bpm: Optional[float] = None
    time_signature: str = "4/4"
    quantize_grid: int = 16
    keep_drums: bool = False
    max_duration_seconds: float = 180.0
    device: Optional[str] = None


@dataclass
class PipelineResult:
    """Artifact paths, timings, and metadata from a successful pipeline run."""

    musicxml_path: Path
    midi_path: Path
    raw_midi_path: Path
    normalized_audio_path: Path
    estimated_bpm: float
    estimated_key: str
    total_measures: int
    parts_engraved: List[str]
    stripped_drum_parts: List[str]
    model_size: str
    stage_timings: Dict[str, float] = field(default_factory=dict)
    total_time_seconds: float = 0.0


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Execute the end-to-end transcription and engraving pipeline.

    Args:
        config: PipelineConfig containing input parameters and options.

    Returns:
        PipelineResult with paths to all generated score artifacts and timings.

    Raises:
        NotateFlowError: If any stage encounters an error.
    """
    total_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    input_file = Path(config.input_path).resolve()
    output_directory = Path(config.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    base_name = input_file.stem

    logger.info("=" * 60)
    logger.info("Starting NotateFlow Pipeline for: %s", input_file.name)
    logger.info("Target Output Directory:          %s", output_directory)
    logger.info("MuScriptor Model:                 %s", config.model_size)
    logger.info("Instruments Conditioning:         %s", config.instruments or "Auto-detect all")
    logger.info("Time Signature:                   %s", config.time_signature)
    logger.info("Quantize Grid:                    1/%d-notes", config.quantize_grid)
    logger.info("Keep Drums:                       %s", config.keep_drums)
    logger.info("=" * 60)

    # -------------------------------------------------------------------------
    # STAGE 1: Audio Ingestion & Normalization
    # -------------------------------------------------------------------------
    logger.info("[STAGE 1/3: INGEST] Validating audio & normalizing to 44.1 kHz WAV...")
    t0 = time.perf_counter()
    try:
        ingest_res = ingest_audio(
            input_path=input_file,
            output_dir=output_directory,
            max_duration_seconds=config.max_duration_seconds,
        )
    except Exception as exc:
        if not isinstance(exc, NotateFlowError):
            raise NotateFlowError(f"Unexpected error during ingest stage: {exc}", stage="ingest") from exc
        raise
    t_ingest = time.perf_counter() - t0
    stage_timings["ingest"] = round(t_ingest, 3)
    logger.info(
        "[STAGE 1/3 COMPLETED in %.2fs] Audio valid: %.1fs duration, 44.1 kHz.",
        t_ingest,
        ingest_res.duration_seconds,
    )

    # -------------------------------------------------------------------------
    # STAGE 2: MuScriptor Multi-Track Transcription
    # -------------------------------------------------------------------------
    logger.info("[STAGE 2/3: TRANSCRIBE] Transcribing audio with MuScriptor (%s)...", config.model_size)
    t0 = time.perf_counter()
    try:
        trans_res = transcribe_audio_to_midi(
            audio_path=ingest_res.normalized_path,
            output_dir=output_directory,
            model_size=config.model_size,
            instruments=config.instruments,
            device=config.device,
        )
    except Exception as exc:
        if not isinstance(exc, NotateFlowError):
            raise NotateFlowError(f"Unexpected error during transcription stage: {exc}", stage="transcribe") from exc
        raise
    t_transcribe = time.perf_counter() - t0
    stage_timings["transcribe"] = round(t_transcribe, 3)
    logger.info(
        "[STAGE 2/3 COMPLETED in %.2fs] Raw MIDI transcribed to: %s",
        t_transcribe,
        trans_res.raw_midi_path.name,
    )

    # -------------------------------------------------------------------------
    # STAGE 3: Multi-Staff Score Engraving (MusicXML & MIDI)
    # -------------------------------------------------------------------------
    logger.info("[STAGE 3/3: ENGRAVE] Engraving multi-staff score with music21...")
    t0 = time.perf_counter()
    try:
        engrave_res = engrave_midi_to_score(
            raw_midi_path=trans_res.raw_midi_path,
            normalized_audio_path=ingest_res.normalized_path,
            output_dir=output_directory,
            base_name=base_name,
            bpm_override=config.bpm,
            time_signature_str=config.time_signature,
            quantize_grid=config.quantize_grid,
            keep_drums=config.keep_drums,
        )
    except Exception as exc:
        if not isinstance(exc, NotateFlowError):
            raise NotateFlowError(f"Unexpected error during engraving stage: {exc}", stage="engrave") from exc
        raise
    t_engrave = time.perf_counter() - t0
    stage_timings["engrave"] = round(t_engrave, 3)
    logger.info(
        "[STAGE 3/3 COMPLETED in %.2fs] Engraved %d measures in %s (BPM: %.1f).",
        t_engrave,
        engrave_res.total_measures,
        engrave_res.estimated_key,
        engrave_res.estimated_bpm,
    )

    total_time = time.perf_counter() - total_start
    stage_timings["total"] = round(total_time, 3)

    logger.info("=" * 60)
    logger.info("NotateFlow pipeline finished successfully in %.2fs!", total_time)
    logger.info("MusicXML score: %s", engrave_res.musicxml_path)
    logger.info("Combined MIDI:  %s", engrave_res.midi_path)
    logger.info("=" * 60)

    return PipelineResult(
        musicxml_path=engrave_res.musicxml_path,
        midi_path=engrave_res.midi_path,
        raw_midi_path=trans_res.raw_midi_path,
        normalized_audio_path=ingest_res.normalized_path,
        estimated_bpm=engrave_res.estimated_bpm,
        estimated_key=engrave_res.estimated_key,
        total_measures=engrave_res.total_measures,
        parts_engraved=engrave_res.parts_engraved,
        stripped_drum_parts=engrave_res.stripped_drum_parts,
        model_size=config.model_size,
        stage_timings=stage_timings,
        total_time_seconds=round(total_time, 3),
    )
