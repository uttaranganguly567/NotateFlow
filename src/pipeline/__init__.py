"""NotateFlow: Multi-instrument audio to multi-staff MusicXML and MIDI pipeline."""

from .engrave import engrave_midi_to_score
from .exceptions import (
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
from .ingest import ingest_audio, verify_ffmpeg
from .runner import PipelineConfig, PipelineResult, run_pipeline
from .transcribe import load_muscriptor_model, transcribe_audio_to_midi

__all__ = [
    "run_pipeline",
    "PipelineConfig",
    "PipelineResult",
    "ingest_audio",
    "verify_ffmpeg",
    "load_muscriptor_model",
    "transcribe_audio_to_midi",
    "engrave_midi_to_score",
    "NotateFlowError",
    "HuggingFaceAuthError",
    "FFmpegNotFoundError",
    "CorruptedAudioError",
    "UnsupportedFormatError",
    "DurationExceededError",
    "InvalidInstrumentError",
    "PipelineOutOfMemoryError",
    "TranscriptionError",
    "EngravingError",
]
