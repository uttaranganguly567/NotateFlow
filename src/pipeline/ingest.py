"""Stage 1: Audio ingestion, validation, and normalization.

Verifies system dependencies (FFmpeg), validates input audio format and integrity
across formats (.mp3, .wav, .flac, .m4a, .ogg, .aac, etc.), enforces the 180-second
duration cap, and converts audio to a standardized 44.1 kHz WAV file.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import librosa
import numpy as np
import soundfile as sf

from .exceptions import (
    CorruptedAudioError,
    DurationExceededError,
    FFmpegNotFoundError,
    UnsupportedFormatError,
)

# Broad support for multi-instrument audio formats
SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".opus",
}
DEFAULT_MAX_DURATION_SECONDS = 180.0
TARGET_SAMPLE_RATE = 44100


@dataclass
class IngestResult:
    """Metadata result from the ingestion stage."""

    original_path: Path
    normalized_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int


def verify_ffmpeg() -> str:
    """Verify that FFmpeg is available on the system PATH.

    Also checks standard Windows installation directories and dynamically
    adds them to PATH if found.

    Returns:
        The path to the discovered ffmpeg executable.

    Raises:
        FFmpegNotFoundError: If FFmpeg cannot be located on the system.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    # Check common fallback locations on Windows
    fallback_dirs = [
        Path(r"C:\Program Files\Shotcut"),
        Path(r"C:\Program Files (x86)\iTubeGo"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links",
        Path(r"C:\ffmpeg\bin"),
        Path(r"C:\ProgramData\chocolatey\bin"),
    ]
    for directory in fallback_dirs:
        potential_exe = directory / "ffmpeg.exe"
        if potential_exe.is_file():
            os.environ["PATH"] = f"{directory};{os.environ.get('PATH', '')}"
            found = shutil.which("ffmpeg")
            if found:
                return found

    raise FFmpegNotFoundError()


def ingest_audio(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> IngestResult:
    """Validate, inspect, and normalize input audio to a clean 44.1 kHz WAV.

    Args:
        input_path: Path to the input audio file (.mp3, .wav, .flac, .m4a, etc.).
        output_dir: Directory where the normalized WAV file will be saved.
        max_duration_seconds: Maximum allowed audio duration (default 180s).
        target_sample_rate: Standardized sampling rate (default 44100 Hz).

    Returns:
        IngestResult containing normalized path and audio metadata.

    Raises:
        FFmpegNotFoundError: If FFmpeg is missing from PATH.
        FileNotFoundError: If the input file does not exist.
        UnsupportedFormatError: If the file extension is not supported.
        CorruptedAudioError: If the file is unreadable, empty, or damaged.
        DurationExceededError: If the duration exceeds max_duration_seconds.
    """
    # 1. Verify FFmpeg availability
    verify_ffmpeg()

    # 2. Validate input file existence
    input_file = Path(input_path).resolve()
    if not input_file.exists():
        raise FileNotFoundError(f"Audio file not found: {input_file}")

    if not input_file.is_file():
        raise CorruptedAudioError(f"Provided path is not a file: {input_file}")

    # 3. Validate format extension
    ext = input_file.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(ext, supported=SUPPORTED_EXTENSIONS)

    if input_file.stat().st_size == 0:
        raise CorruptedAudioError(f"Audio file is empty (0 bytes): {input_file}")

    # 4. Probe duration and validate integrity
    try:
        duration = float(librosa.get_duration(path=str(input_file)))
    except Exception as exc:
        raise CorruptedAudioError(f"Could not probe audio stream or format headers: {exc}") from exc

    if duration <= 0.0:
        raise CorruptedAudioError("Audio file reported a duration of 0.0 seconds or empty stream.")

    # 5. Enforce 180-second duration cap
    if duration > max_duration_seconds:
        raise DurationExceededError(duration=duration, max_duration=max_duration_seconds)

    # 6. Load and convert audio to clean 44.1 kHz
    try:
        y, sr = librosa.load(str(input_file), sr=target_sample_rate, mono=False)
    except Exception as exc:
        raise CorruptedAudioError(f"Failed to decode audio stream into samples: {exc}") from exc

    # Ensure 2 channels (stereo) for consistent downstream processing
    if y.ndim == 1:
        stereo_data = np.stack([y, y], axis=0)
    elif y.ndim == 2:
        if y.shape[0] == 1:
            stereo_data = np.repeat(y, 2, axis=0)
        elif y.shape[0] == 2:
            stereo_data = y
        else:
            stereo_data = y[:2, :]
    else:
        raise CorruptedAudioError(f"Unexpected audio array dimensions: {y.ndim}D")

    if not np.isfinite(stereo_data).all():
        raise CorruptedAudioError("Audio contains invalid NaN or Infinite amplitude values.")

    # Prevent digital clipping: peak-normalize if max amplitude exceeds 1.0
    peak = float(np.max(np.abs(stereo_data)))
    if peak > 1.0:
        stereo_data = stereo_data / (peak + 1e-6)

    # 7. Write clean normalized WAV file
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized_path = out_dir / "normalized.wav"

    try:
        sf.write(
            str(normalized_path),
            stereo_data.T,
            samplerate=target_sample_rate,
            subtype="PCM_16",
        )
    except Exception as exc:
        raise CorruptedAudioError(f"Failed to write normalized WAV file: {exc}") from exc

    return IngestResult(
        original_path=input_file,
        normalized_path=normalized_path,
        duration_seconds=duration,
        sample_rate=target_sample_rate,
        channels=2,
    )
