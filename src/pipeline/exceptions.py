"""Custom exceptions for the NotateFlow pipeline.

All exceptions provide explicit, human-readable error messages for fast failure
diagnosis in CLI, API, or serverless GPU environments.
"""

from __future__ import annotations

from typing import Iterable, Optional


class NotateFlowError(Exception):
    """Base exception for all NotateFlow pipeline errors."""

    def __init__(self, message: str, stage: str = "general") -> None:
        self.stage = stage
        super().__init__(f"[{stage.upper()}] {message}")


class HuggingFaceAuthError(NotateFlowError):
    """Raised when active Hugging Face authentication is missing for gated MuScriptor weights."""

    def __init__(
        self,
        message: Optional[str] = None,
    ) -> None:
        if message is None:
            message = (
                "Hugging Face authentication is required because MuScriptor model weights "
                "are gated under CC BY-NC 4.0.\n\n"
                "To resolve this issue:\n"
                "1. Accept the model license on Hugging Face:\n"
                "   https://huggingface.co/MuScriptor/muscriptor-small\n"
                "2. Provide your Hugging Face Access Token using one of the following methods:\n"
                "   • Set the HF_TOKEN environment variable:\n"
                "       PowerShell:  $env:HF_TOKEN=\"hf_your_token_here\"\n"
                "       Bash/Linux:  export HF_TOKEN=\"hf_your_token_here\"\n"
                "   • Run the Hugging Face CLI login:\n"
                "       huggingface-cli login\n"
            )
        super().__init__(message, stage="auth")


class FFmpegNotFoundError(NotateFlowError):
    """Raised when ffmpeg binary cannot be found on PATH."""

    def __init__(
        self,
        message: str = (
            "FFmpeg executable was not found on the system PATH. "
            "FFmpeg is required to decode and validate audio streams (.mp3, .wav, .flac, .m4a, etc.). "
            "Please install FFmpeg (e.g. 'winget install Gyan.FFmpeg' on Windows, "
            "'brew install ffmpeg' on macOS, or 'apt-get install ffmpeg' on Linux) "
            "and ensure it is added to your PATH environment variable."
        ),
    ) -> None:
        super().__init__(message, stage="ingest")


class CorruptedAudioError(NotateFlowError):
    """Raised when an audio file cannot be decoded or is corrupted."""

    def __init__(self, message: str) -> None:
        super().__init__(
            f"Failed to read audio file. The file may be damaged, empty, or not a valid audio container. Details: {message}",
            stage="ingest",
        )


class UnsupportedFormatError(NotateFlowError):
    """Raised when an audio file format is unsupported."""

    def __init__(self, extension: str, supported: Iterable[str]) -> None:
        super().__init__(
            f"Unsupported audio format '{extension}'. Supported formats include: {', '.join(sorted(supported))}.",
            stage="ingest",
        )


class DurationExceededError(NotateFlowError):
    """Raised when audio exceeds the maximum allowed duration cap."""

    def __init__(self, duration: float, max_duration: float = 180.0) -> None:
        super().__init__(
            f"Audio duration of {duration:.2f} seconds exceeds the 180-second maximum cap "
            f"(configured limit: {max_duration:.1f}s). Please provide an audio clip of 180s or less.",
            stage="ingest",
        )


class InvalidInstrumentError(NotateFlowError):
    """Raised when user provides instrument names unrecognized by MuScriptor."""

    def __init__(self, invalid: Iterable[str], valid: Iterable[str]) -> None:
        super().__init__(
            f"Unrecognized instrument name(s): {', '.join(sorted(invalid))}.\n"
            f"Valid MuScriptor instrument names are:\n  {', '.join(sorted(valid))}",
            stage="transcribe",
        )


class PipelineOutOfMemoryError(NotateFlowError):
    """Raised when PyTorch or MuScriptor runs out of GPU VRAM or host RAM."""

    def __init__(self, stage: str, details: str = "") -> None:
        msg = (
            f"Out of memory error during '{stage}'. "
            "The system exhausted GPU VRAM or host memory. "
            "Try processing shorter audio clips, switching to a smaller model size (e.g. --model small), "
            "or running on a GPU instance with more memory."
        )
        if details:
            msg += f" Details: {details}"
        super().__init__(msg, stage=stage)


class TranscriptionError(NotateFlowError):
    """Raised when transcription with MuScriptor fails."""

    def __init__(self, message: str) -> None:
        super().__init__(f"MuScriptor transcription failed: {message}", stage="transcribe")


class EngravingError(NotateFlowError):
    """Raised when score engraving or MusicXML/MIDI export fails."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Score engraving stage failed: {message}", stage="engrave")
