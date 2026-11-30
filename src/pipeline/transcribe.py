"""Stage 2: End-to-end multi-instrument transcription using MuScriptor.

Loads MuScriptor (TranscriptionModel.load_model), conditions on optional instrument
prompts, automatically selects CUDA/MPS or CPU acceleration, and transcribes
audio directly into a raw multi-track MIDI file.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import torch
from muscriptor import TranscriptionModel
from muscriptor.transcription_model import MT3_FULL_PLUS_GROUP_NAMES, _MODEL_SIZES

from .exceptions import (
    HuggingFaceAuthError,
    InvalidInstrumentError,
    PipelineOutOfMemoryError,
    TranscriptionError,
)

logger = logging.getLogger(__name__)

# Known valid MuScriptor instruments from MT3_FULL_PLUS vocabulary
VALID_INSTRUMENTS = set(MT3_FULL_PLUS_GROUP_NAMES.keys())


def ensure_transcribe_to_midi_method() -> None:
    """Ensure TranscriptionModel has a transcribe_to_midi helper method."""
    if not hasattr(TranscriptionModel, "transcribe_to_midi"):
        def transcribe_to_midi(
            self: TranscriptionModel,
            audio_path: Union[str, Path],
            instruments: Optional[List[str]] = None,
            output_path: Optional[Union[str, Path]] = None,
            **kwargs,
        ) -> bytes:
            midi_bytes, _ = self.transcribe_and_postprocess(
                audio=str(audio_path),
                instruments=instruments,
                **kwargs,
            )
            if output_path is not None:
                Path(output_path).write_bytes(midi_bytes)
            return midi_bytes

        TranscriptionModel.transcribe_to_midi = transcribe_to_midi


ensure_transcribe_to_midi_method()


@dataclass
class TranscriptionResult:
    """Artifact outputs from the MuScriptor transcription stage."""

    raw_midi_path: Path
    model_size: str
    device: str
    instruments_conditioned: Optional[List[str]]


def check_huggingface_auth() -> str:
    """Verify an active Hugging Face token exists for downloading gated MuScriptor weights.

    Returns:
        The active Hugging Face token string.

    Raises:
        HuggingFaceAuthError: If neither HF_TOKEN nor a logged-in token is found.
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and token.strip():
        return token.strip()

    try:
        from huggingface_hub import get_token
        stored = get_token()
        if stored and stored.strip():
            return stored.strip()
    except Exception:
        pass

    raise HuggingFaceAuthError()


def validate_instruments(instruments: Optional[List[str]]) -> Optional[List[str]]:
    """Validate user-provided instrument names against MuScriptor vocabulary.

    Args:
        instruments: List of instrument strings.

    Returns:
        Cleaned list of instrument strings or None.

    Raises:
        InvalidInstrumentError: If any instrument is not in VALID_INSTRUMENTS.
    """
    if not instruments:
        return None

    cleaned = [inst.strip().lower() for inst in instruments if inst.strip()]
    invalid = [inst for inst in cleaned if inst not in VALID_INSTRUMENTS]
    if invalid:
        raise InvalidInstrumentError(invalid=invalid, valid=VALID_INSTRUMENTS)

    return cleaned


def detect_device() -> torch.device:
    """Automatically detect available acceleration (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_muscriptor_model(
    model_size: str = "small",
    device: Optional[Union[str, torch.device]] = None,
) -> TranscriptionModel:
    """Load a MuScriptor TranscriptionModel instance.

    Args:
        model_size: 'small', 'medium', or 'large'.
        device: Device to load model onto. Defaults to auto-detection.

    Returns:
        Loaded TranscriptionModel.

    Raises:
        HuggingFaceAuthError: If HF token is missing.
        PipelineOutOfMemoryError: If VRAM or host memory is exhausted.
        TranscriptionError: For other loading errors.
    """
    model_size_lower = model_size.lower().strip()
    if model_size_lower not in _MODEL_SIZES:
        raise TranscriptionError(
            f"Invalid model size '{model_size}'. Supported sizes are: {', '.join(_MODEL_SIZES)}."
        )

    # Check Hugging Face authentication before downloading gated weights
    check_huggingface_auth()

    target_device = detect_device() if device is None else torch.device(device)
    logger.info(
        "Loading MuScriptor '%s' model on device '%s'...",
        model_size_lower,
        target_device,
    )

    try:
        model = TranscriptionModel.load_model(model_size_lower, device=target_device)
        return model
    except (torch.cuda.OutOfMemoryError, MemoryError) as oom_err:
        raise PipelineOutOfMemoryError(
            stage="muscriptor_load",
            details=f"Ran out of memory loading MuScriptor '{model_size_lower}': {oom_err}",
        ) from oom_err
    except HuggingFaceAuthError:
        raise
    except Exception as exc:
        err_msg = str(exc)
        if any(keyword in err_msg.lower() for keyword in ("gated", "401", "403", "unauthorized", "token")):
            raise HuggingFaceAuthError() from exc
        raise TranscriptionError(f"Failed to load MuScriptor model: {exc}") from exc


def transcribe_audio_to_midi(
    audio_path: Union[str, Path],
    output_dir: Union[str, Path],
    model_size: str = "small",
    instruments: Optional[List[str]] = None,
    device: Optional[Union[str, torch.device]] = None,
    model_instance: Optional[TranscriptionModel] = None,
) -> TranscriptionResult:
    """Transcribe audio to multi-track MIDI using MuScriptor.

    Args:
        audio_path: Path to normalized WAV audio file.
        output_dir: Output directory where raw_transcription.mid will be saved.
        model_size: 'small', 'medium', or 'large' (default: 'small').
        instruments: Optional list of instrument names to condition transcription.
        device: Torch device (defaults to auto-detection).
        model_instance: Pre-loaded TranscriptionModel instance (optional).

    Returns:
        TranscriptionResult containing path to saved MIDI file and metadata.

    Raises:
        FileNotFoundError: If audio file does not exist.
        InvalidInstrumentError: If instrument names are invalid.
        HuggingFaceAuthError: If authentication is missing.
        PipelineOutOfMemoryError: If VRAM or host memory is exhausted.
        TranscriptionError: For any other transcription failure.
    """
    audio_file = Path(audio_path).resolve()
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file for transcription not found: {audio_file}")

    # Validate instrument conditioning list
    valid_instruments = validate_instruments(instruments)

    # Load model if not provided
    if model_instance is None:
        model = load_muscriptor_model(model_size=model_size, device=device)
    else:
        model = model_instance

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi_path = out_dir / "raw_transcription.mid"

    logger.info(
        "Transcribing audio with MuScriptor (instruments: %s)...",
        valid_instruments if valid_instruments else "auto-detect",
    )

    try:
        # Pass instruments argument only if provided
        kwargs = {}
        if valid_instruments is not None:
            kwargs["instruments"] = valid_instruments

        midi_bytes = model.transcribe_to_midi(str(audio_file), **kwargs)
        if isinstance(midi_bytes, (bytes, bytearray)):
            raw_midi_path.write_bytes(midi_bytes)
        elif isinstance(midi_bytes, (str, Path)):
            raw_midi_path = Path(midi_bytes)

        logger.info("Raw multi-track MIDI saved to: %s", raw_midi_path)

        return TranscriptionResult(
            raw_midi_path=raw_midi_path,
            model_size=model_size,
            device=str(model.device),
            instruments_conditioned=valid_instruments,
        )

    except (torch.cuda.OutOfMemoryError, MemoryError) as oom_err:
        raise PipelineOutOfMemoryError(
            stage="muscriptor_transcribe",
            details=f"Out of memory during MuScriptor transcription: {oom_err}",
        ) from oom_err
    except Exception as exc:
        raise TranscriptionError(f"Error during audio transcription: {exc}") from exc
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
