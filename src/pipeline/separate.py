"""Stage 2: 6-stem source separation using Demucs htdemucs_6s.

Splits normalized audio into vocals, bass, guitar, piano, other, and drums.
Explicitly drops the drums stem so unpitched percussion does not pollute sheet notation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import soundfile as sf
import torch

from .exceptions import PipelineOutOfMemoryError, SeparationError

logger = logging.getLogger(__name__)

MODEL_NAME = "htdemucs_6s"
IGNORED_STEMS = {"drums"}


@dataclass
class SeparationResult:
    """Result of the stem separation stage."""

    stems: Dict[str, Path]
    dropped_stems: list[str]


def separate_stems(
    normalized_audio_path: Union[str, Path],
    output_dir: Union[str, Path],
    device: str | None = None,
) -> SeparationResult:
    """Run htdemucs_6s source separation and save retained stems.

    Args:
        normalized_audio_path: Path to the normalized 44.1 kHz WAV file.
        output_dir: Directory where the stems subdirectory will be created.
        device: PyTorch device ('cuda', 'cpu', etc.). If None, autodetects.

    Returns:
        SeparationResult containing a map of stem name to saved audio path,
        and list of dropped unpitched stems.

    Raises:
        FileNotFoundError: If normalized audio path does not exist.
        PipelineOutOfMemoryError: If VRAM or RAM is exhausted.
        SeparationError: For any other source separation failure.
    """
    audio_path = Path(normalized_audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Normalized audio file not found: {audio_path}")

    # Determine execution device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Initializing Demucs '%s' on device '%s'...", MODEL_NAME, device)

    try:
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise SeparationError(f"Failed to import Demucs: {exc}") from exc

    try:
        model = get_model(MODEL_NAME)
        model.to(device)
        model.eval()
    except (torch.cuda.OutOfMemoryError, MemoryError) as oom_err:
        raise PipelineOutOfMemoryError(
            stage="demucs_model_load",
            details=f"Failed to load Demucs model '{MODEL_NAME}': {oom_err}",
        ) from oom_err
    except Exception as exc:
        raise SeparationError(f"Failed to load Demucs model '{MODEL_NAME}': {exc}") from exc

    # Load audio data as PyTorch tensor: shape (channels, samples)
    try:
        audio_data, sr = sf.read(str(audio_path), dtype="float32")
        # soundfile outputs (samples, channels) -> transpose to (channels, samples)
        if audio_data.ndim == 1:
            mix_tensor = torch.tensor(audio_data, dtype=torch.float32).repeat(2, 1)
        else:
            mix_tensor = torch.tensor(audio_data.T, dtype=torch.float32)

        if sr != model.samplerate:
            # Resample if model expects a different sampling rate
            import julius
            mix_tensor = julius.resample_frac(mix_tensor, sr, model.samplerate)

    except Exception as exc:
        raise SeparationError(f"Could not load normalized audio into tensor: {exc}") from exc

    # Perform separation
    stems_dir = Path(output_dir).resolve() / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    retained_stems: Dict[str, Path] = {}
    dropped_stems: list[str] = []

    try:
        logger.info("Separating stems with Demucs (batch size 1)...")
        with torch.no_grad():
            # Add batch dimension: (1, channels, samples)
            mix_batch = mix_tensor.unsqueeze(0).to(device)
            # apply_model returns (batch, num_sources, channels, samples)
            sources = apply_model(
                model,
                mix_batch,
                device=device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]  # Take first batch item -> (num_sources, channels, samples)

        # Move to CPU for writing
        sources = sources.cpu()

        for source_name, source_tensor in zip(model.sources, sources):
            if source_name in IGNORED_STEMS:
                # Explicitly drop drums / unpitched percussion stem
                dropped_stems.append(source_name)
                logger.info(
                    "Explicitly dropping unpitched stem '%s' to keep sheet notation clean.",
                    source_name,
                )
                continue

            stem_path = stems_dir / f"{source_name}.wav"
            # source_tensor is (channels, samples) -> (samples, channels) for soundfile
            stem_audio_np = source_tensor.numpy().T
            sf.write(str(stem_path), stem_audio_np, samplerate=model.samplerate, subtype="PCM_16")
            retained_stems[source_name] = stem_path
            logger.info("Saved stem '%s' -> %s", source_name, stem_path.name)

    except (torch.cuda.OutOfMemoryError, MemoryError) as oom_err:
        raise PipelineOutOfMemoryError(
            stage="demucs_separation",
            details=f"Out of memory during source separation: {oom_err}",
        ) from oom_err
    except Exception as exc:
        raise SeparationError(f"Error during audio source separation: {exc}") from exc
    finally:
        # Free CUDA cache if on GPU
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return SeparationResult(stems=retained_stems, dropped_stems=dropped_stems)
