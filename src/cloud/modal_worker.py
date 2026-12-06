"""Serverless GPU inference worker for NotateFlow on Modal.

Deploy with:
    modal deploy src/cloud/modal_worker.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "notateflow-gpu"
HF_CACHE_MOUNT = "/root/.cache/huggingface"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "muscriptor>=0.4.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "music21>=9.0.0",
        "pretty-midi>=0.2.10",
        "huggingface-hub>=0.20.0",
        "torch>=2.0.0",
    )
    .add_local_dir("src/pipeline", remote_path="/root/src/pipeline")
)

hf_cache_volume = modal.Volume.from_name("notateflow-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("notateflow-hf-secret")

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="L4",
    timeout=600,
    volumes={HF_CACHE_MOUNT: hf_cache_volume},
    secrets=[hf_secret],
)
def transcribe_remote(
    audio_bytes: bytes,
    filename: str,
    model_size: str = "large",
    instruments: Optional[List[str]] = None,
    bpm: Optional[float] = None,
    time_signature: str = "4/4",
    quantize_grid: int = 16,
    keep_drums: bool = False,
) -> Dict[str, Any]:
    """Run the decoupled NotateFlow pipeline on a serverless Modal GPU."""
    src_dir = "/root/src"
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from pipeline.runner import PipelineConfig, run_pipeline

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        safe_name = Path(filename).name
        input_path = tmp_path / safe_name
        input_path.write_bytes(audio_bytes)

        out_dir = tmp_path / "output"
        config = PipelineConfig(
            input_path=input_path,
            output_dir=out_dir,
            model_size=model_size,
            instruments=instruments,
            bpm=bpm,
            time_signature=time_signature,
            quantize_grid=quantize_grid,
            keep_drums=keep_drums,
            device="cuda",
        )
        result = run_pipeline(config)
        # Persist any newly downloaded Hugging Face weights to the volume
        hf_cache_volume.commit()

        return {
            "musicxml_bytes": result.musicxml_path.read_bytes(),
            "midi_bytes": result.midi_path.read_bytes(),
            "stage_timings": result.stage_timings,
        }
