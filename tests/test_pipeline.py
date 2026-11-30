"""Automated test suite for NotateFlow pipeline components."""

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from pipeline.engrave import (
    DEFAULT_TIME_SIG,
    MIN_NOTE_DURATION_SECONDS,
    SPLIT_PITCH_C4,
    engrave_midi_to_score,
    is_drum_instrument,
    quantize_offset_and_duration,
    strip_empty_measures,
)
from pipeline.exceptions import (
    CorruptedAudioError,
    DurationExceededError,
    FFmpegNotFoundError,
    HuggingFaceAuthError,
    InvalidInstrumentError,
    UnsupportedFormatError,
)
from pipeline.ingest import ingest_audio, verify_ffmpeg
from pipeline.transcribe import (
    check_huggingface_auth,
    detect_device,
    ensure_transcribe_to_midi_method,
    validate_instruments,
)


def create_synthetic_wav(
    file_path: Path,
    duration_sec: float = 2.5,
    sample_rate: int = 44100,
    frequencies: tuple = (220.0, 440.0),
) -> Path:
    """Generate a clean synthetic WAV file for testing."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = np.zeros_like(t)
    for freq in frequencies:
        signal += 0.25 * np.sin(2 * np.pi * freq * t)

    stereo_signal = np.stack([signal, signal], axis=-1)
    sf.write(str(file_path), stereo_signal, sample_rate, subtype="PCM_16")
    return file_path


def test_verify_ffmpeg_discovery():
    """Verify that FFmpeg is discovered on PATH."""
    ffmpeg_path = verify_ffmpeg()
    assert ffmpeg_path is not None
    assert Path(ffmpeg_path).exists() or shutil.which(ffmpeg_path) is not None


def test_ingest_valid_audio():
    """Test ingestion and normalization of a valid audio file."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        test_wav = tmp_path / "input.wav"
        create_synthetic_wav(test_wav, duration_sec=2.0)

        result = ingest_audio(test_wav, output_dir=tmp_path)
        assert result.normalized_path.exists()
        assert result.sample_rate == 44100
        assert result.channels == 2
        assert 1.9 <= result.duration_seconds <= 2.1


def test_ingest_unsupported_format():
    """Verify unsupported extensions are rejected."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        bad_file = Path(tmp_dir) / "test.xyz"
        bad_file.write_text("dummy")
        with pytest.raises(UnsupportedFormatError):
            ingest_audio(bad_file, output_dir=tmp_dir)


def test_ingest_corrupted_audio():
    """Verify corrupted / zero-byte audio files are rejected."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        bad_file = Path(tmp_dir) / "corrupted.wav"
        bad_file.write_bytes(b"NOT A REAL AUDIO FILE")
        with pytest.raises(CorruptedAudioError):
            ingest_audio(bad_file, output_dir=tmp_dir)


def test_ingest_duration_cap_exceeded():
    """Verify audio exceeding the duration cap is rejected."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_wav = Path(tmp_dir) / "long.wav"
        create_synthetic_wav(test_wav, duration_sec=4.0)
        with pytest.raises(DurationExceededError):
            ingest_audio(test_wav, output_dir=tmp_dir, max_duration_seconds=2.0)


def test_huggingface_auth_check_missing(monkeypatch):
    """Verify fail-fast error when Hugging Face credentials are absent."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    with pytest.raises(HuggingFaceAuthError) as exc_info:
        check_huggingface_auth()
    assert "Hugging Face authentication is required" in str(exc_info.value)


def test_huggingface_auth_check_present(monkeypatch):
    """Verify auth succeeds when HF_TOKEN is provided."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_valid_token_12345")
    token = check_huggingface_auth()
    assert token == "hf_test_valid_token_12345"


def test_validate_instruments():
    """Verify instrument name validation against MuScriptor vocabulary."""
    valid = validate_instruments(["violin", "acoustic_piano", "voice"])
    assert valid == ["violin", "acoustic_piano", "voice"]

    with pytest.raises(InvalidInstrumentError):
        validate_instruments(["kazoo", "bagpipe_unknown"])


def test_detect_device():
    """Verify device detection produces a valid torch device."""
    device = detect_device()
    assert device.type in {"cuda", "mps", "cpu"}


def test_quantize_offset_and_duration():
    """Verify quantization to 16th-note grid."""
    seconds_per_quarter = 0.5  # 120 BPM
    offset_ql, dur_ql = quantize_offset_and_duration(
        start_sec=0.120,
        end_sec=0.370,
        seconds_per_quarter=seconds_per_quarter,
        quantize_grid=16,
    )
    assert float(offset_ql) == 0.25
    assert float(dur_ql) == 0.5


def test_drum_stripping_and_keep_drums():
    """Verify drum track identification and stripping."""
    drum_inst = pretty_midi.Instrument(program=36, is_drum=True, name="Drums")
    piano_inst = pretty_midi.Instrument(program=0, is_drum=False, name="Acoustic Piano")

    assert is_drum_instrument(drum_inst) is True
    assert is_drum_instrument(piano_inst) is False


def test_micro_note_filter_and_clefs():
    """Verify score engraving, 60ms micro-note filtering, and clef assignment."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        norm_wav = tmp_path / "norm.wav"
        create_synthetic_wav(norm_wav, duration_sec=2.0)

        # Create multi-track MIDI
        pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)

        # 1. Bass instrument -> Bass Clef
        bass_inst = pretty_midi.Instrument(program=32, is_drum=False, name="Acoustic Bass")
        bass_inst.notes.append(pretty_midi.Note(velocity=90, pitch=40, start=0.0, end=0.5))
        # Micro-note (30 ms) -> should be stripped
        bass_inst.notes.append(pretty_midi.Note(velocity=80, pitch=42, start=0.6, end=0.630))
        pm.instruments.append(bass_inst)

        # 2. Violin instrument -> Treble Clef
        violin_inst = pretty_midi.Instrument(program=40, is_drum=False, name="Violin")
        violin_inst.notes.append(pretty_midi.Note(velocity=85, pitch=69, start=0.0, end=0.5))
        pm.instruments.append(violin_inst)

        # 3. Piano instrument -> Grand Staff split at C4 (MIDI 60)
        piano_inst = pretty_midi.Instrument(program=0, is_drum=False, name="Acoustic Piano")
        piano_inst.notes.append(pretty_midi.Note(velocity=80, pitch=48, start=0.0, end=0.5))  # LH (<60)
        piano_inst.notes.append(pretty_midi.Note(velocity=80, pitch=72, start=0.5, end=1.0))  # RH (>=60)
        pm.instruments.append(piano_inst)

        # 4. Drum track -> should be stripped when keep_drums=False
        drum_inst = pretty_midi.Instrument(program=36, is_drum=True, name="Drums")
        drum_inst.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.2))
        pm.instruments.append(drum_inst)

        raw_midi = tmp_path / "raw.mid"
        pm.write(str(raw_midi))

        # Engrave with keep_drums=False
        res = engrave_midi_to_score(
            raw_midi_path=raw_midi,
            normalized_audio_path=norm_wav,
            output_dir=tmp_path,
            base_name="trio",
            bpm_override=120.0,
            time_signature_str="4/4",
            quantize_grid=16,
            keep_drums=False,
        )

        assert res.musicxml_path.exists()
        assert res.midi_path.exists()
        assert res.musicxml_path.stat().st_size > 0
        assert res.midi_path.stat().st_size > 0
        assert any("Bass Clef" in p for p in res.parts_engraved)
        assert any("Treble Clef" in p for p in res.parts_engraved)
        assert any("Grand Staff" in p for p in res.parts_engraved)
        assert "Drums" in res.stripped_drum_parts
