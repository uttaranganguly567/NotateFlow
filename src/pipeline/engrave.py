"""Stage 3: Multi-staff score engraving with music21.

Loads the raw multi-track MIDI, strips percussion (unless --keep-drums is enabled),
filters micro-notes (<60ms), estimates global BPM and key signature, quantizes note
onsets/durations to the specified grid, assigns appropriate clefs per instrument part,
strips empty leading/trailing measures, and exports clean MusicXML and MIDI.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Tuple, Union

import librosa
import music21 as m21
import numpy as np
import pretty_midi

from .exceptions import EngravingError

logger = logging.getLogger(__name__)

SPLIT_PITCH_C4 = 60  # Middle C (C4) MIDI pitch
MIN_NOTE_DURATION_SECONDS = 0.060  # 60 ms minimum duration threshold
DEFAULT_BPM = 120.0
DEFAULT_TIME_SIG = "4/4"
DEFAULT_QUANTIZE_GRID = 16

# Instruments that use Bass Clef
BASS_CLEF_KEYWORDS = {
    "bass",
    "cello",
    "contrabass",
    "tuba",
    "trombone",
    "bassoon",
    "baritone_sax",
}

# Instruments that use a Grand Staff (Treble + Bass split at C4)
GRAND_STAFF_KEYWORDS = {
    "piano",
    "keyboard",
    "organ",
    "harp",
}

# Drum and percussion identifiers
DRUM_KEYWORDS = {
    "drum",
    "drums",
    "percussion",
    "cymbals",
    "hi-hat",
    "snare",
    "kick",
}


@dataclass
class EngraveResult:
    """Artifact outputs from the engraving stage."""

    musicxml_path: Path
    midi_path: Path
    estimated_bpm: float
    estimated_key: str
    total_measures: int
    parts_engraved: List[str]
    stripped_drum_parts: List[str]


def is_drum_instrument(instrument: pretty_midi.Instrument) -> bool:
    """Check if a PrettyMIDI instrument represents percussion/drums."""
    if instrument.is_drum:
        return True
    # Program 36 in MuScriptor / MT3 represents drums
    if instrument.program == 36:
        return True
    name_lower = (instrument.name or "").lower()
    return any(keyword in name_lower for keyword in DRUM_KEYWORDS)


def estimate_bpm_from_audio(audio_path: Union[str, Path]) -> float:
    """Estimate global BPM from the normalized audio file using librosa.

    Args:
        audio_path: Path to the normalized WAV audio file.

    Returns:
        Estimated BPM as a float.
    """
    try:
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        if 40.0 <= bpm <= 240.0:
            return round(bpm, 1)
        while bpm < 40.0 and bpm > 0.0:
            bpm *= 2.0
        while bpm > 240.0:
            bpm /= 2.0
        return round(bpm, 1) if bpm > 0.0 else DEFAULT_BPM
    except Exception as exc:
        logger.warning("Could not estimate BPM via librosa (%s), defaulting to %.1f", exc, DEFAULT_BPM)
        return DEFAULT_BPM


def quantize_offset_and_duration(
    start_sec: float,
    end_sec: float,
    seconds_per_quarter: float,
    quantize_grid: int,
) -> Tuple[Fraction, Fraction]:
    """Quantize time interval in seconds into quarter-length units on the specified grid."""
    step_num = 4
    step_den = max(1, quantize_grid)
    step_ql = Fraction(step_num, step_den)

    raw_start_ql = start_sec / seconds_per_quarter
    raw_end_ql = end_sec / seconds_per_quarter

    quantized_start_steps = round(raw_start_ql / float(step_ql))
    quantized_end_steps = round(raw_end_ql / float(step_ql))

    # Enforce minimum duration of at least 1 grid unit
    if quantized_end_steps <= quantized_start_steps:
        quantized_end_steps = quantized_start_steps + 1

    offset_ql = Fraction(quantized_start_steps * step_num, step_den)
    duration_ql = Fraction((quantized_end_steps - quantized_start_steps) * step_num, step_den)

    return offset_ql, duration_ql


def adjust_enharmonic_spelling(pitch: m21.pitch.Pitch, key_sig: m21.key.Key) -> None:
    """Harmonize pitch enharmonic spelling to match the key signature context."""
    if pitch.accidental is None:
        return

    sharps = key_sig.sharps
    acc_name = pitch.accidental.name

    if sharps < 0 and "sharp" in acc_name:
        # In flat keys, prefer flat enharmonics (e.g., A# -> Bb)
        alt = pitch.getEnharmonic()
        pitch.name = alt.name
        pitch.octave = alt.octave
    elif sharps > 0 and "flat" in acc_name:
        # In sharp keys, prefer sharp enharmonics (e.g., Bb -> A#)
        alt = pitch.getEnharmonic()
        pitch.name = alt.name
        pitch.octave = alt.octave


def convert_notes_to_part(
    notes: List[pretty_midi.Note],
    part_id: str,
    part_name: str,
    clef: m21.clef.Clef,
    time_signature_str: str,
    bpm: float,
    quantize_grid: int,
) -> m21.stream.Part:
    """Create a music21 Part from a list of notes."""
    part = m21.stream.Part(id=part_id)
    part.partName = part_name
    part.insert(0.0, clef)
    part.insert(0.0, m21.meter.TimeSignature(time_signature_str))
    part.insert(0.0, m21.tempo.MetronomeMark(number=round(bpm, 1)))

    seconds_per_quarter = 60.0 / bpm

    for note in notes:
        offset_ql, duration_ql = quantize_offset_and_duration(
            start_sec=note.start,
            end_sec=note.end,
            seconds_per_quarter=seconds_per_quarter,
            quantize_grid=quantize_grid,
        )

        m21_note = m21.note.Note()
        m21_note.pitch.midi = note.pitch
        m21_note.duration.quarterLength = float(duration_ql)
        m21_note.volume.velocity = note.velocity

        part.insert(float(offset_ql), m21_note)

    return part


def strip_empty_measures(score: m21.stream.Score) -> int:
    """Remove empty trailing (and leading) measures that contain only rests."""
    first_active_measure = None
    last_active_measure = 0

    for part in score.parts:
        for measure in part.getElementsByClass(m21.stream.Measure):
            has_notes = any(
                isinstance(el, (m21.note.Note, m21.chord.Chord))
                for el in measure
            )
            if has_notes:
                if first_active_measure is None or measure.number < first_active_measure:
                    first_active_measure = measure.number
                if measure.number > last_active_measure:
                    last_active_measure = measure.number

    if last_active_measure == 0:
        return 1

    # Remove empty trailing measures
    for part in score.parts:
        trailing = [
            m for m in part.getElementsByClass(m21.stream.Measure)
            if m.number > last_active_measure
        ]
        for m in trailing:
            part.remove(m)

    return last_active_measure


def engrave_midi_to_score(
    raw_midi_path: Union[str, Path],
    normalized_audio_path: Union[str, Path],
    output_dir: Union[str, Path],
    base_name: str = "score",
    bpm_override: Optional[float] = None,
    time_signature_str: str = DEFAULT_TIME_SIG,
    quantize_grid: int = DEFAULT_QUANTIZE_GRID,
    keep_drums: bool = False,
) -> EngraveResult:
    """Engrave raw multi-track MIDI into a clean multi-staff MusicXML score and MIDI.

    Args:
        raw_midi_path: Path to raw multi-track MIDI file from MuScriptor.
        normalized_audio_path: Path to normalized audio for BPM estimation.
        output_dir: Directory where engraved outputs (.musicxml, .mid) will be saved.
        base_name: Base filename prefix for exported files.
        bpm_override: Optional manual BPM override.
        time_signature_str: Score time signature (default "4/4").
        quantize_grid: Rhythmic quantization divisor (default 16 for 16th-notes).
        keep_drums: Whether to retain unpitched percussion tracks.

    Returns:
        EngraveResult containing paths and metadata.

    Raises:
        EngravingError: If score generation or export fails.
    """
    midi_file = Path(raw_midi_path).resolve()
    if not midi_file.exists():
        raise FileNotFoundError(f"Raw MIDI file not found: {midi_file}")

    logger.info("Loading raw multi-track MIDI from: %s", midi_file.name)
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_file))
    except Exception as exc:
        raise EngravingError(f"Failed to parse raw MIDI file: {exc}") from exc

    # 1. Determine BPM
    if bpm_override is not None and bpm_override > 0.0:
        bpm = round(float(bpm_override), 1)
        logger.info("Using user-specified BPM: %.1f", bpm)
    else:
        bpm = estimate_bpm_from_audio(normalized_audio_path)
        logger.info("Estimated global BPM via librosa: %.1f", bpm)

    score = m21.stream.Score()
    score.metadata = m21.metadata.Metadata()
    score.metadata.title = base_name.replace("_", " ").title()
    score.metadata.composer = "NotateFlow (MuScriptor + music21)"

    engraved_parts: List[str] = []
    stripped_drum_parts: List[str] = []

    # 2. Process each instrument track in the MIDI
    for idx, instrument in enumerate(pm.instruments):
        inst_name = instrument.name or f"Instrument_{idx + 1}"
        inst_lower = inst_name.lower()

        # Check for drum / percussion tracks
        if is_drum_instrument(instrument):
            if not keep_drums:
                stripped_drum_parts.append(inst_name)
                logger.info("Stripping unpitched drum track '%s' before engraving.", inst_name)
                continue
            else:
                logger.info("Retaining drum track '%s' (--keep-drums enabled).", inst_name)

        # Filter out micro-notes shorter than 60 ms
        valid_notes = [
            n for n in instrument.notes
            if (n.end - n.start) >= MIN_NOTE_DURATION_SECONDS
        ]
        valid_notes.sort(key=lambda n: n.start)

        if not valid_notes:
            logger.info("Track '%s' has 0 notes after duration filtering; skipping.", inst_name)
            continue

        # Check if this instrument should be a Grand Staff (e.g. Piano)
        is_grand_staff = any(kw in inst_lower for kw in GRAND_STAFF_KEYWORDS)
        is_bass = any(kw in inst_lower for kw in BASS_CLEF_KEYWORDS)

        if is_grand_staff:
            rh_notes = [n for n in valid_notes if n.pitch >= SPLIT_PITCH_C4]
            lh_notes = [n for n in valid_notes if n.pitch < SPLIT_PITCH_C4]

            rh_part = convert_notes_to_part(
                notes=rh_notes,
                part_id=f"{inst_name}_RH",
                part_name=f"{inst_name} (RH)",
                clef=m21.clef.TrebleClef(),
                time_signature_str=time_signature_str,
                bpm=bpm,
                quantize_grid=quantize_grid,
            )
            lh_part = convert_notes_to_part(
                notes=lh_notes,
                part_id=f"{inst_name}_LH",
                part_name=f"{inst_name} (LH)",
                clef=m21.clef.BassClef(),
                time_signature_str=time_signature_str,
                bpm=bpm,
                quantize_grid=quantize_grid,
            )

            staff_group = m21.layout.StaffGroup(
                [rh_part, lh_part],
                name=inst_name,
                abbreviation=inst_name[:4],
                symbol="brace",
            )
            score.insert(0.0, staff_group)
            score.insert(0.0, rh_part)
            score.insert(0.0, lh_part)
            engraved_parts.append(f"{inst_name} (Grand Staff: Treble & Bass)")

        elif is_bass:
            part = convert_notes_to_part(
                notes=valid_notes,
                part_id=inst_name,
                part_name=inst_name,
                clef=m21.clef.BassClef(),
                time_signature_str=time_signature_str,
                bpm=bpm,
                quantize_grid=quantize_grid,
            )
            score.insert(0.0, part)
            engraved_parts.append(f"{inst_name} (Bass Clef)")

        else:
            # Treble Clef default for violin, vocals, guitar, flutes, etc.
            part = convert_notes_to_part(
                notes=valid_notes,
                part_id=inst_name,
                part_name=inst_name,
                clef=m21.clef.TrebleClef(),
                time_signature_str=time_signature_str,
                bpm=bpm,
                quantize_grid=quantize_grid,
            )
            score.insert(0.0, part)
            engraved_parts.append(f"{inst_name} (Treble Clef)")

    if len(score.parts) == 0:
        # Fallback if all notes were filtered out: create an empty part
        fallback_part = m21.stream.Part(id="Score")
        fallback_part.insert(0.0, m21.clef.TrebleClef())
        fallback_part.insert(0.0, m21.meter.TimeSignature(time_signature_str))
        score.insert(0.0, fallback_part)

    # 3. Key analysis & enharmonic spelling
    try:
        analyzed_key = score.analyze("key")
        key_str = f"{analyzed_key.tonic.name} {analyzed_key.mode}"
        logger.info("Estimated global key signature: %s", key_str)
    except Exception as exc:
        logger.warning("Key analysis failed (%s); defaulting to C major", exc)
        analyzed_key = m21.key.Key("C")
        key_str = "C major"

    # Insert key signature and adjust enharmonic spelling across all parts
    for part in score.parts:
        part.insert(0.0, m21.key.KeySignature(analyzed_key.sharps))
        for el in part.flatten().notes:
            if isinstance(el, m21.note.Note):
                adjust_enharmonic_spelling(el.pitch, analyzed_key)
            elif isinstance(el, m21.chord.Chord):
                for p in el.pitches:
                    adjust_enharmonic_spelling(p, analyzed_key)

    # 4. Partition parts into measures
    try:
        for part in list(score.parts):
            measured_part = part.makeMeasures(inPlace=False)
            measured_part.id = part.id
            measured_part.partName = part.partName
            score.replace(part, measured_part)
    except Exception as exc:
        logger.warning("makeMeasures failed (%s); retaining unmeasured streams", exc)

    # 5. Strip empty trailing measures
    total_measures = strip_empty_measures(score)
    logger.info("Score engraved: %d measures across %d staves.", total_measures, len(score.parts))

    # 6. Export clean .musicxml and .mid
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    musicxml_path = out_dir / f"{base_name}.musicxml"
    midi_path = out_dir / f"{base_name}.mid"

    try:
        score.write("musicxml", fp=str(musicxml_path))
        logger.info("Exported clean MusicXML score: %s", musicxml_path)
        score.write("midi", fp=str(midi_path))
        logger.info("Exported clean MIDI file: %s", midi_path)
    except Exception as exc:
        raise EngravingError(f"Failed to export MusicXML or MIDI: {exc}") from exc

    return EngraveResult(
        musicxml_path=musicxml_path,
        midi_path=midi_path,
        estimated_bpm=bpm,
        estimated_key=key_str,
        total_measures=total_measures,
        parts_engraved=engraved_parts,
        stripped_drum_parts=stripped_drum_parts,
    )
