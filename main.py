"""CLI Entrypoint for NotateFlow.

Converts multi-instrument audio files (.mp3, .wav, .flac, .m4a, etc.) into clean,
multi-staff MusicXML scores and MIDI using MuScriptor and music21.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src to sys.path so pipeline imports resolve cleanly
SRC_DIR = Path(__file__).parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.exceptions import NotateFlowError
from pipeline.runner import PipelineConfig, run_pipeline


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure structured console logging with clear timestamps and level formatting."""
    log_level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    logger = logging.getLogger("notateflow")
    logger.setLevel(log_level)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="notateflow",
        description="Convert multi-instrument audio into clean, multi-staff MusicXML and MIDI using MuScriptor and music21.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Path to the input audio file (.mp3, .wav, .flac, .m4a, etc.).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        type=str,
        help="Directory where output files (.musicxml and .mid) will be saved.",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="small",
        choices=["small", "medium", "large"],
        help="MuScriptor model size ('small', 'medium', or 'large'). Default: small (optimized for CPU).",
    )
    parser.add_argument(
        "--instruments",
        type=str,
        default=None,
        help="Optional comma-separated list of expected instruments to condition MuScriptor (e.g. 'violin,acoustic_piano,voice'). If omitted, auto-detects all instruments.",
    )
    parser.add_argument(
        "--bpm",
        "-b",
        type=float,
        default=None,
        help="Manually override auto-detected tempo in BPM (e.g. 120.0).",
    )
    parser.add_argument(
        "--time-sig",
        "-t",
        type=str,
        default="4/4",
        help="Time signature for the engraved score (e.g. '4/4', '3/4', '6/8').",
    )
    parser.add_argument(
        "--quantize",
        "-q",
        type=int,
        default=16,
        help="Rhythmic grid resolution (e.g. 16 for 16th-note, 8 for 8th-note quantization).",
    )
    parser.add_argument(
        "--keep-drums",
        action="store_true",
        default=False,
        help="Retain unpitched drum / percussion tracks instead of stripping them.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable detailed debug logging.",
    )

    return parser


def parse_instruments(instruments_arg: str | None) -> list[str] | None:
    """Parse comma-separated instruments string into a list."""
    if not instruments_arg:
        return None
    instruments = [part.strip().lower() for part in instruments_arg.split(",") if part.strip()]
    return instruments if instruments else None


def main() -> int:
    """CLI execution entrypoint. Returns exit code (0 for success, non-zero for error)."""
    parser = build_parser()
    args = parser.parse_args()

    logger = setup_logging(verbose=args.verbose)

    instruments_list = parse_instruments(args.instruments)

    config = PipelineConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        model_size=args.model,
        instruments=instruments_list,
        bpm=args.bpm,
        time_signature=args.time_sig,
        quantize_grid=args.quantize,
        keep_drums=args.keep_drums,
    )

    try:
        result = run_pipeline(config)

        # Print final execution summary table
        print("\n" + "=" * 60)
        print("                 NOTATEFLOW RUN SUMMARY")
        print("=" * 60)
        print(f" MusicXML Score:      {result.musicxml_path}")
        print(f" Clean MIDI:          {result.midi_path}")
        print(f" Raw Multi-Track MIDI:{result.raw_midi_path}")
        print(f" MuScriptor Model:    {result.model_size}")
        print(f" Global Tempo:        {result.estimated_bpm} BPM")
        print(f" Estimated Key:       {result.estimated_key}")
        print(f" Total Measures:      {result.total_measures}")
        print(f" Engraved Parts ({len(result.parts_engraved)}):")
        for part_info in result.parts_engraved:
            print(f"   • {part_info}")
        if result.stripped_drum_parts:
            print(f" Stripped Drum Parts: {', '.join(result.stripped_drum_parts)}")
        print("-" * 60)
        print(" STAGE TIMINGS:")
        for stage, duration in result.stage_timings.items():
            if stage != "total":
                print(f"   • {stage.capitalize():<18}: {duration:>6.2f}s")
        print(f"   {'TOTAL DURATION':<20}: {result.total_time_seconds:>6.2f}s")
        print("=" * 60 + "\n")
        return 0

    except NotateFlowError as nfe:
        logger.error("\n[PIPELINE FAILURE] %s\n", nfe)
        return 1
    except Exception as exc:
        logger.exception("\n[UNEXPECTED SYSTEM ERROR] %s\n", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
