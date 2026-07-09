#!/usr/bin/env python
"""Explore one Google Speech Commands WAV file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.audio_exploration import (  # noqa: E402
    compute_mel_spectrogram,
    load_audio,
    load_selected_example,
    plot_mel_spectrogram,
    plot_waveform,
    summarize_audio,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line inputs."""

    parser = argparse.ArgumentParser(
        description="Inspect one WAV file from Google Speech Commands metadata."
    )
    parser.add_argument(
        "--metadata",
        required=True,
        type=Path,
        help="Path to metadata.csv.",
    )
    parser.add_argument(
        "--index",
        required=True,
        type=int,
        help="Integer row index to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where waveform.png and mel_spectrogram.png will be saved.",
    )
    return parser.parse_args()


def print_audio_summary(summary: dict[str, object]) -> None:
    """Print one audio summary in a stable, readable order."""

    print("Selected audio example")
    print(f"split: {summary['split']}")
    print(f"label: {summary['label']}")
    print(f"relative_path: {summary['relative_path']}")
    print(f"sample_rate: {summary['sample_rate']}")
    print(f"number of channels: {summary['number_of_channels']}")
    print(f"number of frames / samples: {summary['number_of_frames_samples']}")
    print(f"duration in seconds: {summary['duration_seconds']:.6f}")
    print(f"dtype: {summary['dtype']}")
    print(f"min amplitude: {summary['min_amplitude']:.6f}")
    print(f"max amplitude: {summary['max_amplitude']:.6f}")
    print(f"mean amplitude: {summary['mean_amplitude']:.6f}")
    print(f"RMS energy: {summary['rms_energy']:.6f}")


def main() -> int:
    """Load one audio file, print facts, and save two plots."""

    args = parse_args()

    try:
        # Step 2: find the selected metadata row and raw WAV path.
        row, wav_path = load_selected_example(args.metadata, args.index)

        # Step 3: load the unchanged raw WAV file with soundfile.
        audio, sample_rate = load_audio(wav_path)

        # Step 4: print basic audio facts before plotting.
        summary = summarize_audio(row, audio, sample_rate)
        print_audio_summary(summary)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        waveform_path = args.output_dir / "waveform.png"
        mel_path = args.output_dir / "mel_spectrogram.png"

        # A waveform means amplitude over time.
        plot_waveform(audio, sample_rate, waveform_path)

        # A mel spectrogram means frequency content over time on a perceptual
        # frequency scale, which is useful for speech/audio learning.
        hop_length = 160
        mel_spectrogram = compute_mel_spectrogram(
            audio,
            sample_rate=sample_rate,
            hop_length=hop_length,
        )
        plot_mel_spectrogram(
            mel_spectrogram,
            sample_rate=sample_rate,
            hop_length=hop_length,
            output_path=mel_path,
        )

        print(f"\nSaved waveform plot: {waveform_path}")
        print(f"Saved mel spectrogram plot: {mel_path}")
        return 0

    except (FileNotFoundError, IndexError, ImportError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
