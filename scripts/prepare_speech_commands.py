#!/usr/bin/env python
"""Prepare the Google Speech Commands dataset from the command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Step 1: make the local src/ package importable when running this script from
# the repository root before the project has been installed with pip.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands import (  # noqa: E402
    SPEECH_COMMANDS_URLS,
    prepare_speech_commands,
)


def parse_args() -> argparse.Namespace:
    """Parse beginner-friendly command-line options."""

    parser = argparse.ArgumentParser(
        description="Download and organize the Google Speech Commands dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data folder. Raw and processed folders are created inside it.",
    )
    parser.add_argument(
        "--version",
        choices=sorted(SPEECH_COMMANDS_URLS),
        default="v0.02",
        help="Speech Commands version to prepare.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use this only if the archive already exists in data/raw/.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download again even if the archive file already exists.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Extract again even if the raw dataset folder already exists.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complete dataset preparation workflow."""

    args = parse_args()

    # Step 2: hand off to the reusable dataset module.
    summary = prepare_speech_commands(
        data_dir=args.data_dir,
        version=args.version,
        skip_download=args.skip_download,
        force_download=args.force_download,
        force_extract=args.force_extract,
    )

    # Step 3: print a short summary so the user can see what was created.
    print("\nDone preparing Google Speech Commands.")
    print(f"Examples: {summary['num_examples']}")
    print(f"Labels: {summary['num_labels']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Metadata folder: {summary['processed_dir']}")


if __name__ == "__main__":
    main()
