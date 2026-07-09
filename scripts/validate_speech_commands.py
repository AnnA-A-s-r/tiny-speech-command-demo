#!/usr/bin/env python
"""Validate a Google Speech Commands metadata.csv file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Step 1: make src/ importable when the script is run from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands_validation import (  # noqa: E402
    get_label_counts,
    get_split_counts,
    infer_raw_dir,
    load_metadata,
    numeric_stats,
    validate_metadata,
)


def parse_args() -> argparse.Namespace:
    """Parse the metadata path from the command line."""

    parser = argparse.ArgumentParser(
        description="Validate Google Speech Commands metadata."
    )
    parser.add_argument(
        "--metadata",
        required=True,
        type=Path,
        help="Path to metadata.csv, for example data/processed/.../metadata.csv.",
    )
    return parser.parse_args()


def print_series(title: str, series) -> None:
    """Print a small pandas Series with a clear title."""

    print(f"\n{title}")
    print(series.to_string())


def print_stats(title: str, stats: dict[str, float]) -> None:
    """Print numeric statistics in the same order every time."""

    print(f"\n{title}")
    for name in ("min", "max", "mean", "p50", "p95", "p99"):
        print(f"  {name}: {stats[name]:.6g}")


def print_check(name: str, passed: bool, detail: str = "") -> None:
    """Print one validation check as OK or FAIL."""

    status = "OK" if passed else "FAIL"
    if detail:
        print(f"[{status}] {name}: {detail}")
    else:
        print(f"[{status}] {name}")


def main() -> int:
    """Run validation and return a process exit code."""

    args = parse_args()

    # Step 2: load the CSV table and infer where the raw WAV files live.
    metadata = load_metadata(args.metadata)
    raw_dir = infer_raw_dir(args.metadata)

    print(f"Metadata: {args.metadata}")
    print(f"Raw data directory: {raw_dir}")
    print(f"\nTotal examples: {len(metadata)}")

    # Step 3: print split and label summaries.
    split_counts = get_split_counts(metadata)
    label_counts = get_label_counts(metadata)

    print_series("Split counts:", split_counts)

    print(f"\nLabel count: {len(label_counts)}")
    print("Label distribution summary:")
    print(f"  min examples per label: {label_counts.min()}")
    print(f"  max examples per label: {label_counts.max()}")
    print(f"  mean examples per label: {label_counts.mean():.2f}")
    print_series("Examples per label:", label_counts)

    # Step 4: print duration and frame-count statistics.
    print_stats("duration_seconds statistics:", numeric_stats(metadata, "duration_seconds"))
    print_stats("num_frames statistics:", numeric_stats(metadata, "num_frames"))

    # Step 5: run data quality checks.
    print("\nValidation checks:")
    result = validate_metadata(metadata, raw_dir)
    missing_files = result["missing_files"]
    bad_sample_rates = result["bad_sample_rates"]
    contains_background_noise = result["contains_background_noise"]
    duplicate_paths = result["duplicate_paths"]

    print_check(
        "all relative_path files exist",
        not missing_files,
        f"{len(missing_files)} missing" if missing_files else "",
    )
    if missing_files:
        print("  First missing files:")
        for relative_path in missing_files[:10]:
            print(f"  - {relative_path}")

    print_check(
        "all sample_rate values are 16000",
        not bad_sample_rates,
        f"unexpected values: {bad_sample_rates}" if bad_sample_rates else "",
    )
    print_check(
        'no label equals "_background_noise_"',
        not contains_background_noise,
    )
    print_check(
        "no duplicate relative_path values",
        not duplicate_paths,
        f"{len(duplicate_paths)} duplicate paths" if duplicate_paths else "",
    )
    if duplicate_paths:
        print("  First duplicate paths:")
        for relative_path in duplicate_paths[:10]:
            print(f"  - {relative_path}")

    # Step 6: print one clear final answer for humans and scripts.
    if result["passed"]:
        print("\nSummary: PASS")
        return 0

    print("\nSummary: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
