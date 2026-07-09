#!/usr/bin/env python
"""Inspect one item from SpeechCommandsDataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands_dataset import SpeechCommandsDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Inspect one SpeechCommandsDataset item."
    )
    parser.add_argument("--metadata", required=True, type=Path, help="Path to metadata.csv.")
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "validation", "test"],
        help="Dataset split to load.",
    )
    parser.add_argument("--index", required=True, type=int, help="Item index to inspect.")
    parser.add_argument(
        "--labels",
        default=None,
        help="Optional comma-separated labels, for example yes,no,up,down,stop.",
    )
    return parser.parse_args()


def parse_labels(labels_text: str | None) -> list[str] | None:
    """Turn comma-separated text into a label list."""

    if labels_text is None:
        return None

    labels = [label.strip() for label in labels_text.split(",") if label.strip()]
    return labels or None


def main() -> int:
    """Load the dataset, select one item, and print its key fields."""

    args = parse_args()

    try:
        dataset = SpeechCommandsDataset(
            metadata_path=args.metadata,
            split=args.split,
            labels=parse_labels(args.labels),
        )
        item = dataset[args.index]

    except (FileNotFoundError, IndexError, ImportError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"dataset length: {len(dataset)}")
    print(f"target_frames: {dataset.target_frames}")
    print(f"label_to_id: {dataset.label_to_id}")
    print(f"selected label_text: {item['label_text']}")
    print(f"selected label_id: {item['label_id']}")
    print(f"selected relative_path: {item['relative_path']}")
    print(f"selected features shape: {tuple(item['features'].shape)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
