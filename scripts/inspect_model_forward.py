#!/usr/bin/env python
"""Run one forward pass through the tiny CNN keyword classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands_dataset import SpeechCommandsDataset  # noqa: E402
from mini_asr.models.tiny_cnn import TinyCNNKeywordClassifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(
        description="Inspect one TinyCNNKeywordClassifier forward pass."
    )
    parser.add_argument("--metadata", required=True, type=Path, help="Path to metadata.csv.")
    parser.add_argument(
        "--labels",
        required=True,
        help="Comma-separated labels, for example yes,no,up,down,stop.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of examples to load for the forward pass.",
    )
    return parser.parse_args()


def parse_labels(labels_text: str) -> list[str]:
    """Turn comma-separated text into a label list."""

    labels = [label.strip() for label in labels_text.split(",") if label.strip()]
    if not labels:
        raise ValueError("--labels must contain at least one label.")
    return labels


def count_parameters(model: TinyCNNKeywordClassifier) -> int:
    """Count trainable and non-trainable model parameters."""

    return sum(parameter.numel() for parameter in model.parameters())


def main() -> int:
    """Load a batch, create the model, and run one forward pass."""

    args = parse_args()

    try:
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be a positive integer.")

        labels = parse_labels(args.labels)
        dataset = SpeechCommandsDataset(
            metadata_path=args.metadata,
            split="train",
            labels=labels,
        )
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        batch = next(iter(dataloader))

        model = TinyCNNKeywordClassifier(num_classes=len(dataset.label_to_id))
        features = batch["features"]
        logits = model(features)

    except (FileNotFoundError, IndexError, ImportError, StopIteration, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"batch features shape: {tuple(features.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"number of model parameters: {count_parameters(model)}")
    print(f"label_to_id mapping: {dataset.label_to_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
