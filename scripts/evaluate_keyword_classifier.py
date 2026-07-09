#!/usr/bin/env python
"""Evaluate a saved tiny CNN keyword classifier checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands_dataset import SpeechCommandsDataset  # noqa: E402
from mini_asr.models.tiny_cnn import TinyCNNKeywordClassifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line evaluation options."""

    parser = argparse.ArgumentParser(
        description="Evaluate a tiny CNN keyword classifier checkpoint."
    )
    parser.add_argument("--metadata", required=True, type=Path, help="Path to metadata.csv.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to best_tiny_cnn.pt.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes. Use 0 for the simplest CPU setup.",
    )
    return parser.parse_args()


def validate_positive_args(args: argparse.Namespace) -> None:
    """Check numeric CLI arguments before evaluation starts."""

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")


def load_checkpoint(checkpoint_path: Path) -> dict[str, object]:
    """Load a training checkpoint from disk."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    required_keys = {
        "model_state_dict",
        "label_to_id",
        "id_to_label",
        "labels",
        "feature_parameters",
        "validation_accuracy",
    }
    missing_keys = sorted(required_keys - set(checkpoint))
    if missing_keys:
        raise ValueError(f"Checkpoint is missing required keys: {missing_keys}")

    return checkpoint


def accuracy_from_counts(correct: int, total: int) -> float:
    """Compute accuracy from a correct count and total count."""

    if total == 0:
        return 0.0
    return correct / total


def update_confusion_matrix(
    confusion_matrix: torch.Tensor,
    label_ids: torch.Tensor,
    predictions: torch.Tensor,
) -> None:
    """Add one batch of true/predicted labels to the confusion matrix."""

    for true_label, predicted_label in zip(label_ids, predictions):
        confusion_matrix[int(true_label), int(predicted_label)] += 1


def compute_per_class_accuracy(confusion_matrix: torch.Tensor) -> dict[int, float]:
    """Compute accuracy for each true class from a confusion matrix."""

    per_class_accuracy = {}
    for class_id in range(confusion_matrix.shape[0]):
        class_total = int(confusion_matrix[class_id].sum().item())
        class_correct = int(confusion_matrix[class_id, class_id].item())
        per_class_accuracy[class_id] = accuracy_from_counts(class_correct, class_total)
    return per_class_accuracy


def evaluate_model(
    model: TinyCNNKeywordClassifier,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    num_classes: int,
    device: torch.device,
) -> dict[str, object]:
    """Run evaluation and return loss, accuracy, and confusion matrix."""

    # model.eval() turns off training-only behavior such as dropout and makes
    # evaluation results consistent.
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    confusion_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)

    # torch.no_grad() tells PyTorch not to store gradients. Evaluation does not
    # update weights, so this saves memory and avoids accidental backprop work.
    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            label_ids = batch["label_id"].to(device)
            logits = model(features)
            loss = loss_fn(logits, label_ids)
            predictions = logits.argmax(dim=1)

            batch_size = label_ids.numel()
            total_loss += loss.item() * batch_size
            total_correct += (predictions == label_ids).sum().item()
            total_examples += batch_size
            update_confusion_matrix(
                confusion_matrix=confusion_matrix,
                label_ids=label_ids.cpu(),
                predictions=predictions.cpu(),
            )

    return {
        "average_loss": total_loss / total_examples,
        "accuracy": accuracy_from_counts(total_correct, total_examples),
        "confusion_matrix": confusion_matrix,
        "per_class_accuracy": compute_per_class_accuracy(confusion_matrix),
    }


def print_confusion_matrix(
    confusion_matrix: torch.Tensor,
    id_to_label: dict[int, str],
) -> None:
    """Print a readable confusion matrix.

    Rows are the true labels and columns are the predicted labels. This helps us
    see which classes the model confuses with each other.
    """

    labels = [id_to_label[index] for index in range(len(id_to_label))]
    column_width = max(10, max(len(label) for label in labels) + 2)
    header = "true \\ pred".ljust(column_width)
    header += "".join(label.rjust(column_width) for label in labels)
    print(header)

    for row_index, label in enumerate(labels):
        row = label.ljust(column_width)
        row += "".join(
            str(int(value)).rjust(column_width)
            for value in confusion_matrix[row_index].tolist()
        )
        print(row)


def print_per_class_accuracy(
    per_class_accuracy: dict[int, float],
    id_to_label: dict[int, str],
) -> None:
    """Print one accuracy value per class.

    Per-class accuracy is useful because overall accuracy can hide a model that
    does well on common classes but poorly on one specific keyword.
    """

    for class_id in range(len(id_to_label)):
        label = id_to_label[class_id]
        accuracy = per_class_accuracy[class_id]
        print(f"{label}: {accuracy:.4f}")


def main() -> int:
    """Load a checkpoint and evaluate it on the requested split."""

    args = parse_args()

    try:
        validate_positive_args(args)
        checkpoint = load_checkpoint(args.checkpoint)
        labels = list(checkpoint["labels"])
        feature_parameters = dict(checkpoint["feature_parameters"])

        dataset = SpeechCommandsDataset(
            metadata_path=args.metadata,
            split=args.split,
            labels=labels,
            sample_rate=int(feature_parameters["sample_rate"]),
            n_mels=int(feature_parameters["n_mels"]),
            n_fft=int(feature_parameters["n_fft"]),
            hop_length=int(feature_parameters["hop_length"]),
            target_frames=int(feature_parameters["target_frames"]),
        )
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        device = torch.device("cpu")
        model = TinyCNNKeywordClassifier(num_classes=len(labels)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        loss_fn = torch.nn.CrossEntropyLoss()

        metrics = evaluate_model(
            model=model,
            dataloader=dataloader,
            loss_fn=loss_fn,
            num_classes=len(labels),
            device=device,
        )

        id_to_label = {
            int(label_id): label_text
            for label_id, label_text in checkpoint["id_to_label"].items()
        }

        print(f"checkpoint path: {args.checkpoint}")
        print(f"split: {args.split}")
        print(f"number of examples: {len(dataset)}")
        print(f"label_to_id mapping: {checkpoint['label_to_id']}")
        print(f"average loss: {metrics['average_loss']:.4f}")
        print(f"overall accuracy: {metrics['accuracy']:.4f}")
        print("\nconfusion matrix:")
        print_confusion_matrix(metrics["confusion_matrix"], id_to_label)
        print("\nper-class accuracy:")
        print_per_class_accuracy(metrics["per_class_accuracy"], id_to_label)

    except (FileNotFoundError, ImportError, KeyError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
