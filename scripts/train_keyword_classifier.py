#!/usr/bin/env python
"""Train the tiny CNN keyword classifier on Speech Commands."""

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
    """Parse command-line training options."""

    parser = argparse.ArgumentParser(
        description="Train a tiny CNN keyword classifier."
    )
    parser.add_argument("--metadata", required=True, type=Path, help="Path to metadata.csv.")
    parser.add_argument(
        "--labels",
        default="yes,no,up,down,stop",
        help="Comma-separated labels to train on.",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam optimizer learning rate.",
    )
    parser.add_argument(
        "--target-frames",
        type=int,
        default=101,
        help="Fixed number of mel spectrogram time frames.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes. Use 0 for the simplest CPU setup.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/checkpoints"),
        help="Directory where best_tiny_cnn.pt will be saved.",
    )
    return parser.parse_args()


def parse_labels(labels_text: str) -> list[str]:
    """Turn comma-separated label text into a clean list."""

    labels = []
    seen = set()
    for label in labels_text.split(","):
        label_text = label.strip()
        if label_text and label_text not in seen:
            labels.append(label_text)
            seen.add(label_text)

    if not labels:
        raise ValueError("--labels must contain at least one label.")

    return labels


def validate_positive_args(args: argparse.Namespace) -> None:
    """Check numeric CLI arguments before training starts."""

    if args.epochs <= 0:
        raise ValueError("--epochs must be a positive integer.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if args.target_frames <= 0:
        raise ValueError("--target-frames must be a positive integer.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")


def accuracy_from_logits(logits: torch.Tensor, label_ids: torch.Tensor) -> float:
    """Compute classification accuracy for one batch."""

    predictions = logits.argmax(dim=1)
    correct = (predictions == label_ids).sum().item()
    return correct / label_ids.numel()


def run_train_epoch(
    model: TinyCNNKeywordClassifier,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return average loss and accuracy."""

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in dataloader:
        features = batch["features"].to(device)
        label_ids = batch["label_id"].to(device)

        optimizer.zero_grad()
        logits = model(features)

        # CrossEntropyLoss expects raw logits, not softmax probabilities. It
        # applies the right log-softmax math internally in a numerically stable way.
        loss = loss_fn(logits, label_ids)
        loss.backward()

        # optimizer.step() updates model weights using the gradients from
        # loss.backward(). This is where learning actually changes parameters.
        optimizer.step()

        batch_size = label_ids.numel()
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == label_ids).sum().item()
        total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def run_validation_epoch(
    model: TinyCNNKeywordClassifier,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate on validation data without updating model weights."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    # Validation is separate from training so we can estimate how well the model
    # works on examples it is not learning from directly.
    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            label_ids = batch["label_id"].to(device)
            logits = model(features)
            loss = loss_fn(logits, label_ids)

            batch_size = label_ids.numel()
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == label_ids).sum().item()
            total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def build_checkpoint(
    model: TinyCNNKeywordClassifier,
    train_dataset: SpeechCommandsDataset,
    labels: list[str],
    validation_accuracy: float,
) -> dict[str, object]:
    """Build a checkpoint dictionary with model and dataset metadata."""

    return {
        "model_state_dict": model.state_dict(),
        "label_to_id": train_dataset.label_to_id,
        "id_to_label": train_dataset.id_to_label,
        "labels": labels,
        "feature_parameters": {
            "sample_rate": train_dataset.sample_rate,
            "n_mels": train_dataset.n_mels,
            "n_fft": train_dataset.n_fft,
            "hop_length": train_dataset.hop_length,
            "target_frames": train_dataset.target_frames,
        },
        "validation_accuracy": validation_accuracy,
    }


def save_checkpoint(checkpoint: dict[str, object], output_dir: Path) -> Path:
    """Save the best model checkpoint to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_tiny_cnn.pt"
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def main() -> int:
    """Train the tiny keyword classifier."""

    args = parse_args()

    try:
        validate_positive_args(args)
        labels = parse_labels(args.labels)

        train_dataset = SpeechCommandsDataset(
            metadata_path=args.metadata,
            split="train",
            labels=labels,
            target_frames=args.target_frames,
        )
        validation_dataset = SpeechCommandsDataset(
            metadata_path=args.metadata,
            split="validation",
            labels=labels,
            target_frames=args.target_frames,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        device = torch.device("cpu")
        model = TinyCNNKeywordClassifier(num_classes=len(train_dataset.label_to_id)).to(device)
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        print(f"device: {device}")
        print(f"labels: {labels}")
        print(f"label_to_id: {train_dataset.label_to_id}")
        print(f"train examples: {len(train_dataset)}")
        print(f"validation examples: {len(validation_dataset)}")

        best_validation_accuracy = -1.0
        best_checkpoint_path = args.output_dir / "best_tiny_cnn.pt"

        for epoch in range(1, args.epochs + 1):
            train_loss, train_accuracy = run_train_epoch(
                model=model,
                dataloader=train_loader,
                loss_fn=loss_fn,
                optimizer=optimizer,
                device=device,
            )
            validation_loss, validation_accuracy = run_validation_epoch(
                model=model,
                dataloader=validation_loader,
                loss_fn=loss_fn,
                device=device,
            )

            print(
                f"epoch {epoch}/{args.epochs} "
                f"train loss: {train_loss:.4f} "
                f"train accuracy: {train_accuracy:.4f} "
                f"validation loss: {validation_loss:.4f} "
                f"validation accuracy: {validation_accuracy:.4f}"
            )

            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                checkpoint = build_checkpoint(
                    model=model,
                    train_dataset=train_dataset,
                    labels=labels,
                    validation_accuracy=validation_accuracy,
                )
                # Save the best checkpoint so later experiments can start from
                # the model that worked best on validation data.
                best_checkpoint_path = save_checkpoint(checkpoint, args.output_dir)
                print(f"saved best checkpoint: {best_checkpoint_path}")

        print(f"best validation accuracy: {best_validation_accuracy:.4f}")
        print(f"best checkpoint: {best_checkpoint_path}")

    except (FileNotFoundError, ImportError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
