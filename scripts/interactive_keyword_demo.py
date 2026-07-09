#!/usr/bin/env python
"""Interactive terminal demo for the keyword classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.models.tiny_cnn import TinyCNNKeywordClassifier  # noqa: E402
from scripts.predict_keyword import (  # noqa: E402
    audio_to_features,
    load_checkpoint,
    normalize_id_to_label,
    predict_keyword,
    validate_top_k,
)


DEFAULT_CHECKPOINT = Path("outputs/checkpoints/best_tiny_cnn.pt")


def parse_args() -> argparse.Namespace:
    """Parse optional demo settings."""

    parser = argparse.ArgumentParser(
        description="Run an interactive Mini ASR keyword demo."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to a trained TinyCNN checkpoint.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of predicted labels to display.",
    )
    return parser.parse_args()


def infer_true_label(audio_path: Path) -> str | None:
    """Infer the Speech Commands label from a path when possible."""

    path_parts = audio_path.parts
    if "speech_commands_v0.02" not in path_parts:
        return None

    dataset_index = path_parts.index("speech_commands_v0.02")
    label_index = dataset_index + 1
    if label_index >= len(path_parts) - 1:
        return None

    return path_parts[label_index]


def validate_audio_path(audio_path: Path) -> None:
    """Check that the user entered an existing WAV file."""

    if audio_path.suffix.lower() != ".wav":
        raise ValueError(f"Expected a .wav file, got: {audio_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")


def format_result_status(predicted_label: str, true_label: str | None) -> str:
    """Return CORRECT, WRONG, or UNKNOWN depending on available true label."""

    if true_label is None:
        return "UNKNOWN"
    if predicted_label == true_label:
        return "CORRECT"
    return "WRONG"


def print_demo_header(checkpoint_path: Path) -> None:
    """Print the demo banner once."""

    print("=" * 40)
    print("Mini ASR Keyword Demo")
    print("=" * 40)
    print(f"Checkpoint: {checkpoint_path}")
    print("Type a WAV path, or q/quit to exit.")


def print_prediction_result(
    audio_path: Path,
    true_label: str | None,
    predicted_label: str,
    predicted_confidence: float,
    top_predictions: list[tuple[str, float]],
) -> None:
    """Print one prediction result in a readable terminal layout."""

    print("\n" + "=" * 40)
    print("Mini ASR Keyword Demo")
    print("=" * 40)
    print(f"Audio: {audio_path}")
    if true_label is None:
        print("True label: unknown")
    else:
        print(f"True label: {true_label}")
    print(f"Predicted: {predicted_label}")
    print(f"Confidence: {predicted_confidence:.4f}")
    print("\nTop-5 predictions:")
    for rank, (label, probability) in enumerate(top_predictions, start=1):
        print(f"{rank}. {label:<8} {probability:.4f}")
    print(f"\nResult: {format_result_status(predicted_label, true_label)}")


def load_demo_model(checkpoint: dict[str, object]) -> TinyCNNKeywordClassifier:
    """Create the TinyCNN model and load checkpoint weights."""

    labels = list(checkpoint["labels"])
    model = TinyCNNKeywordClassifier(num_classes=len(labels))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def run_one_prediction(
    audio_path: Path,
    checkpoint: dict[str, object],
    model: TinyCNNKeywordClassifier,
    top_k: int,
) -> None:
    """Validate one WAV path, run prediction, and print the result."""

    validate_audio_path(audio_path)
    id_to_label = normalize_id_to_label(checkpoint["id_to_label"])
    feature_parameters = dict(checkpoint["feature_parameters"])
    features = audio_to_features(audio_path, feature_parameters)
    predicted_label, predicted_confidence, top_predictions = predict_keyword(
        model=model,
        features=features,
        id_to_label=id_to_label,
        top_k=top_k,
    )
    print_prediction_result(
        audio_path=audio_path,
        true_label=infer_true_label(audio_path),
        predicted_label=predicted_label,
        predicted_confidence=predicted_confidence,
        top_predictions=top_predictions,
    )


def main() -> int:
    """Run the interactive prediction loop."""

    args = parse_args()

    try:
        validate_top_k(args.top_k)
        checkpoint = load_checkpoint(args.checkpoint)
        model = load_demo_model(checkpoint)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(f"ERROR: failed to load demo: {error}", file=sys.stderr)
        return 1

    print_demo_header(args.checkpoint)

    while True:
        try:
            user_input = input("\nEnter WAV path> ").strip()
        except EOFError:
            print("\nGoodbye.")
            return 0

        if user_input.lower() in {"q", "quit"}:
            print("Goodbye.")
            return 0
        if not user_input:
            continue

        try:
            run_one_prediction(
                audio_path=Path(user_input),
                checkpoint=checkpoint,
                model=model,
                top_k=args.top_k,
            )
        except (
            FileNotFoundError,
            ImportError,
            KeyError,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"ERROR: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
