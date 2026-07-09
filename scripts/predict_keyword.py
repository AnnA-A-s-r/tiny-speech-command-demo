#!/usr/bin/env python
"""Predict a keyword from one WAV file with the tiny CNN checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


# Step 1: make src/ importable when this script is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_asr.datasets.speech_commands_dataset import (  # noqa: E402
    create_mel_filterbank,
    load_waveform,
    pad_or_truncate_features,
    waveform_to_log_mel_spectrogram,
)
from mini_asr.models.tiny_cnn import TinyCNNKeywordClassifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line prediction options."""

    parser = argparse.ArgumentParser(
        description="Predict one keyword from a WAV file."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Path to a WAV file.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to best_tiny_cnn.pt.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of labels to show with probabilities.",
    )
    return parser.parse_args()


def validate_top_k(top_k: int) -> None:
    """Check that top-k is usable."""

    if top_k <= 0:
        raise ValueError("--top-k must be a positive integer.")


def load_checkpoint(checkpoint_path: Path) -> dict[str, object]:
    """Load and validate a keyword classifier checkpoint."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    required_keys = {
        "model_state_dict",
        "label_to_id",
        "id_to_label",
        "labels",
        "feature_parameters",
    }
    missing_keys = sorted(required_keys - set(checkpoint))
    if missing_keys:
        raise ValueError(f"Checkpoint is missing required keys: {missing_keys}")

    return checkpoint


def normalize_id_to_label(id_to_label: dict[object, str]) -> dict[int, str]:
    """Make sure label ids are integers after loading a checkpoint."""

    return {int(label_id): label_text for label_id, label_text in id_to_label.items()}


def audio_to_features(audio_path: Path, feature_parameters: dict[str, object]) -> torch.Tensor:
    """Load one WAV file and convert it to model-ready mel features.

    Feature extraction must match training because the model learned from those
    exact settings. Changing n_mels, hop length, or target_frames changes the
    input representation the CNN sees.
    """

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    sample_rate = int(feature_parameters["sample_rate"])
    n_mels = int(feature_parameters["n_mels"])
    n_fft = int(feature_parameters["n_fft"])
    hop_length = int(feature_parameters["hop_length"])
    target_frames = int(feature_parameters["target_frames"])

    waveform, loaded_sample_rate = load_waveform(audio_path)
    if loaded_sample_rate != sample_rate:
        raise ValueError(
            f"Expected sample_rate={sample_rate}, "
            f"but {audio_path} has sample_rate={loaded_sample_rate}."
        )

    window = torch.hann_window(n_fft)
    mel_filterbank = create_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )
    features = waveform_to_log_mel_spectrogram(
        waveform=waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        mel_filterbank=mel_filterbank,
    )
    return pad_or_truncate_features(features, target_frames)


def top_k_predictions(
    probabilities: torch.Tensor,
    id_to_label: dict[int, str],
    top_k: int,
) -> list[tuple[str, float]]:
    """Return the top-k labels and probabilities."""

    display_count = min(top_k, probabilities.numel())
    values, indices = torch.topk(probabilities, k=display_count)
    return [
        (id_to_label[int(index)], float(value))
        for value, index in zip(values, indices)
    ]


def predict_keyword(
    model: TinyCNNKeywordClassifier,
    features: torch.Tensor,
    id_to_label: dict[int, str],
    top_k: int,
) -> tuple[str, float, list[tuple[str, float]]]:
    """Run the model and convert logits to display probabilities."""

    # model.eval() switches the model to inference behavior.
    model.eval()

    # Training uses raw logits with CrossEntropyLoss because that loss handles
    # softmax internally. During inference, applying softmax is useful for
    # showing human-readable probabilities.
    with torch.no_grad():
        logits = model(features.unsqueeze(0))
        probabilities = torch.softmax(logits.squeeze(0), dim=0)

    top_predictions = top_k_predictions(probabilities, id_to_label, top_k)
    predicted_label, predicted_confidence = top_predictions[0]
    return predicted_label, predicted_confidence, top_predictions


def main() -> int:
    """Load a checkpoint, featurize one WAV file, and print a prediction."""

    args = parse_args()

    try:
        validate_top_k(args.top_k)
        checkpoint = load_checkpoint(args.checkpoint)
        labels = list(checkpoint["labels"])
        id_to_label = normalize_id_to_label(checkpoint["id_to_label"])
        feature_parameters = dict(checkpoint["feature_parameters"])

        features = audio_to_features(args.audio, feature_parameters)
        model = TinyCNNKeywordClassifier(num_classes=len(labels))
        model.load_state_dict(checkpoint["model_state_dict"])

        predicted_label, predicted_confidence, top_predictions = predict_keyword(
            model=model,
            features=features,
            id_to_label=id_to_label,
            top_k=args.top_k,
        )

        print(f"audio path: {args.audio}")
        print(f"predicted label: {predicted_label}")
        print(f"predicted confidence: {predicted_confidence:.4f}")
        print("top-k probabilities:")
        for label, probability in top_predictions:
            print(f"{label}: {probability:.4f}")

    except (FileNotFoundError, ImportError, KeyError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
