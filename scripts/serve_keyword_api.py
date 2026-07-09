#!/usr/bin/env python
"""HTTP API for the Mini ASR keyword classifier."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request


# Step 1: make src/ and scripts/ importable when run from the project root.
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
)


DEFAULT_CHECKPOINT = Path("outputs/checkpoints/best_tiny_cnn.pt")


class KeywordPredictor:
    """Load the checkpoint once and predict uploaded WAV files."""

    def __init__(self, checkpoint_path: Path, top_k: int = 5) -> None:
        self.checkpoint_path = checkpoint_path
        self.top_k = top_k
        self.checkpoint = load_checkpoint(checkpoint_path)
        self.labels = list(self.checkpoint["labels"])
        self.id_to_label = normalize_id_to_label(self.checkpoint["id_to_label"])
        self.feature_parameters = dict(self.checkpoint["feature_parameters"])
        self.model = TinyCNNKeywordClassifier(num_classes=len(self.labels))
        self.model.load_state_dict(self.checkpoint["model_state_dict"])

    def predict(self, audio_path: Path) -> dict[str, object]:
        """Return a JSON-friendly prediction dictionary."""

        features = audio_to_features(audio_path, self.feature_parameters)
        predicted_label, confidence, top_predictions = predict_keyword(
            model=self.model,
            features=features,
            id_to_label=self.id_to_label,
            top_k=self.top_k,
        )
        return {
            "predicted_label": predicted_label,
            "confidence": confidence,
            "top_k": [
                {"label": label, "probability": probability}
                for label, probability in top_predictions
            ],
        }


def parse_args() -> argparse.Namespace:
    """Parse server options."""

    parser = argparse.ArgumentParser(description="Serve Mini ASR keyword predictions.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the trained TinyCNN checkpoint.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Server host.")
    parser.add_argument("--port", type=int, default=8000, help="Server port.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of labels to return.")
    return parser.parse_args()


def create_app(predictor: KeywordPredictor | None = None) -> Flask:
    """Create a Flask app.

    The predictor is injectable so tests can use a tiny fake predictor without
    loading the real neural network checkpoint.
    """

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/predict")
    def predict():
        if predictor is None:
            return jsonify({"error": "model is not loaded"}), 503

        uploaded_file = request.files.get("file")
        if uploaded_file is None:
            return jsonify({"error": "missing multipart field: file"}), 400

        filename = uploaded_file.filename or ""
        if not filename.lower().endswith(".wav"):
            return jsonify({"error": "only .wav files are supported"}), 400

        try:
            # Save the upload to a temporary WAV file because the existing
            # prediction helper works with filesystem paths.
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
                uploaded_file.save(temp_file.name)
                result = predictor.predict(Path(temp_file.name))
        except Exception as error:  # Flask should return JSON, not an HTML traceback.
            return jsonify({"error": f"prediction failed: {error}"}), 500

        return jsonify(result)

    return app


def main() -> int:
    """Start the local prediction API."""

    args = parse_args()

    try:
        predictor = KeywordPredictor(checkpoint_path=args.checkpoint, top_k=args.top_k)
    except Exception as error:
        print(f"ERROR: failed to load checkpoint: {error}", file=sys.stderr)
        return 1

    app = create_app(predictor)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Serving Mini ASR keyword API on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
