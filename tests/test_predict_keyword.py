import wave

import pytest
import torch

from scripts.predict_keyword import (
    audio_to_features,
    normalize_id_to_label,
    top_k_predictions,
    validate_top_k,
)


def _write_silent_wav(path, sample_rate=16000, frames=1600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)


def test_normalize_id_to_label_converts_keys_to_ints():
    id_to_label = normalize_id_to_label({"0": "yes", "1": "no"})

    assert id_to_label == {0: "yes", 1: "no"}


def test_top_k_predictions_returns_labels_and_probabilities():
    probabilities = torch.tensor([0.10, 0.70, 0.20])
    id_to_label = {0: "yes", 1: "no", 2: "up"}

    predictions = top_k_predictions(probabilities, id_to_label, top_k=2)

    assert predictions == [("no", 0.699999988079071), ("up", 0.20000000298023224)]


def test_validate_top_k_accepts_positive_values():
    validate_top_k(1)


def test_validate_top_k_rejects_non_positive_values():
    with pytest.raises(ValueError, match="--top-k must be a positive integer"):
        validate_top_k(0)


def test_audio_to_features_uses_checkpoint_feature_parameters(tmp_path):
    wav_path = tmp_path / "yes.wav"
    _write_silent_wav(wav_path, sample_rate=16000, frames=1600)
    feature_parameters = {
        "sample_rate": 16000,
        "n_mels": 32,
        "n_fft": 400,
        "hop_length": 160,
        "target_frames": 80,
    }

    features = audio_to_features(wav_path, feature_parameters)

    assert isinstance(features, torch.Tensor)
    assert features.shape == (32, 80)
    assert torch.isfinite(features).all()
