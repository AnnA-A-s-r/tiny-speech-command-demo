import wave

import pandas as pd
import pytest
import torch

from mini_asr.datasets.speech_commands_dataset import (
    SpeechCommandsDataset,
    convert_to_mono,
    create_mel_filterbank,
    pad_or_truncate_features,
    waveform_to_log_mel_spectrogram,
)


def _write_silent_wav(path, sample_rate=16000, frames=1600):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)


def _make_dataset_files(tmp_path):
    project_dir = tmp_path / "project"
    raw_dir = project_dir / "data" / "raw" / "speech_commands_v0.02"
    metadata_dir = project_dir / "data" / "processed" / "speech_commands_v0.02"
    metadata_path = metadata_dir / "metadata.csv"

    rows = [
        ("train", "yes", "yes/train_yes.wav"),
        ("train", "no", "no/train_no.wav"),
        ("train", "up", "up/train_up.wav"),
        ("train", "down", "down/train_down.wav"),
        ("validation", "yes", "yes/validation_yes.wav"),
        ("test", "no", "no/test_no.wav"),
    ]

    for _, _, relative_path in rows:
        _write_silent_wav(raw_dir / relative_path)

    metadata_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "split": split,
                "label": label,
                "relative_path": relative_path,
                "sample_rate": 16000,
                "num_frames": 1600,
                "duration_seconds": 0.1,
            }
            for split, label, relative_path in rows
        ]
    ).to_csv(metadata_path, index=False)
    (metadata_dir / "dataset_info.json").write_text(
        '{"raw_dir": "data/raw/speech_commands_v0.02"}'
    )

    return project_dir, metadata_path


def test_split_filtering(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    train_dataset = SpeechCommandsDataset(metadata_path, split="train")
    validation_dataset = SpeechCommandsDataset(metadata_path, split="validation")
    test_dataset = SpeechCommandsDataset(metadata_path, split="test")

    assert set(train_dataset.metadata["split"]) == {"train"}
    assert set(validation_dataset.metadata["split"]) == {"validation"}
    assert set(test_dataset.metadata["split"]) == {"test"}


def test_label_filtering(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    dataset = SpeechCommandsDataset(metadata_path, split="train", labels=["yes", "no"])

    assert set(dataset.metadata["label"]) == {"yes", "no"}


def test_label_to_id_preserves_provided_label_order(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    dataset = SpeechCommandsDataset(
        metadata_path,
        split="train",
        labels=["yes", "no", "up", "down"],
    )

    assert dataset.label_to_id == {"yes": 0, "no": 1, "up": 2, "down": 3}
    assert dataset.id_to_label == {0: "yes", 1: "no", 2: "up", 3: "down"}


def test_label_to_id_sorts_labels_when_no_label_list_is_provided(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    dataset = SpeechCommandsDataset(metadata_path, split="train")

    assert dataset.label_to_id == {"down": 0, "no": 1, "up": 2, "yes": 3}


def test_getitem_returns_expected_core_fields(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    dataset = SpeechCommandsDataset(
        metadata_path,
        split="train",
        labels=["yes", "no", "up", "down"],
    )
    item = dataset[0]

    assert set(item) == {"features", "label_id", "label_text", "relative_path"}
    assert isinstance(item["features"], torch.Tensor)
    assert item["features"].ndim == 2
    assert item["features"].shape == (64, 101)
    assert isinstance(item["label_id"], int)
    assert isinstance(item["label_text"], str)
    assert isinstance(item["relative_path"], str)


def test_getitem_uses_custom_target_frames(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    short_dataset = SpeechCommandsDataset(
        metadata_path,
        split="train",
        labels=["yes"],
        target_frames=80,
    )
    long_dataset = SpeechCommandsDataset(
        metadata_path,
        split="train",
        labels=["yes"],
        target_frames=120,
    )

    assert short_dataset[0]["features"].shape == (64, 80)
    assert long_dataset[0]["features"].shape == (64, 120)


def test_invalid_split_raises_clear_error(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)

    with pytest.raises(ValueError, match="Invalid split 'dev'"):
        SpeechCommandsDataset(metadata_path, split="dev")


def test_missing_audio_file_raises_clear_error(tmp_path, monkeypatch):
    project_dir, metadata_path = _make_dataset_files(tmp_path)
    monkeypatch.chdir(project_dir)
    missing_wav = project_dir / "data" / "raw" / "speech_commands_v0.02" / "yes" / "train_yes.wav"
    missing_wav.unlink()

    dataset = SpeechCommandsDataset(metadata_path, split="train", labels=["yes"])

    with pytest.raises(FileNotFoundError, match="Missing audio file"):
        dataset[0]


def test_feature_helpers_return_expected_shapes():
    waveform = torch.stack(
        [
            torch.zeros(1600),
            torch.ones(1600),
        ],
        dim=1,
    )
    mono = convert_to_mono(waveform)
    window = torch.hann_window(400)
    mel_filterbank = create_mel_filterbank(sample_rate=16000, n_fft=400, n_mels=64)

    features = waveform_to_log_mel_spectrogram(
        waveform=mono,
        n_fft=400,
        hop_length=160,
        window=window,
        mel_filterbank=mel_filterbank,
    )

    assert mono.shape == (1600,)
    assert mel_filterbank.shape == (64, 201)
    assert features.shape[0] == 64
    assert torch.isfinite(features).all()


def test_short_feature_tensors_are_padded_on_time_axis():
    features = torch.ones(64, 3)

    fixed = pad_or_truncate_features(features, target_frames=5)

    assert fixed.shape == (64, 5)
    assert torch.equal(fixed[:, :3], features)
    assert torch.equal(fixed[:, 3:], torch.zeros(64, 2))


def test_long_feature_tensors_are_truncated_on_time_axis():
    features = torch.arange(64 * 5).reshape(64, 5)

    fixed = pad_or_truncate_features(features, target_frames=3)

    assert fixed.shape == (64, 3)
    assert torch.equal(fixed, features[:, :3])


def test_exact_length_feature_tensors_are_unchanged():
    features = torch.arange(64 * 4).reshape(64, 4)

    fixed = pad_or_truncate_features(features, target_frames=4)

    assert fixed.shape == (64, 4)
    assert torch.equal(fixed, features)
