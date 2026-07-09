import csv
import json
import wave
from pathlib import Path

from mini_asr.datasets.speech_commands import build_metadata, write_metadata


def _write_silent_wav(path: Path, sample_rate: int = 16000, frames: int = 1600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)


def test_build_metadata_uses_official_splits(tmp_path):
    raw_dir = tmp_path / "raw" / "speech_commands_v0.02"

    _write_silent_wav(raw_dir / "yes" / "train.wav")
    _write_silent_wav(raw_dir / "yes" / "validation.wav")
    _write_silent_wav(raw_dir / "no" / "test.wav")
    _write_silent_wav(raw_dir / "_background_noise_" / "noise.wav")

    (raw_dir / "validation_list.txt").write_text("yes/validation.wav\n")
    (raw_dir / "testing_list.txt").write_text("no/test.wav\n")

    records = build_metadata(raw_dir)
    split_by_path = {record.relative_path: record.split for record in records}

    assert split_by_path == {
        "no/test.wav": "test",
        "yes/train.wav": "train",
        "yes/validation.wav": "validation",
    }
    assert all(record.label != "_background_noise_" for record in records)
    assert all(record.sample_rate == 16000 for record in records)


def test_write_metadata_creates_combined_and_split_files(tmp_path):
    raw_dir = tmp_path / "raw" / "speech_commands_v0.02"
    processed_dir = tmp_path / "processed" / "speech_commands_v0.02"

    _write_silent_wav(raw_dir / "yes" / "train.wav")
    _write_silent_wav(raw_dir / "yes" / "validation.wav")
    _write_silent_wav(raw_dir / "no" / "test.wav")

    (raw_dir / "validation_list.txt").write_text("yes/validation.wav\n")
    (raw_dir / "testing_list.txt").write_text("no/test.wav\n")

    records = build_metadata(raw_dir)
    summary = write_metadata(
        records=records,
        processed_dir=processed_dir,
        raw_dir=raw_dir,
        version="v0.02",
        source_url="https://example.com/speech_commands_v0.02.tar.gz",
    )

    assert (processed_dir / "metadata.csv").exists()
    assert (processed_dir / "train.csv").exists()
    assert (processed_dir / "validation.csv").exists()
    assert (processed_dir / "test.csv").exists()
    assert summary["split_counts"] == {"test": 1, "train": 1, "validation": 1}

    with (processed_dir / "train.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows[0]["relative_path"] == "yes/train.wav"

    info = json.loads((processed_dir / "dataset_info.json").read_text())
    assert info["num_examples"] == 3
    assert info["labels"] == ["no", "yes"]
