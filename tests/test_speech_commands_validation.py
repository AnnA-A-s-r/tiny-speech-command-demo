import json

import pandas as pd

from mini_asr.datasets.speech_commands_validation import (
    find_bad_sample_rates,
    find_duplicate_relative_paths,
    find_missing_files,
    get_label_counts,
    get_split_counts,
    has_background_noise_label,
    infer_raw_dir,
    load_metadata,
    numeric_stats,
    validate_metadata,
)


def _metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "train",
                "label": "yes",
                "relative_path": "yes/a.wav",
                "sample_rate": 16000,
                "num_frames": 16000,
                "duration_seconds": 1.0,
            },
            {
                "split": "validation",
                "label": "no",
                "relative_path": "no/b.wav",
                "sample_rate": 16000,
                "num_frames": 8000,
                "duration_seconds": 0.5,
            },
            {
                "split": "test",
                "label": "yes",
                "relative_path": "yes/c.wav",
                "sample_rate": 16000,
                "num_frames": 4000,
                "duration_seconds": 0.25,
            },
        ]
    )


def test_load_metadata_requires_expected_columns(tmp_path):
    metadata_path = tmp_path / "metadata.csv"
    _metadata_frame().to_csv(metadata_path, index=False)

    loaded = load_metadata(metadata_path)

    assert list(loaded["relative_path"]) == ["yes/a.wav", "no/b.wav", "yes/c.wav"]


def test_split_and_label_counts_are_sorted():
    metadata = _metadata_frame()

    assert get_split_counts(metadata).to_dict() == {
        "test": 1,
        "train": 1,
        "validation": 1,
    }
    assert get_label_counts(metadata).to_dict() == {"no": 1, "yes": 2}


def test_find_missing_files_uses_raw_dir(tmp_path):
    metadata = _metadata_frame()
    raw_dir = tmp_path / "raw"
    (raw_dir / "yes").mkdir(parents=True)
    (raw_dir / "no").mkdir(parents=True)
    (raw_dir / "yes" / "a.wav").write_bytes(b"")
    (raw_dir / "no" / "b.wav").write_bytes(b"")

    assert find_missing_files(metadata, raw_dir) == ["yes/c.wav"]


def test_sample_rate_background_noise_and_duplicate_checks():
    metadata = _metadata_frame()
    bad_row = metadata.iloc[[0]].copy()
    bad_row.loc[bad_row.index[0], "sample_rate"] = 8000
    bad_row.loc[bad_row.index[0], "label"] = "_background_noise_"
    metadata = pd.concat([metadata, bad_row], ignore_index=True)

    assert find_bad_sample_rates(metadata) == [8000]
    assert has_background_noise_label(metadata)
    assert find_duplicate_relative_paths(metadata) == ["yes/a.wav"]


def test_numeric_stats_reports_expected_percentiles():
    metadata = _metadata_frame()

    stats = numeric_stats(metadata, "num_frames")

    assert stats["min"] == 4000
    assert stats["max"] == 16000
    assert stats["p50"] == 8000


def test_validate_metadata_passes_when_all_checks_are_clean(tmp_path):
    metadata = _metadata_frame()
    raw_dir = tmp_path / "raw"
    for relative_path in metadata["relative_path"]:
        wav_path = raw_dir / relative_path
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path.write_bytes(b"")

    result = validate_metadata(metadata, raw_dir)

    assert result["passed"] is True


def test_infer_raw_dir_reads_dataset_info(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    metadata_dir = project_dir / "data" / "processed" / "speech_commands_v0.02"
    raw_dir = project_dir / "data" / "raw" / "speech_commands_v0.02"
    metadata_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    metadata_path = metadata_dir / "metadata.csv"
    metadata_path.write_text("split,label,relative_path,sample_rate,num_frames,duration_seconds\n")
    (metadata_dir / "dataset_info.json").write_text(
        json.dumps({"raw_dir": "data/raw/speech_commands_v0.02"})
    )
    monkeypatch.chdir(project_dir)

    assert infer_raw_dir(metadata_path) == raw_dir
