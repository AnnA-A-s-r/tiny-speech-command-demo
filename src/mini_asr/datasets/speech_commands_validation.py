"""Validation helpers for Speech Commands metadata files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "split",
    "label",
    "relative_path",
    "sample_rate",
    "num_frames",
    "duration_seconds",
]


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    """Load metadata.csv and check that the expected columns are present."""

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_path}")

    # Pandas gives us a simple table-like object for CSV data.
    metadata = pd.read_csv(metadata_path)

    # Fail early if a later validation step would be missing its input column.
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in metadata.columns
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Metadata file is missing required columns: {missing}")

    return metadata


def infer_raw_dir(metadata_path: Path) -> Path:
    """Find the raw dataset directory for a metadata.csv file."""

    metadata_path = Path(metadata_path).resolve()
    dataset_info_path = metadata_path.parent / "dataset_info.json"

    # The preparation script writes dataset_info.json next to metadata.csv.
    # If it is present, use the raw_dir recorded there.
    if dataset_info_path.exists():
        dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
        raw_dir_text = dataset_info.get("raw_dir")
        if raw_dir_text:
            raw_dir = Path(raw_dir_text)
            if raw_dir.is_absolute():
                return raw_dir

            # Try the path from the current working directory first because
            # dataset_info.json stores "data/raw/..." for this beginner project.
            cwd_candidate = Path.cwd() / raw_dir
            if cwd_candidate.exists():
                return cwd_candidate

            # Also support an absolute metadata path from the project tree:
            # project/data/processed/version/metadata.csv -> project/raw path.
            project_candidate = metadata_path.parents[3] / raw_dir
            return project_candidate

    # Fallback for the standard project layout:
    # data/processed/speech_commands_v0.02/metadata.csv
    # data/raw/speech_commands_v0.02/
    return metadata_path.parents[2] / "raw" / metadata_path.parent.name


def get_split_counts(metadata: pd.DataFrame) -> pd.Series:
    """Count examples in each split."""

    return metadata["split"].value_counts().sort_index()


def get_label_counts(metadata: pd.DataFrame) -> pd.Series:
    """Count examples for each label."""

    return metadata["label"].value_counts().sort_index()


def find_missing_files(metadata: pd.DataFrame, raw_dir: Path) -> list[str]:
    """Return relative_path values whose files do not exist under raw_dir."""

    raw_dir = Path(raw_dir)
    missing_files = []

    # Each relative_path should point to an unchanged WAV file in data/raw/.
    for relative_path in metadata["relative_path"]:
        wav_path = raw_dir / relative_path
        if not wav_path.exists():
            missing_files.append(relative_path)

    return missing_files


def find_bad_sample_rates(
    metadata: pd.DataFrame, expected_sample_rate: int = 16000
) -> list[int]:
    """Return sample rates that are not the expected Speech Commands rate."""

    bad_rates = metadata.loc[
        metadata["sample_rate"] != expected_sample_rate, "sample_rate"
    ]
    return sorted(bad_rates.dropna().unique().tolist())


def has_background_noise_label(metadata: pd.DataFrame) -> bool:
    """Check whether the helper _background_noise_ folder leaked in as a label."""

    return (metadata["label"] == "_background_noise_").any()


def find_duplicate_relative_paths(metadata: pd.DataFrame) -> list[str]:
    """Return relative_path values that appear more than once."""

    duplicate_rows = metadata[metadata["relative_path"].duplicated(keep=False)]
    return sorted(duplicate_rows["relative_path"].unique().tolist())


def numeric_stats(metadata: pd.DataFrame, column: str) -> dict[str, float]:
    """Compute simple descriptive statistics for one numeric column."""

    values = metadata[column]

    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "p50": float(values.quantile(0.50)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
    }


def validate_metadata(metadata: pd.DataFrame, raw_dir: Path) -> dict[str, object]:
    """Run all validation checks and return a compact result dictionary."""

    missing_files = find_missing_files(metadata, raw_dir)
    bad_sample_rates = find_bad_sample_rates(metadata)
    duplicate_paths = find_duplicate_relative_paths(metadata)
    contains_background_noise = has_background_noise_label(metadata)

    passed = (
        not missing_files
        and not bad_sample_rates
        and not duplicate_paths
        and not contains_background_noise
    )

    return {
        "passed": passed,
        "missing_files": missing_files,
        "bad_sample_rates": bad_sample_rates,
        "duplicate_paths": duplicate_paths,
        "contains_background_noise": contains_background_noise,
    }
