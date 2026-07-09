"""Download and organize the Google Speech Commands dataset.

This module intentionally does not change the raw audio files. It downloads the
original archive, extracts it into a raw data folder, and creates small metadata
CSV files that point back to the unchanged WAV files.
"""

from __future__ import annotations

import csv
import json
import tarfile
import urllib.request
import wave
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


SPEECH_COMMANDS_URLS = {
    "v0.01": "http://download.tensorflow.org/data/speech_commands_v0.01.tar.gz",
    "v0.02": "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
}


@dataclass(frozen=True)
class SpeechCommandRecord:
    """One row in the generated dataset metadata."""

    split: str
    label: str
    relative_path: str
    sample_rate: int
    num_frames: int
    duration_seconds: float


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Download a file, keeping a partial file separate until download finishes."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_destination = destination.with_name(f"{destination.name}.partial")

    # Step 1: avoid downloading again when the archive is already present.
    if destination.exists() and not force:
        print(f"Archive already exists: {destination}")
        return destination

    print(f"Downloading {url}")
    print(f"Destination: {destination}")

    # Step 2: stream the archive in chunks so we do not load gigabytes into RAM.
    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get("Content-Length", "0"))
        downloaded_size = 0
        last_reported_size = 0

        with partial_destination.open("wb") as output_file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break

                output_file.write(chunk)
                downloaded_size += len(chunk)

                # Step 3: print occasional progress updates for large downloads.
                if downloaded_size - last_reported_size >= 100 * 1024 * 1024:
                    if total_size:
                        percent = downloaded_size / total_size * 100
                        print(
                            f"Downloaded {downloaded_size / 1024**2:.0f} MiB "
                            f"({percent:.1f}%)"
                        )
                    else:
                        print(f"Downloaded {downloaded_size / 1024**2:.0f} MiB")
                    last_reported_size = downloaded_size

    # Step 4: rename the completed partial file to the final archive path.
    partial_destination.replace(destination)
    print(f"Download complete: {destination}")
    return destination


def safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    """Extract a tar archive while preventing paths from escaping target_dir."""

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target_dir = target_dir.resolve()

    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            member_path = Path(member.name)

            # Step 1: reject absolute archive paths.
            if member_path.is_absolute():
                raise ValueError(f"Archive member uses absolute path: {member.name}")

            # Step 2: reject paths such as ../../outside.txt.
            resolved_member_path = (target_dir / member.name).resolve()
            if not resolved_member_path.is_relative_to(resolved_target_dir):
                raise ValueError(f"Archive member escapes target directory: {member.name}")

        # Step 3: extract the raw files exactly as they appear in the archive.
        archive.extractall(target_dir)


def extract_archive(archive_path: Path, raw_dir: Path, force: bool = False) -> Path:
    """Extract the Speech Commands archive into the raw data directory."""

    validation_file = raw_dir / "validation_list.txt"
    testing_file = raw_dir / "testing_list.txt"

    # Step 1: if the expected split files exist, assume extraction already ran.
    if validation_file.exists() and testing_file.exists() and not force:
        print(f"Raw dataset already extracted: {raw_dir}")
        return raw_dir

    print(f"Extracting archive into raw data directory: {raw_dir}")
    safe_extract_tar(archive_path, raw_dir)
    print(f"Extraction complete: {raw_dir}")
    return raw_dir


def read_split_file(raw_dir: Path, file_name: str) -> set[str]:
    """Read one official split list from the raw dataset directory."""

    split_file = raw_dir / file_name
    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")

    # Each line is a path such as yes/0a7c2a8d_nohash_0.wav.
    return {
        line.strip().replace("\\", "/")
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def iter_command_wavs(raw_dir: Path):
    """Yield command WAV files while skipping background-noise helper audio."""

    # The archive has one folder per label. The _background_noise_ folder is
    # useful for augmentation later, but it is not a spoken command class.
    for wav_path in sorted(raw_dir.glob("*/*.wav")):
        if wav_path.parent.name.startswith("_"):
            continue
        yield wav_path


def read_wav_info(wav_path: Path) -> tuple[int, int, float]:
    """Read sample rate, frame count, and duration from a WAV file header."""

    # This reads only the WAV header, so it is fast and does not modify audio.
    with wave.open(str(wav_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()

    duration_seconds = num_frames / sample_rate
    return sample_rate, num_frames, duration_seconds


def build_metadata(raw_dir: Path) -> list[SpeechCommandRecord]:
    """Create metadata records from the raw dataset and official split files."""

    validation_paths = read_split_file(raw_dir, "validation_list.txt")
    test_paths = read_split_file(raw_dir, "testing_list.txt")

    # A file should never belong to both official holdout splits.
    overlap = validation_paths & test_paths
    if overlap:
        examples = ", ".join(sorted(overlap)[:5])
        raise ValueError(f"Validation/test split overlap detected: {examples}")

    records: list[SpeechCommandRecord] = []
    discovered_paths: set[str] = set()

    for wav_path in iter_command_wavs(raw_dir):
        relative_path = wav_path.relative_to(raw_dir).as_posix()
        discovered_paths.add(relative_path)

        # Step 1: use Google's official validation and test split lists.
        if relative_path in validation_paths:
            split = "validation"
        elif relative_path in test_paths:
            split = "test"
        else:
            split = "train"

        # Step 2: use the parent folder name as the label.
        label = wav_path.parent.name

        # Step 3: read basic audio metadata without changing the WAV file.
        sample_rate, num_frames, duration_seconds = read_wav_info(wav_path)

        records.append(
            SpeechCommandRecord(
                split=split,
                label=label,
                relative_path=relative_path,
                sample_rate=sample_rate,
                num_frames=num_frames,
                duration_seconds=round(duration_seconds, 6),
            )
        )

    # Step 4: make sure every official validation/test path was actually found.
    missing_paths = (validation_paths | test_paths) - discovered_paths
    if missing_paths:
        examples = ", ".join(sorted(missing_paths)[:5])
        raise FileNotFoundError(f"Split files reference missing WAV files: {examples}")

    return records


def write_metadata(
    records: list[SpeechCommandRecord],
    processed_dir: Path,
    raw_dir: Path,
    version: str,
    source_url: str,
) -> dict:
    """Write all metadata files for the prepared dataset."""

    processed_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: write one combined metadata file for quick inspection.
    metadata_path = processed_dir / "metadata.csv"
    _write_csv(metadata_path, records)

    # Step 2: write one CSV per split for easy training/evaluation loading.
    split_paths = {}
    for split in ("train", "validation", "test"):
        split_records = [record for record in records if record.split == split]
        split_path = processed_dir / f"{split}.csv"
        _write_csv(split_path, split_records)
        split_paths[split] = split_path.name

    # Step 3: write a JSON summary that documents where everything came from.
    split_counts = Counter(record.split for record in records)
    label_counts = Counter(record.label for record in records)
    summary = {
        "dataset_name": "Google Speech Commands",
        "version": version,
        "source_url": source_url,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "processed_dir": str(processed_dir),
        "metadata_file": metadata_path.name,
        "split_files": split_paths,
        "split_counts": dict(sorted(split_counts.items())),
        "num_examples": len(records),
        "num_labels": len(label_counts),
        "labels": sorted(label_counts),
        "notes": [
            "Raw WAV files are kept unchanged.",
            "Validation and test splits come from the official split files.",
            "Train split contains command WAV files not listed in validation/test.",
            "The _background_noise_ folder is skipped in metadata.",
        ],
    }

    summary_path = processed_dir / "dataset_info.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote metadata: {metadata_path}")
    print(f"Wrote split files: {processed_dir}")
    print(f"Wrote dataset summary: {summary_path}")
    return summary


def _write_csv(path: Path, records: list[SpeechCommandRecord]) -> None:
    """Write records to CSV with stable column order."""

    fieldnames = [
        "split",
        "label",
        "relative_path",
        "sample_rate",
        "num_frames",
        "duration_seconds",
    ]

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def prepare_speech_commands(
    data_dir: Path,
    version: str = "v0.02",
    skip_download: bool = False,
    force_download: bool = False,
    force_extract: bool = False,
) -> dict:
    """Download, extract, split, and describe Google Speech Commands."""

    if version not in SPEECH_COMMANDS_URLS:
        valid_versions = ", ".join(sorted(SPEECH_COMMANDS_URLS))
        raise ValueError(f"Unknown version {version!r}. Choose one of: {valid_versions}")

    source_url = SPEECH_COMMANDS_URLS[version]
    raw_root = data_dir / "raw"
    processed_root = data_dir / "processed"
    archive_path = raw_root / f"speech_commands_{version}.tar.gz"
    raw_dir = raw_root / f"speech_commands_{version}"
    processed_dir = processed_root / f"speech_commands_{version}"

    # Step 1: download the original archive unless the user explicitly skips it.
    if skip_download:
        print("Skipping download because --skip-download was provided.")
    else:
        download_file(source_url, archive_path, force=force_download)

    # Step 2: extract the archive into data/raw/, preserving the original files.
    extract_archive(archive_path, raw_dir, force=force_extract)

    # Step 3: create train/validation/test records from the official split files.
    records = build_metadata(raw_dir)

    # Step 4: write CSV and JSON metadata under data/processed/.
    return write_metadata(records, processed_dir, raw_dir, version, source_url)
