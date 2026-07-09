"""PyTorch Dataset for Google Speech Commands.

This module turns one metadata row into:

metadata row -> WAV waveform -> mel spectrogram tensor -> label id

The returned feature tensor has shape [n_mels, target_frames].
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from mini_asr.datasets.speech_commands_validation import infer_raw_dir, load_metadata


VALID_SPLITS = {"train", "validation", "test"}


class SpeechCommandsDataset(Dataset):
    """Load Speech Commands examples as mel spectrogram features.

    Label mapping is deterministic:
    - if labels is provided, label ids preserve that label order
    - if labels is not provided, label ids use alphabetical label order
    """

    def __init__(
        self,
        metadata_path: Path,
        split: str,
        labels: Sequence[str] | None = None,
        sample_rate: int = 16000,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        target_frames: int = 101,
    ) -> None:
        if split not in VALID_SPLITS:
            valid = ", ".join(sorted(VALID_SPLITS))
            raise ValueError(f"Invalid split {split!r}. Expected one of: {valid}.")

        if target_frames <= 0:
            raise ValueError("target_frames must be a positive integer.")

        self.metadata_path = Path(metadata_path)
        self.raw_dir = infer_raw_dir(self.metadata_path)
        self.split = split
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_frames = target_frames

        metadata = load_metadata(self.metadata_path)
        metadata = metadata[metadata["split"] == split].copy()

        requested_labels = _clean_labels(labels)
        if requested_labels is not None:
            metadata = metadata[metadata["label"].isin(requested_labels)].copy()
            present_labels = set(metadata["label"].unique())
            label_names = [label for label in requested_labels if label in present_labels]
        else:
            label_names = sorted(metadata["label"].unique().tolist())

        if metadata.empty:
            raise ValueError(
                f"No examples found for split={split!r}"
                + (
                    f" and labels={requested_labels!r}."
                    if requested_labels is not None
                    else "."
                )
            )

        self.metadata = metadata.reset_index(drop=True)
        self.label_to_id = {
            label_text: label_id for label_id, label_text in enumerate(label_names)
        }
        self.id_to_label = {
            label_id: label_text for label_text, label_id in self.label_to_id.items()
        }

        # Reuse these tensors for every item instead of rebuilding them each time.
        self.window = torch.hann_window(self.n_fft)
        self.mel_filterbank = create_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
        )

    def __len__(self) -> int:
        """Return the number of examples after split and label filtering."""

        return len(self.metadata)

    def __getitem__(self, index: int) -> dict[str, object]:
        """Load one WAV file and return features plus label information."""

        if index < 0 or index >= len(self):
            raise IndexError(
                f"Index {index} is out of range. "
                f"Valid row indexes are 0 to {len(self) - 1}."
            )

        row = self.metadata.iloc[index]
        relative_path = str(row["relative_path"])
        label_text = str(row["label"])
        wav_path = self.raw_dir / relative_path

        if not wav_path.exists():
            raise FileNotFoundError(f"Missing audio file: {wav_path}")

        # The waveform is the raw time-domain signal: amplitude values over time.
        waveform, loaded_sample_rate = load_waveform(wav_path)
        if loaded_sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected sample_rate={self.sample_rate}, "
                f"but {wav_path} has sample_rate={loaded_sample_rate}."
            )

        metadata_sample_rate = int(row["sample_rate"])
        if metadata_sample_rate != self.sample_rate:
            raise ValueError(
                f"Metadata for {relative_path} says sample_rate={metadata_sample_rate}; "
                f"expected {self.sample_rate}."
            )

        # A mel spectrogram is a time-frequency feature used as model input.
        features = waveform_to_log_mel_spectrogram(
            waveform=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            mel_filterbank=self.mel_filterbank,
        )
        # Fixed-length features are useful because PyTorch DataLoader can batch
        # tensors only when their shapes match. We pad or truncate only the time
        # axis, so the mel-frequency axis stays unchanged.
        features = pad_or_truncate_features(features, self.target_frames)

        # label_text is converted to label_id because ML losses expect numbers.
        label_id = int(self.label_to_id[label_text])

        return {
            "features": features,
            "label_id": label_id,
            "label_text": label_text,
            "relative_path": relative_path,
        }


def _clean_labels(labels: Sequence[str] | None) -> list[str] | None:
    """Normalize optional labels while preserving the user's order."""

    if labels is None:
        return None

    cleaned_labels = []
    seen = set()
    for label in labels:
        label_text = str(label).strip()
        if label_text and label_text not in seen:
            cleaned_labels.append(label_text)
            seen.add(label_text)

    return cleaned_labels


def load_waveform(wav_path: Path) -> tuple[torch.Tensor, int]:
    """Load a WAV file and return a mono float tensor."""

    try:
        import soundfile as sf
    except ImportError as error:
        raise ImportError(
            "soundfile is required to load WAV files. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from error

    audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=False)
    waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    waveform = convert_to_mono(waveform)
    return waveform, int(sample_rate)


def convert_to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Convert mono or multi-channel audio to one channel."""

    if waveform.ndim == 1:
        return waveform

    if waveform.ndim == 2:
        # soundfile returns multi-channel audio as [time, channels].
        return waveform.mean(dim=1)

    raise ValueError(f"Expected 1D or 2D waveform, got shape {tuple(waveform.shape)}.")


def hz_to_mel(frequencies_hz: torch.Tensor) -> torch.Tensor:
    """Convert Hertz frequencies to mel frequencies."""

    return 2595.0 * torch.log10(1.0 + frequencies_hz / 700.0)


def mel_to_hz(frequencies_mel: torch.Tensor) -> torch.Tensor:
    """Convert mel frequencies back to Hertz."""

    return 700.0 * (10.0 ** (frequencies_mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 64,
) -> torch.Tensor:
    """Create triangular filters for a simple mel spectrogram."""

    num_frequency_bins = n_fft // 2 + 1
    min_mel = hz_to_mel(torch.tensor(0.0))
    max_mel = hz_to_mel(torch.tensor(sample_rate / 2.0))
    mel_points = torch.linspace(min_mel, max_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = torch.floor((n_fft + 1) * hz_points / sample_rate).long()

    filters = torch.zeros(n_mels, num_frequency_bins)
    for mel_index in range(n_mels):
        left = int(bin_points[mel_index])
        center = int(bin_points[mel_index + 1])
        right = int(bin_points[mel_index + 2])

        if center > left:
            filters[mel_index, left:center] = (
                torch.arange(left, center) - left
            ) / (center - left)

        if right > center:
            filters[mel_index, center:right] = (
                right - torch.arange(center, right)
            ) / (right - center)

    return filters


def waveform_to_log_mel_spectrogram(
    waveform: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    mel_filterbank: torch.Tensor,
) -> torch.Tensor:
    """Convert a waveform tensor to log-mel spectrogram features."""

    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    power_spectrogram = stft.abs().pow(2)
    mel_spectrogram = mel_filterbank @ power_spectrogram

    return torch.log(torch.clamp(mel_spectrogram, min=1e-10))


def pad_or_truncate_features(
    features: torch.Tensor,
    target_frames: int,
) -> torch.Tensor:
    """Pad or truncate mel features to [n_mels, target_frames]."""

    if features.ndim != 2:
        raise ValueError(
            f"Expected features with shape [n_mels, time_frames], "
            f"got {tuple(features.shape)}."
        )

    if target_frames <= 0:
        raise ValueError("target_frames must be a positive integer.")

    current_frames = features.shape[1]
    if current_frames == target_frames:
        return features

    if current_frames > target_frames:
        # Truncate only the time axis.
        return features[:, :target_frames]

    # Pad zeros only on the time axis.
    missing_frames = target_frames - current_frames
    padding = torch.zeros(
        features.shape[0],
        missing_frames,
        dtype=features.dtype,
        device=features.device,
    )
    return torch.cat([features, padding], dim=1)
