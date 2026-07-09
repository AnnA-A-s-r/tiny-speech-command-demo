"""Small helpers for exploring individual Speech Commands audio files."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / "work" / "matplotlib"))

import matplotlib
import numpy as np
import pandas as pd

from mini_asr.datasets.speech_commands_validation import infer_raw_dir, load_metadata


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def get_metadata_row(metadata: pd.DataFrame, index: int) -> pd.Series:
    """Return one metadata row by integer position."""

    if index < 0 or index >= len(metadata):
        last_index = len(metadata) - 1
        if last_index < 0:
            raise IndexError("Metadata is empty; there are no rows to explore.")
        raise IndexError(
            f"Index {index} is out of range. Valid row indexes are 0 to {last_index}."
        )

    # iloc uses the row position, which is exactly what --index means here.
    return metadata.iloc[index]


def resolve_wav_path(metadata_path: Path, relative_path: str) -> Path:
    """Resolve a metadata relative_path to the matching raw WAV file."""

    raw_dir = infer_raw_dir(metadata_path)
    wav_path = raw_dir / relative_path

    if not wav_path.exists():
        raise FileNotFoundError(
            f"Audio file does not exist: {wav_path}. "
            "Check that the raw dataset folder is present."
        )

    return wav_path


def load_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file with soundfile."""

    try:
        import soundfile as sf
    except ImportError as error:
        raise ImportError(
            "soundfile is required to load WAV audio. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from error

    audio, sample_rate = sf.read(wav_path)
    return np.asarray(audio), int(sample_rate)


def count_channels(audio: np.ndarray) -> int:
    """Count audio channels for mono or multi-channel arrays."""

    if audio.ndim == 1:
        return 1
    return int(audio.shape[1])


def count_frames(audio: np.ndarray) -> int:
    """Count time samples, also called frames in audio files."""

    return int(audio.shape[0])


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert audio to one channel for plotting and spectrogram calculation."""

    if audio.ndim == 1:
        return audio.astype(np.float32)

    # A simple average is enough for exploration and keeps the helper readable.
    return audio.mean(axis=1).astype(np.float32)


def compute_rms_energy(audio: np.ndarray) -> float:
    """Compute root-mean-square energy for the whole audio clip."""

    audio_float = audio.astype(np.float64)
    return float(np.sqrt(np.mean(audio_float**2)))


def summarize_audio(row: pd.Series, audio: np.ndarray, sample_rate: int) -> dict[str, object]:
    """Create the printed audio summary for one selected example."""

    num_frames = count_frames(audio)

    return {
        "split": row["split"],
        "label": row["label"],
        "relative_path": row["relative_path"],
        "sample_rate": sample_rate,
        "number_of_channels": count_channels(audio),
        "number_of_frames_samples": num_frames,
        "duration_seconds": num_frames / sample_rate,
        "dtype": str(audio.dtype),
        "min_amplitude": float(np.min(audio)),
        "max_amplitude": float(np.max(audio)),
        "mean_amplitude": float(np.mean(audio)),
        "rms_energy": compute_rms_energy(audio),
    }


def make_time_axis(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Create x-axis values in seconds for a waveform plot."""

    return np.arange(count_frames(audio)) / sample_rate


def plot_waveform(audio: np.ndarray, sample_rate: int, output_path: Path) -> None:
    """Save a waveform plot.

    A waveform shows amplitude over time. In speech, this lets us see where the
    signal is quiet, loud, or changing quickly.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_axis = make_time_axis(audio, sample_rate)

    plt.figure(figsize=(10, 4))
    if audio.ndim == 1:
        plt.plot(time_axis, audio, linewidth=0.8)
    else:
        for channel_index in range(audio.shape[1]):
            plt.plot(
                time_axis,
                audio[:, channel_index],
                linewidth=0.8,
                label=f"channel {channel_index + 1}",
            )
        plt.legend(loc="upper right")

    plt.title("Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Convert frequencies from Hertz to the mel scale."""

    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert frequencies from the mel scale back to Hertz."""

    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int,
    n_fft: int = 512,
    n_mels: int = 40,
) -> np.ndarray:
    """Create triangular filters that group FFT bins into mel bands."""

    min_mel = hz_to_mel(np.array([0.0]))[0]
    max_mel = hz_to_mel(np.array([sample_rate / 2]))[0]
    mel_points = np.linspace(min_mel, max_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    num_frequency_bins = n_fft // 2 + 1
    filters = np.zeros((n_mels, num_frequency_bins), dtype=np.float32)

    for mel_index in range(n_mels):
        left = bin_points[mel_index]
        center = bin_points[mel_index + 1]
        right = bin_points[mel_index + 2]

        if center > left:
            filters[mel_index, left:center] = (
                np.arange(left, center) - left
            ) / (center - left)

        if right > center:
            filters[mel_index, center:right] = (
                right - np.arange(center, right)
            ) / (right - center)

    return filters


def frame_audio(audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Split audio into overlapping frames for the spectrogram."""

    if len(audio) <= frame_length:
        num_frames = 1
    else:
        num_frames = int(np.ceil((len(audio) - frame_length) / hop_length)) + 1

    padded_length = (num_frames - 1) * hop_length + frame_length
    padded_audio = np.pad(audio, (0, padded_length - len(audio)))

    frame_offsets = hop_length * np.arange(num_frames)[:, None]
    sample_offsets = np.arange(frame_length)[None, :]
    return padded_audio[frame_offsets + sample_offsets]


def compute_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 40,
) -> np.ndarray:
    """Compute a simple log-mel spectrogram with NumPy.

    A mel spectrogram shows frequency content over time on a perceptual
    frequency scale, which is closer to how humans hear pitch differences.
    """

    mono_audio = to_mono(audio)
    frames = frame_audio(mono_audio, frame_length=n_fft, hop_length=hop_length)
    windowed_frames = frames * np.hanning(n_fft)

    power_spectrum = np.abs(np.fft.rfft(windowed_frames, n=n_fft)) ** 2
    mel_filterbank = create_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )
    mel_power = power_spectrum @ mel_filterbank.T

    return 10.0 * np.log10(np.maximum(mel_power, 1e-10))


def plot_mel_spectrogram(
    mel_spectrogram: np.ndarray,
    sample_rate: int,
    hop_length: int,
    output_path: Path,
) -> None:
    """Save a mel spectrogram plot."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_seconds = mel_spectrogram.shape[0] * hop_length / sample_rate

    plt.figure(figsize=(10, 4))
    plt.imshow(
        mel_spectrogram.T,
        origin="lower",
        aspect="auto",
        extent=[0, duration_seconds, 0, mel_spectrogram.shape[1]],
    )
    plt.title("Mel Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Mel band")
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def load_selected_example(metadata_path: Path, index: int) -> tuple[pd.Series, Path]:
    """Load metadata and resolve the WAV path for one row."""

    metadata = load_metadata(metadata_path)
    row = get_metadata_row(metadata, index)
    wav_path = resolve_wav_path(metadata_path, row["relative_path"])
    return row, wav_path
