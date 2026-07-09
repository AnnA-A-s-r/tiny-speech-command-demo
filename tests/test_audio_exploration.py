import math

import numpy as np
import pandas as pd
import pytest

from mini_asr.datasets.audio_exploration import (
    compute_mel_spectrogram,
    compute_rms_energy,
    count_channels,
    count_frames,
    create_mel_filterbank,
    frame_audio,
    get_metadata_row,
    plot_mel_spectrogram,
    plot_waveform,
    resolve_wav_path,
    summarize_audio,
    to_mono,
)


def _metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": "train",
                "label": "yes",
                "relative_path": "yes/a.wav",
                "sample_rate": 16000,
                "num_frames": 4,
                "duration_seconds": 0.00025,
            },
            {
                "split": "test",
                "label": "no",
                "relative_path": "no/b.wav",
                "sample_rate": 16000,
                "num_frames": 4,
                "duration_seconds": 0.00025,
            },
        ]
    )


def test_get_metadata_row_rejects_invalid_indexes():
    metadata = _metadata_frame()

    assert get_metadata_row(metadata, 1)["label"] == "no"

    with pytest.raises(IndexError, match="Valid row indexes are 0 to 1"):
        get_metadata_row(metadata, 2)

    with pytest.raises(IndexError, match="Valid row indexes are 0 to 1"):
        get_metadata_row(metadata, -1)


def test_resolve_wav_path_uses_dataset_info(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    metadata_dir = project_dir / "data" / "processed" / "speech_commands_v0.02"
    raw_dir = project_dir / "data" / "raw" / "speech_commands_v0.02"
    wav_path = raw_dir / "yes" / "a.wav"
    metadata_path = metadata_dir / "metadata.csv"

    metadata_dir.mkdir(parents=True)
    wav_path.parent.mkdir(parents=True)
    wav_path.write_bytes(b"not real audio, just checking paths")
    metadata_path.write_text("split,label,relative_path,sample_rate,num_frames,duration_seconds\n")
    (metadata_dir / "dataset_info.json").write_text(
        '{"raw_dir": "data/raw/speech_commands_v0.02"}'
    )
    monkeypatch.chdir(project_dir)

    assert resolve_wav_path(metadata_path, "yes/a.wav") == wav_path


def test_resolve_wav_path_reports_missing_file(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    metadata_dir = project_dir / "data" / "processed" / "speech_commands_v0.02"
    raw_dir = project_dir / "data" / "raw" / "speech_commands_v0.02"
    metadata_path = metadata_dir / "metadata.csv"

    metadata_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    metadata_path.write_text("split,label,relative_path,sample_rate,num_frames,duration_seconds\n")
    (metadata_dir / "dataset_info.json").write_text(
        '{"raw_dir": "data/raw/speech_commands_v0.02"}'
    )
    monkeypatch.chdir(project_dir)

    with pytest.raises(FileNotFoundError, match="Audio file does not exist"):
        resolve_wav_path(metadata_path, "yes/missing.wav")


def test_audio_shape_and_energy_helpers():
    mono_audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    stereo_audio = np.array([[0.0, 0.2], [0.5, -0.5]], dtype=np.float32)

    assert count_channels(mono_audio) == 1
    assert count_channels(stereo_audio) == 2
    assert count_frames(stereo_audio) == 2
    assert np.allclose(to_mono(stereo_audio), np.array([0.1, 0.0], dtype=np.float32))
    assert math.isclose(compute_rms_energy(mono_audio), math.sqrt(0.5 / 3))


def test_summarize_audio_reports_requested_fields():
    row = _metadata_frame().iloc[0]
    audio = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)

    summary = summarize_audio(row, audio, sample_rate=16000)

    assert summary["split"] == "train"
    assert summary["label"] == "yes"
    assert summary["relative_path"] == "yes/a.wav"
    assert summary["number_of_channels"] == 1
    assert summary["number_of_frames_samples"] == 4
    assert summary["dtype"] == "float32"
    assert summary["min_amplitude"] == -0.5
    assert summary["max_amplitude"] == 0.5


def test_frame_audio_pads_short_audio():
    audio = np.array([1.0, 2.0], dtype=np.float32)

    frames = frame_audio(audio, frame_length=4, hop_length=2)

    assert frames.shape == (1, 4)
    assert np.allclose(frames[0], np.array([1.0, 2.0, 0.0, 0.0]))


def test_mel_filterbank_and_spectrogram_shapes():
    audio = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)

    filterbank = create_mel_filterbank(sample_rate=16000, n_fft=512, n_mels=40)
    mel_spectrogram = compute_mel_spectrogram(
        audio,
        sample_rate=16000,
        n_fft=512,
        hop_length=160,
        n_mels=40,
    )

    assert filterbank.shape == (40, 257)
    assert mel_spectrogram.shape[1] == 40
    assert np.isfinite(mel_spectrogram).all()


def test_plot_helpers_create_png_files(tmp_path):
    audio = np.sin(2 * np.pi * 440 * np.arange(800) / 16000).astype(np.float32)
    mel_spectrogram = compute_mel_spectrogram(audio, sample_rate=16000)
    waveform_path = tmp_path / "waveform.png"
    mel_path = tmp_path / "mel_spectrogram.png"

    plot_waveform(audio, sample_rate=16000, output_path=waveform_path)
    plot_mel_spectrogram(
        mel_spectrogram,
        sample_rate=16000,
        hop_length=160,
        output_path=mel_path,
    )

    assert waveform_path.exists()
    assert waveform_path.stat().st_size > 0
    assert mel_path.exists()
    assert mel_path.stat().st_size > 0
