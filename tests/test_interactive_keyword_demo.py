from pathlib import Path

import pytest

from scripts.interactive_keyword_demo import (
    format_result_status,
    infer_true_label,
    validate_audio_path,
)


def test_infer_true_label_for_speech_commands_path():
    path = Path("data/raw/speech_commands_v0.02/yes/00f0204f_nohash_0.wav")

    assert infer_true_label(path) == "yes"


def test_infer_true_label_returns_none_for_other_path():
    path = Path("examples/custom.wav")

    assert infer_true_label(path) is None


def test_format_result_status():
    assert format_result_status("yes", "yes") == "CORRECT"
    assert format_result_status("no", "yes") == "WRONG"
    assert format_result_status("yes", None) == "UNKNOWN"


def test_validate_audio_path_rejects_non_wav(tmp_path):
    text_file = tmp_path / "audio.txt"
    text_file.write_text("not audio")

    with pytest.raises(ValueError, match="Expected a .wav file"):
        validate_audio_path(text_file)
