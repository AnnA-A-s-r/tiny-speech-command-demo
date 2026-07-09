# Google Speech Commands Dataset

This project prepares Google Speech Commands without modifying the raw audio.

## Prepare The Dataset

From the repository root, run:

```bash
python scripts/prepare_speech_commands.py
```

By default this prepares Speech Commands `v0.02` and creates:

```text
data/
├── raw/
│   ├── speech_commands_v0.02.tar.gz
│   └── speech_commands_v0.02/
└── processed/
    └── speech_commands_v0.02/
        ├── metadata.csv
        ├── train.csv
        ├── validation.csv
        ├── test.csv
        └── dataset_info.json
```

## What The Script Does

1. Downloads the original archive into `data/raw/`.
2. Extracts the archive into `data/raw/speech_commands_v0.02/`.
3. Leaves all raw WAV files unchanged.
4. Reads Google's official `validation_list.txt` and `testing_list.txt`.
5. Creates the train split from command WAV files not in validation or test.
6. Writes CSV metadata files under `data/processed/`.

The generated CSV files contain:

- `split`
- `label`
- `relative_path`
- `sample_rate`
- `num_frames`
- `duration_seconds`

The `relative_path` column points back to the unchanged raw dataset folder.

## Validate The Metadata

After preparing the dataset, run:

```bash
python scripts/validate_speech_commands.py --metadata data/processed/speech_commands_v0.02/metadata.csv
```

The validation script checks:

- all referenced WAV files exist
- all sample rates are `16000`
- `_background_noise_` is not used as a label
- `relative_path` values are unique
- duration and frame-count statistics look reasonable

## Explore One Audio File

Run:

```bash
python scripts/explore_audio.py --metadata data/processed/speech_commands_v0.02/metadata.csv --index 0 --output-dir outputs/audio_explorer
```

This prints basic audio information and saves:

- `outputs/audio_explorer/waveform.png`
- `outputs/audio_explorer/mel_spectrogram.png`

## Inspect A PyTorch Dataset Item

Run:

```bash
python scripts/inspect_dataset_item.py --metadata data/processed/speech_commands_v0.02/metadata.csv --split train --index 0 --labels yes,no,up,down,stop
```

`SpeechCommandsDataset` computes features on the fly. By default, it pads or
truncates the time axis so every item has feature shape `[64, 101]`, which makes
examples easy to batch with a PyTorch `DataLoader`. It returns:

- `features`: a `torch.Tensor` with shape `[n_mels, target_frames]`
- `label_id`: an integer label for ML training
- `label_text`: the original text label
- `relative_path`: the raw WAV path inside the dataset

When labels are provided, label ids preserve that provided order. Without a
label list, labels are sorted alphabetically before ids are assigned.

## Inspect The Tiny CNN

Run:

```bash
python scripts/inspect_model_forward.py --metadata data/processed/speech_commands_v0.02/metadata.csv --labels yes,no,up,down,stop --batch-size 4
```

This creates a small keyword classifier and runs one forward pass. The model
outputs logits, which are raw class scores before softmax.

## Train The Tiny CNN

Run:

```bash
python scripts/train_keyword_classifier.py --metadata data/processed/speech_commands_v0.02/metadata.csv --labels yes,no,up,down,stop --epochs 1 --batch-size 32 --output-dir outputs/checkpoints
```

This trains only a simple keyword classifier, not a full ASR sequence model. It
saves the best validation checkpoint to `outputs/checkpoints/best_tiny_cnn.pt`.

## Evaluate The Tiny CNN

Run:

```bash
python scripts/evaluate_keyword_classifier.py --metadata data/processed/speech_commands_v0.02/metadata.csv --checkpoint outputs/checkpoints/best_tiny_cnn.pt --split validation --batch-size 32
```

The evaluator loads labels and feature parameters from the checkpoint, then
reports average loss, overall accuracy, a confusion matrix, and per-class
accuracy.

## Predict One Keyword

Run:

```bash
python scripts/predict_keyword.py --audio data/raw/speech_commands_v0.02/down/00176480_nohash_0.wav --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

The prediction script loads the checkpoint's label mapping and feature
parameters, applies the same mel spectrogram settings used during training, and
prints softmax probabilities for display.
