# Tiny Speech Command Demo

This is a small ASR learning project for keyword classification on
[Google Speech Commands](https://arxiv.org/abs/1804.03209). It is not a
production ASR system and it does not transcribe arbitrary speech. The model
receives one short audio clip and predicts one label from a fixed command list.

The project was built as a first step toward understanding the ASR pipeline:
dataset preparation, audio feature extraction, model training, evaluation,
checkpointing, and a simple mobile-facing inference demo.

## What This Project Shows

- Audio dataset preparation and metadata validation
- WAV loading and log-mel spectrogram feature extraction
- A small PyTorch CNN keyword classifier
- Training, checkpoint saving, independent evaluation, and confusion matrix
  reporting
- Single-WAV prediction from a saved checkpoint
- A simple Flask API used by an Android recording client

## Results

The first experiment used a small command set such as:

```text
yes,no,up,down,stop
```

An earlier 4-label run with `yes,no,up,down` reached:

| Metric | Value |
| --- | ---: |
| Validation accuracy | 0.8895 |
| Validation loss | 0.3554 |
| Feature shape | `[64, 101]` |
| Model | Tiny CNN |
| Parameters | about 23.6K |

The same pipeline was later scaled to 20 labels:

```text
yes,no,up,down,left,right,on,off,stop,go,zero,one,two,three,four,five,six,seven,eight,nine
```

| Metric | Value |
| --- | ---: |
| Training examples | 61,927 |
| Validation examples | 7,346 |
| Best validation accuracy | 0.8934 |
| Average validation loss | 0.4074 |
| Python tests | 58 passed |

Checkpoints and raw datasets are intentionally not committed to Git because
they are generated artifacts. The commands below show how to reproduce them.

## Project Layout

```text
.
├── android_demo/         # Minimal Android recording client
├── docs/                 # Notes and experiment writeups
├── scripts/              # Training, evaluation, prediction, and API tools
├── src/mini_asr/         # Dataset and model code
├── tests/                # Unit tests
├── requirements.txt
└── pyproject.toml
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Run tests:

```bash
pytest
```

## Prepare The Dataset

Download and organize Google Speech Commands v0.02:

```bash
python scripts/prepare_speech_commands.py
```

This writes raw data under `data/raw/` and split metadata under
`data/processed/`. Both directories are ignored by Git.

Validate the generated metadata:

```bash
python scripts/validate_speech_commands.py --metadata data/processed/speech_commands_v0.02/metadata.csv
```

## Train A 5-Word Classifier

```bash
python scripts/train_keyword_classifier.py \
  --metadata data/processed/speech_commands_v0.02/metadata.csv \
  --labels yes,no,up,down,stop \
  --epochs 5 \
  --batch-size 32 \
  --output-dir outputs/checkpoints
```

## Evaluate A Checkpoint

```bash
python scripts/evaluate_keyword_classifier.py \
  --metadata data/processed/speech_commands_v0.02/metadata.csv \
  --checkpoint outputs/checkpoints/best_tiny_cnn.pt \
  --split validation \
  --batch-size 32
```

## Predict One WAV File

```bash
python scripts/predict_keyword.py \
  --audio data/raw/speech_commands_v0.02/yes/00f0204f_nohash_0.wav \
  --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

## Run The Local API

```bash
python scripts/serve_keyword_api.py --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

The API exposes:

- `GET /health`
- `POST /predict`

The Android client in `android_demo/` records a short keyword, sends the WAV to
the local Flask server, and displays the predicted label and top-k
probabilities. See [docs/android_demo.md](docs/android_demo.md).

## Learning Notes

This project deliberately starts with keyword classification because it is much
easier to debug than full ASR. A full ASR system maps audio to a sequence of
text tokens and usually requires alignment, decoding, and word error rate
evaluation. This demo focuses on the earlier building blocks before moving to
larger models.

Good next steps:

1. Add more real phone recordings for the supported commands.
2. Review the confusion matrix and per-class accuracy before changing the
   architecture.
3. Compare this tiny model with a larger pretrained ASR model.
4. Try quantization or a smaller student model for mobile deployment.
