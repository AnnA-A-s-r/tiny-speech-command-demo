# Mini ASR Progress Report

Date: July 8, 2026

This report records progress for the Tiny Speech Command Demo. The goal is to
learn the engineering pipeline behind ASR systems by building a small keyword
classifier locally.

This is not production ASR. The model predicts one command label from a fixed
list instead of transcribing arbitrary speech.

## Project Goal

Build a complete, understandable keyword classification pipeline:

1. Download and organize Google Speech Commands.
2. Validate dataset metadata.
3. Convert WAV audio into fixed-length log-mel spectrogram features.
4. Train a small CNN classifier.
5. Save and reload checkpoints.
6. Evaluate with accuracy, loss, confusion matrix, and per-class metrics.
7. Serve predictions through a local API for a simple Android demo.

## 2026-07-08 Progress Update

The project moved from a small proof of concept to a larger 20-label baseline.
The same `TinyCNNKeywordClassifier`, `SpeechCommandsDataset`, and
training/evaluation scripts were reused. The model architecture was not changed.

Labels used:

```text
yes,no,up,down,left,right,on,off,stop,go,zero,one,two,three,four,five,six,seven,eight,nine
```

### Why It Mattered

The first small-label experiment proved that the pipeline worked end to end.
The 20-label run tested whether the same simple CNN could still learn useful
keyword patterns as the classification problem became larger.

This is still keyword classification, not full ASR, because the model predicts
one label from a fixed word list instead of producing text sequences.

### Training And Evaluation Results

| Metric | Value |
| --- | ---: |
| Training examples | 61,927 |
| Validation examples | 7,346 |
| Best training-time validation accuracy | 0.8934 |
| Best epoch | 9 |
| Final epoch validation accuracy | 0.8888 |
| Independent validation accuracy | 0.8934 |
| Average validation loss | 0.4074 |
| Target validation accuracy | 0.70 |

The 20-label TinyCNN baseline exceeded the target validation accuracy of
`0.70`.

Example training command:

```bash
python scripts/train_keyword_classifier.py --metadata data/processed/speech_commands_v0.02/metadata.csv --labels yes,no,up,down,left,right,on,off,stop,go,zero,one,two,three,four,five,six,seven,eight,nine --epochs 10 --batch-size 64 --learning-rate 1e-3 --output-dir outputs/checkpoints_20words_tinycnn
```

Example evaluation command:

```bash
python scripts/evaluate_keyword_classifier.py --metadata data/processed/speech_commands_v0.02/metadata.csv --checkpoint outputs/checkpoints_20words_tinycnn/best_tiny_cnn.pt --split validation --batch-size 64
```

### Android Demo

A simple Android + Mac-side inference demo was built for the keyword
classifier. The Android app records audio, sends it to a local Python server
running on the Mac, and displays the predicted keyword result.

Main pieces:

- `scripts/serve_keyword_api.py`
- `tests/test_serve_keyword_api.py`
- `docs/android_demo.md`
- `android_demo/`

Start the local keyword API:

```bash
python scripts/serve_keyword_api.py --checkpoint outputs/checkpoints/best_tiny_cnn.pt
```

### Verification

Python tests passed:

```text
58 passed
```

The training and independent evaluation results matched on the best checkpoint,
with validation accuracy `0.8934`.

### Current Limitations

- This is still a keyword classifier, not arbitrary speech transcription.
- Checkpoints are local generated artifacts and are not committed to Git.
- Real phone recordings may be harder than dataset audio because of microphone
  differences, background noise, distance from the speaker, and pronunciation
  variation.
- The Android demo runs inference on the Mac-side server, not on device.

### Recommended Next Steps

1. Test the Android demo with more real phone recordings.
2. Review confusion matrix and per-class accuracy to find weak labels.
3. Add a small held-out custom recording set for robustness checks.
4. Compare this tiny CNN against a pretrained ASR model on the same commands.
5. Explore quantization or distillation if mobile deployment becomes the goal.

## 2026-07-07 Progress Update

### What Was Built

The project reached its first working keyword classification pipeline:

- Google Speech Commands v0.02 download and organization
- `metadata.csv` generation for train, validation, and test splits
- dataset validation for paths, sample rate, labels, duplicates, durations, and
  frame counts
- audio exploration for waveform and mel spectrogram visualization
- `SpeechCommandsDataset`, a PyTorch dataset for WAV-to-feature loading
- fixed-length mel spectrogram features with shape `[64, 101]`
- `TinyCNNKeywordClassifier`, a small CNN keyword model
- training script with checkpoint saving
- independent evaluation script
- prediction script for one WAV file

### Why This Is Simplified ASR

Full ASR usually maps audio to a sequence of text tokens or words. That requires
sequence modeling, alignment, decoding, and metrics such as word error rate.

This project deliberately starts smaller. The model receives one short audio
clip and predicts one class from a fixed keyword list. For a compact demo, the
selected labels can be:

```text
yes,no,up,down,stop
```

### Pipeline

The current pipeline is:

1. Start with a WAV file from Google Speech Commands.
2. Load the raw waveform from disk.
3. Convert audio to mono if needed.
4. Verify the expected sample rate of `16000`.
5. Convert the waveform into a log-mel spectrogram.
6. Pad or truncate the feature to `[64, 101]`.
7. Pass the feature tensor through `TinyCNNKeywordClassifier`.
8. Produce raw logits for the selected keyword labels.
9. During prediction, convert logits to probabilities with softmax.
10. Return the most likely keyword.

The model treats a mel spectrogram like a small 2D image: one axis is mel
frequency and the other is time. The CNN learns local time-frequency patterns
that help distinguish short spoken keywords.

### Initial Training And Evaluation

Initial 4-label experiment:

- Dataset: Google Speech Commands v0.02
- Task: keyword classification
- Labels: `yes`, `no`, `up`, `down`
- Feature: log-mel spectrogram
- Feature shape: `[64, 101]`
- Model: Tiny CNN
- Model parameters: about `23,556`
- Training length: `5` epochs

Validation results after 5 epochs:

- Validation accuracy: `0.8895`
- Validation average loss: `0.3554`

Per-class validation accuracy:

| Label | Accuracy |
| --- | ---: |
| yes | 0.8715 |
| no | 0.8744 |
| up | 0.9571 |
| down | 0.8621 |

These results show that a small CNN can learn useful keyword distinctions, but
they should not be interpreted as production ASR performance.
