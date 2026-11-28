# Multimodal: Wav2Vec 2.0 + RoBERTa

## Purpose

This notebook fuses acoustic and linguistic evidence for each participant record. Wav2Vec 2.0 encodes 10-second audio chunks, RoBERTa encodes the cleaned `*PAR:` transcript, and a transformer fusion block attends over `[CLS] + audio + text` before classifying Control (0) versus Dementia (1).

## Run

Open `multimodal_wav2vec2_roberta.ipynb`, set `DATA_ROOT` and `MANIFEST_PATH` in the configuration cell, and run all cells on a GPU runtime (Kaggle or Colab).

## Manifest

| column | meaning |
| --- | --- |
| `participant_id` | stable participant identifier; every repeated session for a person uses the same value |
| `label` | `0` control, `1` dementia |
| `audio_path` | recording path relative to `DATA_ROOT` |
| `transcript_path` | matching `.cha` path relative to `DATA_ROOT` |

Each row pairs one recording with its transcript. The notebook checks that every file exists and that no participant appears in more than one split.

## Outputs

Saved inside `OUTPUT_DIR`:

- `multimodal_splits.csv`: split assignment for every record.
- `multimodal_best.pt`: best checkpoint by validation F1, with its configuration and validation metrics.
- `multimodal_history.csv`: per-epoch training loss and validation metrics.
- `multimodal_test_predictions.csv`: participant-level test probabilities and predictions.
