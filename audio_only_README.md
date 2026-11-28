# Audio-only: Wav2Vec 2.0

## Purpose

This notebook implements the audio-only pathway: resample recordings to 16 kHz, segment into approximately 10-second chunks, encode chunks using Wav2Vec 2.0, pool at the participant level, and classify Control (0) versus Dementia (1).

## Run

Open `audio_only_wav2vec2.ipynb`, set paths in the configuration cell, and use a manifest with `participant_id`, `label`, and `audio_path`.


# Dataset contract

Prepare a CSV manifest rather than deriving labels from folder names. Required columns:

| column | meaning |
| --- | --- |
| `participant_id` | stable participant identifier; every repeated session for a person uses the same value |
| `label` | `0` control, `1` dementia |
| `audio_path` | path relative to `DATA_ROOT` |

The notebook splits by `participant_id`, asserts no participant overlap, then chunks recordings. This prevents chunk- or session-level leakage. Verify label provenance and participant IDs before training.

## Outputs

The notebook saves `audio_splits.csv`, `audio_best.pt`, and `audio_test_predictions.csv` inside `OUTPUT_DIR`. The checkpoint contains model state, configuration, epoch, and validation metrics.
