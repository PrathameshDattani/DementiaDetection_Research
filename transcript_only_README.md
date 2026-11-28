# Transcript-only: DistilBERT

## Purpose

This notebook parses only participant turns (`*PAR:`) from CHAT transcripts of the Cookie Theft task, removes CHAT markup, concatenates one document per transcript, and fine-tunes a DistilBERT binary sequence classifier (Control = 0, Dementia = 1).

## Data layout

The notebook reads `.cha` files directly from the Pitt Corpus folder structure and assigns labels by folder:

| variable | folder | label |
| --- | --- | --- |
| `CONTROL_PATH` | `Pitt/Control/cookie` | `0` |
| `DEMENTIA_PATH` | `Pitt/Dementia/cookie` | `1` |

## Run

The notebook was developed on Google Colab with a T4 GPU and the corpus stored in Google Drive.

1. Mount Google Drive and place the Pitt Corpus under it.
2. Set `CONTROL_PATH`, `DEMENTIA_PATH`, and `SAVE_DIR` in the configuration cell.
3. Run all cells.

## Outputs

Hugging Face `Trainer` checkpoints are written to `SAVE_DIR` after every epoch, and the best checkpoint (by validation loss) is reloaded at the end of training. The final cell prints validation Accuracy, Precision, Recall, and F1.
