# A Transformer-Based Multimodal Framework for Dementia Detection using Acoustic and Linguistic Features

**Raiyyan Patel, Ridhi Agrawal, Prathamesh Dattani, Rachit Chawda, Neha Katre**
Department of Information Technology, Dwarkadas J. Sanghvi College of Engineering, Mumbai, India

Presented at the **7th International Conference on Data Science and Applications (ICDSA 2026)**, VIT Mauritius, Pierrefonds, Mauritius, July 11–12, 2026 (Springer). See the [certificate of presentation](certificates/ICDSA_2026_Presentation_Certificate.pdf).

<p align="center">
  <img src="certificates/ICDSA_2026_Presentation_Certificate.png" alt="ICDSA 2026 Certificate of Presentation" width="600">
</p>

This repository contains a three-stage pipeline for Alzheimer's dementia screening on the DementiaBank Pitt Corpus (Cookie Theft picture description task):

1. **Text-only:** DistilBERT on participant (`*PAR:`) utterances from CHAT transcripts.
2. **Audio-only:** Wav2Vec 2.0 on 16 kHz speech, chunked into ~10 s windows and pooled per participant.
3. **Multimodal:** Wav2Vec 2.0 + RoBERTa embeddings projected to a shared space and fused with transformer self-attention over `[CLS] + Audio + Text`.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| Text-only (DistilBERT) | 0.8288 | 0.8644 | 0.8226 | 0.8430 |
| Audio-only (Wav2Vec 2.0) | 0.7500 | 0.7500 | 0.7400 | 0.7500 |
| **Multimodal (Wav2Vec 2.0 + RoBERTa)** | **0.9640** | **0.9600** | **0.9600** | **0.9640** |

Multimodal fusion outperforms both unimodal models on every metric. Precision, recall and F1 rise together, so the gain does not come from trading one metric against another. The text-only model is stronger than the audio-only model, which confirms that lexical and syntactic cues carry most of the unimodal signal. The text-only model is evaluated on an 80/20 train/validation split. The audio and multimodal models use a 70/15/15 train/validation/test split. Because the splits differ, compare modalities with caution.

### Text-only confusion matrix (validation, n = 111)

|  | Predicted Control | Predicted Dementia |
| --- | --- | --- |
| **True Control** | 41 (TN) | 8 (FP) |
| **True Dementia** | 11 (FN) | 51 (TP) |

### Dataset

| Statistic | Count |
| --- | --- |
| Total samples | 552 |
| Dementia | 309 |
| Control | 243 |

The class balance leans mildly toward dementia, and transcript lengths are right-skewed with heavy overlap between classes. This motivated the stratified splitting and reporting precision, recall and F1 alongside accuracy.

### Training configurations

| Model | Backbone(s) | Batch size | Epochs | Learning-rate strategy |
| --- | --- | --- | --- | --- |
| Text-only | DistilBERT | 8 | 8 | single LR `2e-5` |
| Audio-only | Wav2Vec 2.0 | 2 (grad accum 4) | 25 (early stop) | encoder `1e-5`, head `1e-4` |
| Multimodal | Wav2Vec 2.0 + RoBERTa | 4 | 15 | encoders `1e-5`, fusion `1e-4` |

All models use AdamW with weight decay `0.01`. The audio and multimodal models use gradient clipping and partial fine-tuning, with the lower encoder layers frozen.

## Repository contents

| File | Description |
| --- | --- |
| `transcript_only_distilbert.ipynb` | Text-only DistilBERT classifier (Google Colab) |
| `audio_only_wav2vec2.ipynb` | Audio-only Wav2Vec 2.0 classifier (Kaggle) |
| `multimodal_wav2vec2_roberta.ipynb` | Multimodal Wav2Vec 2.0 + RoBERTa fusion classifier |
| `*_README.md`, `*_methodology.md` | Per-model run instructions and methodology |
| `certificates/` | ICDSA 2026 certificate of presentation |
| `requirements.txt` | Python dependencies |

## Quick start

**Text-only (Colab):**
1. Mount Google Drive containing the Pitt Corpus.
2. Set `CONTROL_PATH`, `DEMENTIA_PATH` and `SAVE_DIR`, then run all cells.
3. Labels come from the `Control/cookie` and `Dementia/cookie` folders.

**Audio-only and multimodal (Kaggle or Colab, GPU):**
1. Prepare a manifest CSV with `participant_id`, `label` (0 control / 1 dementia), `audio_path`, and, for multimodal, `transcript_path`. Paths are relative to `DATA_ROOT`.
2. Set `DATA_ROOT` and `MANIFEST_PATH` in the configuration cell and run all cells.
3. Both notebooks split by `participant_id` and assert there is no participant overlap between splits.

Install dependencies with `pip install -r requirements.txt`.

## Limitations and responsible use

- The DementiaBank Pitt Corpus is small and may carry demographic confounds, and no external validation set is used.
- Deep multimodal predictions have limited interpretability without dedicated explanation methods.
- Models trained on institutionally recorded speech may degrade on noisy, conversational audio from consumer devices.
- These models are research tools for dementia-risk screening. They must complement, not replace, formal clinical diagnosis.

## Citation

```bibtex
@inproceedings{patel2026dementia,
  title     = {A Transformer-Based Multimodal Framework for Dementia Detection using Acoustic and Linguistic Features},
  author    = {Patel, Raiyyan and Agrawal, Ridhi and Dattani, Prathamesh and Chawda, Rachit and Katre, Neha},
  booktitle = {Proceedings of the 7th International Conference on Data Science and Applications (ICDSA 2026)},
  publisher = {Springer},
  year      = {2026}
}
```
