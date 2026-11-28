# Audio-only Methodology

## Pipeline overview

- Corpus: DementiaBank Pitt Corpus Cookie Theft recordings, paired at an individual/participant level with transcripts in the broader study.
- Preprocessing: normalize audio and resample to 16 kHz.
- Representation: fixed-length chunks of about 10 seconds go through Wav2Vec 2.0 for contextual speech embeddings.
- Decision unit: aggregate chunk representations to a participant-level representation and make one binary prediction.
- Evaluation split: stratified 70/15/15 train/validation/test for audio experiments.
- Training: 25 epochs with early stopping; batch size 2 with gradient accumulation 4; AdamW; differential rates of encoder `1e-5` and head `1e-4`.
- Metrics: Accuracy, Precision, Recall, and F1.

## Implementation details

The notebook uses `facebook/wav2vec2-base` as a practical Wav2Vec 2.0 checkpoint, mean-pools final hidden states for each chunk, averages chunk logits for participant-level inference, freezes the feature extractor, trains the encoder/head with differential learning rates, clips gradients, and uses validation F1 for early stopping.

## Leakage safeguards

Split before chunking. The split key is `participant_id`, so all recordings and all chunks from a participant remain in exactly one split. The notebook writes the split manifest and asserts disjoint IDs. Validation and test contain no random chunks drawn from training participants.

## Evaluation

Metrics are computed once per participant using the average probability over all chunks, never per chunk. If a split contains one class only, ROC-AUC is recorded as unavailable instead of silently failing; ROC-AUC is reported as a supplementary metric.
