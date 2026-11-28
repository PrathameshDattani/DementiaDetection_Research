# Multimodal Methodology

## Inputs

- **Audio:** mono, resampled to 16 kHz, cut into fixed 10 s chunks (a trailing fragment under 1 s is dropped), and each chunk normalised to zero mean and unit variance.
- **Text:** only `*PAR:` turns, including tab-indented continuation lines. Timestamps, bracketed codes, parenthesised pauses, `&-` fillers/events, overlap markers and punctuation are removed, and the text is lower-cased. Utterances are joined into one document per record and tokenised by RoBERTa (maximum 512 tokens).

## Architecture (late fusion)

1. **Audio branch:** `facebook/wav2vec2-base`. Frame outputs are mean-pooled per chunk, then chunk embeddings are averaged into one audio vector `h_a`.
2. **Text branch:** `roberta-base`. The token-level hidden states `H_t` are kept, together with the attention mask.
3. **Shared space:** linear projection + LayerNorm of `h_a` and `H_t` to a 256-d latent space. A learned modality embedding (CLS / audio / text) is added to each token.
4. **Fusion:** a learned `[CLS]` token is prepended to form `H_f = [h_cls; h_a; H_t]`. This passes through a 2-layer, 4-head pre-norm transformer encoder, with padded text positions masked out.
5. **Classifier:** LayerNorm → Dropout(0.2) → Linear(256, 2) on the updated `h_cls`.

Partial fine-tuning freezes the Wav2Vec 2.0 CNN feature encoder and its lower 8 transformer layers, and the RoBERTa embeddings and lower 8 layers. Only the upper layers adapt.

## Training

| setting | value |
| --- | --- |
| Split | stratified, participant-grouped 70/15/15 train/validation/test |
| Batch size | 4 |
| Epochs | up to 15, early stopping on validation F1 (patience 4) |
| Optimiser | AdamW, weight decay 0.01 |
| Learning rates | encoders `1e-5`, projections/fusion/classifier `1e-4` |
| Schedule | linear warmup (10%) and decay |
| Other | gradient clipping (max norm 1.0), fp16 mixed precision, seed 42 |
| Loss | cross-entropy |

## Evaluation

Predictions are made once per participant record with a fixed 0.5 threshold on the dementia probability. The best validation checkpoint is scored on the held-out test split with Accuracy, Precision, Recall, F1, ROC-AUC and the confusion matrix.
