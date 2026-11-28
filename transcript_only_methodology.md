# Transcript-only Methodology

## Data

- Corpus: DementiaBank Pitt Corpus, Cookie Theft picture description task.
- One sample per `.cha` transcript; labels come from the `Control` / `Dementia` folder.
- Dataset size: 552 transcripts (309 Dementia, 243 Control).

## Preprocessing

- Only lines beginning with `*PAR:` are retained; interviewer turns (`*INV:`) and dependent tiers (`%mor`, `%gra`, ...) are excluded.
- `clean_text` removes bracketed annotations (`[...]`), parenthesised material (`(...)`), `&-` filler/event markers, `+<` overlap markers, and the `\x15...\x15` media timestamps, then collapses whitespace.
- The cleaned utterances of each transcript are joined into a single document.

## Model and training

- Tokenizer and model: `distilbert-base-uncased` with a sequence-classification head (`num_labels=2`), trained with cross-entropy loss.
- Tokenization: truncation to a maximum of 512 tokens with padding and attention masks.
- Split: stratified 80/20 train/validation (`random_state=42`), giving 441 training and 111 validation transcripts.
- Hugging Face `Trainer`: learning rate `2e-5`, batch size 8, 8 epochs, weight decay `0.01`, warmup ratio `0.1`, evaluation and checkpointing each epoch, best model reloaded at the end.

## Evaluation

Accuracy, Precision, Recall, and F1 (binary, Dementia as the positive class) on the validation split.

## Notes

The split is made per transcript. The Pitt Corpus contains repeat visits for some participants (e.g. `001-0`, `001-2`), so the same speaker can appear in both training and validation. A participant-grouped split (grouping on the ID before the hyphen) is the stricter alternative for future experiments.
