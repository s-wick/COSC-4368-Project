# Experiment plan

## Research question

On IMDB binary sentiment classification, does a fine-tuned DistilBERT beat a TF-IDF + logistic regression baseline, by how much, and at what cost in training and inference time? How does the gap change as the training set grows?

## Data

- IMDB (`stanfordnlp/imdb`) from Hugging Face `datasets` only.
- Fixed split (see `docs/architecture.md` and `docs/decisions.md`): train 25,000, validation 5,000, test 20,000, all class-balanced. Seed 42.
- Training sizes for the learning curve: 500, 2,000, 10,000, 25,000 (nested, balanced prefixes of the fixed training order).

## Models

**A. TF-IDF + logistic regression (CPU).**
Tune the regularization strength `C` and the n-gram range on validation. Proposed grid, for the baseline owner to confirm: `C` in {0.01, 0.1, 1, 10, 100}, n-gram range in {(1,1), (1,2), (1,3)}. Tune separately at each training size, since the best `C` depends on the amount of data.

**B. Fine-tuned `distilbert-base-uncased` (GPU).**
Starting point: `max_len` 256, fp16, 2 epochs. Learning rate, batch size, and warmup are open (to be chosen on validation by the DistilBERT owner and recorded in `docs/decisions.md`). Checkpoint after every epoch to a configurable output directory. The script must also run a CPU smoke test (64 training examples, 1 epoch).

## Runs

| Model | Train sizes | Final test evaluations |
|-------|-------------|------------------------|
| `tfidf_logreg` | 500, 2000, 10000, 25000 | 4 |
| `distilbert` | 500, 2000, 10000, 25000 | 4 |

Each final evaluation writes `results/<model>_<train_size>.json` and `results/predictions/<model>_<train_size>.csv`, and gets an entry in `docs/results-log.md`.

## Rules

- Tune on validation only. Evaluate each final model on the test set exactly once.
- Metrics: accuracy, F1 (positive class), training time, inference time.
- Record the hardware (`device`) with every timing. The baseline runs on CPU and DistilBERT on GPU, so timings are reported as measured on that hardware and the report must say so. No same-hardware comparison is run (see `docs/decisions.md`, 2026-11-30).
- No numbers in docs, slides, or the report unless they come from a logged run.

## Error analysis (on the 25,000-example models unless the team decides otherwise)

- Confusion matrix per model.
- About 20 misclassified test reviews per model, with notes on patterns: negation, sarcasm, review length, mixed sentiment.
- Most influential TF-IDF features per class (largest positive and negative logistic regression coefficients).
- Reviews one model gets right and the other gets wrong.

## Open questions

- DistilBERT hyperparameters beyond the starting point, and whether small training sizes need more epochs.
- ~~Whether DistilBERT timing should also be measured on CPU for a same-hardware comparison.~~ No. Timings are reported as measured, with each model's hardware named (see `docs/decisions.md`, 2026-11-30).
