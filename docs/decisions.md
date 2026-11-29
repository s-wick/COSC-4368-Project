# Decisions

Newest last. Each entry: date, decision, reason.

## 2026-11-29: IMDB sentiment instead of SMS spam

Decided by the team during planning. The recorded reasons below are the setup session's summary; the team should confirm or correct them. IMDB is a standard, class-balanced benchmark with 50,000 labeled reviews, large enough for a learning curve up to 25,000 training examples. Reviews are long and contain negation and sarcasm, which gives the transformer's context modeling room to matter and gives the error analysis material.

## 2026-11-29: Validation comes from the IMDB test split

IMDB ships as 25,000 train and 25,000 test reviews. The learning curve needs 25,000 training examples, so validation (5,000, stratified) is taken from the original test split and the remaining 20,000 are the test set. Trade-off: IMDB's train and test halves cover different movies, but our validation and test sets share movies, so validation scores may track test scores slightly more closely than with a train-side validation set. Training data stays disjoint from both. The report should mention this.

## 2026-11-29: The split is stored as indices plus fingerprints

`splits/imdb_seed42.json` holds indices into the Hugging Face dataset and a SHA-256 fingerprint of each split. It is small enough to commit, so everyone uses identical data without committing the data itself, and a change in the upstream dataset is caught on load. The split is generated with NumPy's `default_rng(42)`, not with `datasets` shuffling, so it does not depend on library internals.

## 2026-11-29: Nested, class-balanced training subsets

The fixed training order interleaves the two classes, so `train[:n]` is exactly balanced and the smaller training sets are subsets of the larger ones. This removes class imbalance and subset choice as sources of noise in the learning curve. Training code must shuffle, because the order alternates labels.

## 2026-11-29: Test set behind a separate function

`load_split()` returns only train and validation. The test set needs an explicit `load_test()` call, which makes accidental tuning on test less likely.

## 2026-11-29: One result file per final model, no silent overwrites

`results/<model>_<train_size>.json` holds only final test evaluations, written through `src/results.py`, which validates the schema and refuses to overwrite. Validation tuning output goes under `results/tuning/`. Per-example test predictions are saved as CSV so error analysis does not need to re-run models or touch the test set again.

## 2026-11-29: Keep IMDB's duplicate reviews

The split is disjoint by index, but IMDB itself contains repeated review texts. Measured on our split (exact text match): 97 distinct texts appear in both train and test, 26 in both train and validation, and 60 in both validation and test. There are also repeats inside each split (96 extra copies in train, 8 in validation, 131 in test). These come from the dataset, not from the split code. We keep them so our numbers stay comparable with other work on IMDB. The overlap is under 0.5% of the test set. The report should mention it, and the error analysis can check whether any misclassified reviews are duplicates.

## 2026-11-29: Metric and timing definitions

F1 is the F1 score of the positive class (label 1). Training time is wall-clock time to fit the final model, including feature extraction or tokenization of the training data. Inference time is wall-clock time to predict the whole test set, including vectorization or tokenization. Hardware is recorded with each result.

## 2026-11-29: Baseline configuration and selection rule

TF-IDF + logistic regression, tuned separately at each training size on validation only. Grid: `C` in {0.01, 0.1, 1, 10, 100} x `ngram_range` in {(1,1), (1,2), (1,3)}, as proposed in `docs/experiment-plan.md`. Selection: highest validation accuracy; a tie goes to the earlier grid entry (smaller n-gram range, then smaller `C`). Fixed, not tuned: `min_df=2` (bounds the trigram vocabulary), `sublinear_tf=True`, `max_iter=1000`; everything else is the scikit-learn default (lowercasing, default tokenizer, no stop-word removal). Tuning fits the vectorizer on the training subset only. The reported training time is a separate fresh fit with the chosen settings, so it does not include tuning time.

## 2026-11-29: Baseline grid not extended

At train size 10,000 the best `C` (100) is the top of the grid, and at 10,000 and 25,000 the best n-gram range (1,3) is the top. We did not extend the grid: neighbouring cells differ by at most about 0.002 validation accuracy (about 10 of 5,000 reviews), and at 25,000 `C=10` and `C=100` tie. The grids are in `results/tuning/`.

