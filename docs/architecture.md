# Architecture

## Modules

| Path | Purpose |
|------|---------|
| `src/data.py` | Loads IMDB from Hugging Face, creates and verifies the shared split, returns train/val (`load_split`) and test (`load_test`) as `datasets.Dataset` objects with columns `text` and `label` (0 = negative, 1 = positive). |
| `src/results.py` | Results schema, `compute_metrics`, writing and reading result JSON files and per-example prediction CSVs. |
| `src/baseline.py` | TF-IDF + logistic regression: `tune` (grid on validation), `fit_eval` (timed final fit and test prediction), `hyperparameters`. Works on plain lists of texts and labels; never loads data itself. `fit_eval` also returns the fitted vectorizer and classifier (for top-coefficient analysis). |
| `scripts/baseline.py` | `tune` and `final` commands for the baseline. `tune` writes `results/tuning/tfidf_logreg_<n>.json` (all grid rows plus best). `final` takes its hyperparameters from that file and writes the result and prediction files. |
| `scripts/make_split.py` | Creates `splits/imdb_seed42.json` once, or verifies it, and prints class counts. |
| `src/distilbert.py` | Fine-tunes `distilbert-base-uncased` with the Hugging Face `Trainer`. `Config` holds the hyperparameters and mode (tuning, `final`, `smoke`); `run(cfg)` does one run. Tuning writes `results/tuning/distilbert_<run>.json` (validation metrics per epoch); final writes the result file and prediction CSV through `src/results.py`, and with `cpu_timing` also `results/timing/distilbert_<n>_cpu.json`. `time_cpu_from_checkpoint` writes the same timing file later, on another machine, from a final run's saved checkpoint. Both CPU-timing paths are unused (see `docs/decisions.md`, 2026-11-30). |
| `scripts/train_distilbert.py` | Command line for `src/distilbert.py`. |
| `scripts/time_distilbert_cpu.py` | Times DistilBERT test inference on the current machine's CPU from a final checkpoint (timing only, no metrics). Not used: no same-hardware timing is run (see `docs/decisions.md`, 2026-11-30). |
| `notebooks/distilbert_gpu.ipynb` | Colab launcher: clones the repo, installs, checks the split, runs smoke, tuning and final runs through `scripts/train_distilbert.py`, results and final checkpoints on Google Drive. No model logic. |
| `tests/` | Fast tests for the split logic, the results helpers, and the DistilBERT plumbing (training and prediction faked). No network or GPU. |

Planned (not written yet): a baseline training script and an error-analysis script or notebook.

## Data flow

```
Hugging Face stanfordnlp/imdb (train 25,000, test 25,000)
        |  indices from splits/imdb_seed42.json, fingerprints checked
        v
train 25,000 (fixed, class-interleaved order)   val 5,000   test 20,000
        |  load_split(train_size) -> train[:n], val     load_test() -> test
        v
tune on val  ->  final model  ->  one evaluation on test
        |
        v
results/<model>_<train_size>.json   results/predictions/<model>_<train_size>.csv
        |
        v
tables, learning curve, confusion matrices, error analysis
```

## The split

- `train_idx` is a permutation of the original IMDB train split. Each class is shuffled separately and the two are interleaved, so `train[:n]` is exactly balanced for every even `n` and the learning-curve subsets are nested (the 500 examples are inside the 2,000, and so on). The order alternates labels, so training code must shuffle (the Hugging Face `Trainer` does; logistic regression does not care about order).
- `val_idx` takes 2,500 reviews of each class from the original IMDB test split. `test_idx` is the remaining 20,000.
- `sha256` holds a fingerprint of each split's ordered `(label, text)` pairs. Every load recomputes and checks them.

## Results schema (`schema_version` 1)

One file per final test evaluation: `results/<model>_<train_size>.json`.

| Field | Type | Meaning |
|-------|------|---------|
| `schema_version` | int | 1 |
| `model` | str | `tfidf_logreg` or `distilbert` |
| `train_size` | int | number of training examples (500, 2000, 10000, 25000) |
| `accuracy` | float | test accuracy, in [0, 1] |
| `f1` | float | test F1 of the positive class, in [0, 1] |
| `train_time_sec` | float | wall-clock time to fit the final model, including feature extraction or tokenization of the training data |
| `inference_time_sec` | float | wall-clock time to predict the whole test set, including vectorization or tokenization |
| `n_eval` | int | number of test examples evaluated |
| `hyperparameters` | dict | final hyperparameters (for example `C`, `ngram_range`, or learning rate, epochs, `max_len`) |
| `device` | str | hardware used, for example `cpu` or `cuda: Tesla T4` |
| `seed` | int | 42 |
| `created_at` | str | UTC timestamp, ISO 8601 |
| `git_commit` | str or null | short commit hash of the code that produced it |
| `notes` | str | optional free text |

Prediction CSV columns: `test_idx` (position in `load_test()`), `label`, `pred`, `score` (probability or score for the positive class).

`write_result` and `write_predictions` refuse to overwrite an existing file unless `overwrite=True`.
