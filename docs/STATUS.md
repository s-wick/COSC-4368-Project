# Status

Last updated: 2026-11-29, end of the repository setup session.

## Done

- Repository structure, `CLAUDE.md`, `README.md`, `.gitignore`, `pyproject.toml` (pytest config), pinned `requirements.txt`.
- `src/data.py`: split logic (`make_split_indices`), creation and verification of `splits/imdb_seed42.json`, `load_split(train_size)` for train and validation, `load_test()` for test.
- `src/results.py`: results schema, `compute_metrics`, `make_result`, `write_result` and `read_result`, `write_predictions` and `read_predictions`.
- `scripts/make_split.py`: creates or verifies the split and prints class counts.
- Tests in `tests/` for the split and the results helpers.
- Docs in `docs/`.

## Verified

- The split-logic tests in `tests/test_split.py` pass. They were run directly with Python (pytest was not installed), plus a check at IMDB scale: 25,000 / 5,000 / 20,000 with validation and test disjoint.
- The results helpers were exercised by hand: write, read, refused overwrite, schema rejection of bad values, and the prediction CSV round trip.

## Not verified yet

- `requirements.txt` has not been installed; the pinned versions have not been tested together.
- `python -m pytest` has not been run.
- `compute_metrics` (needs scikit-learn) has not been run.
- `python -m scripts.make_split` has not been run, so `splits/imdb_seed42.json` does not exist yet. Network access to Hugging Face was confirmed.
- No fresh-eyes review of the split and evaluation code yet.

## Next

1. One person: install requirements, run `python -m pytest`, run `python -m scripts.make_split`, and commit `splits/imdb_seed42.json`. Everyone else then runs `python -m scripts.make_split` to verify they get identical data.
2. Have someone other than the author review `src/data.py` and `src/results.py` for train/test leakage.
3. Role work, each on its own branch:
   - A (data and baseline): `scripts/` entry point for TF-IDF + logistic regression, validation tuning of `C` and n-gram range per training size, final test runs.
   - B (DistilBERT): training script with a CPU smoke-test mode (64 examples, 1 epoch), configurable output directory, checkpoint every epoch, a thin launcher notebook in `notebooks/`.
   - C (evaluation and error analysis): confusion matrices, misclassified examples, top TF-IDF features, learning-curve plot, all from `results/` and `results/predictions/`.
   - D (slides and report): start from `docs/report-outline.md`; use only numbers from `docs/results-log.md`.
4. Add each new command to `CLAUDE.md`.

## Known problems and open questions

- Validation and test share movies (see `docs/decisions.md`). Mention it in the report.
- The training order alternates labels; any custom training loop must shuffle.
- DistilBERT hyperparameters beyond the starting point are not decided.
- The reason for choosing IMDB over SMS spam in `docs/decisions.md` needs confirmation by the team.
- The course AI-use policy is unknown; check the syllabus (`docs/ai-usage.md`).
