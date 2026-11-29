# Status

Last updated: 2026-11-29, end of the role A (baseline) session, branch `role-a-baseline` (not merged yet).

## Done

- Repository structure, `CLAUDE.md`, `README.md`, `.gitignore`, `pyproject.toml` (pytest config), pinned `requirements.txt`.
- `src/data.py`: split logic, creation and verification of the split file, `load_split(train_size)` for train and validation, `load_test()` for test.
- `src/results.py`: results schema, `compute_metrics`, `make_result`, `write_result` and `read_result`, `write_predictions` and `read_predictions`.
- `scripts/make_split.py`, `splits/imdb_seed42.json` (the team's split), tests, `.githooks/commit-msg`, docs.
- Baseline (role A), on branch `role-a-baseline`: `src/baseline.py`, `scripts/baseline.py` (`tune` and `final`), `tests/test_baseline.py` (21 tests pass in total).
- Baseline runs for all four sizes (500, 2000, 10000, 25000): tuning files in `results/tuning/`, results in `results/tfidf_logreg_<n>.json`, predictions in `results/predictions/tfidf_logreg_<n>.csv`. Numbers are in `docs/results-log.md`.

## Verified

- `python -m pytest`: 21 passed.
- Each baseline predictions file has 20,000 rows; `read_all_results()` reads all four result files; re-running `final` for an existing size refuses before loading the test set.
- Baseline test accuracy rises with training size (0.8083, 0.8595, 0.8944, 0.9070).

## Not verified yet

- No GPU has been used yet, and no DistilBERT code exists.
- No one other than the author has reviewed `src/data.py`, `src/results.py` and the baseline code for train/test leakage.
- Baseline timings are one run each on one Windows CPU. The `git_commit` field in the four result files is `bbd37b2` (the commit before the baseline code), because the runs were made before the code was committed. See the note in `docs/results-log.md`.

## Next

1. Review and merge `role-a-baseline` (code, tuning files, results, docs).
2. Each teammate: clone, set up the environment and enable the git hook (commands in `CLAUDE.md`), run `python -m pytest` and `python -m scripts.make_split`.
3. Someone other than the author reviews `src/data.py`, `src/results.py` and `src/baseline.py` for leakage.
4. Role work, each on its own branch:
   - B (DistilBERT): training script with a CPU smoke-test mode (64 examples, 1 epoch), configurable output directory, checkpoint every epoch, a thin launcher notebook in `notebooks/`.
   - C (evaluation and error analysis): confusion matrices, misclassified examples, top TF-IDF features, learning-curve plot, all from `results/` and `results/predictions/`. For top features, refit with `src.baseline.fit_eval` using the hyperparameters in `results/tfidf_logreg_<n>.json`; it returns the fitted vectorizer and classifier. Do not save models to git.
   - D (slides and report): start from `docs/report-outline.md`; use only numbers from `docs/results-log.md`.
5. Add each new command to `CLAUDE.md`.

## Known problems and open questions

- Baseline grid edges: see `docs/decisions.md` ("Baseline grid not extended"). The best `C` at 10,000 and the best n-gram range at 10,000 and 25,000 are at the grid edge; the differences are about 0.002 validation accuracy.
- Baseline inference time is dominated by vectorizing the 20,000 test reviews. It stays near 9 to 15 s across sizes.
- Validation and test share movies (see `docs/decisions.md`). Mention it in the report.
- IMDB has duplicate reviews across splits (97 texts shared by train and test). Kept on purpose; see `docs/decisions.md`.
- The training order alternates labels; any custom training loop must shuffle.
- DistilBERT hyperparameters beyond the starting point are not decided.
- The reason for choosing IMDB over SMS spam in `docs/decisions.md` needs confirmation by the team.
- On Windows, Hugging Face prints a symlink warning (caching still works) and a warning about unauthenticated requests. Both are harmless.
