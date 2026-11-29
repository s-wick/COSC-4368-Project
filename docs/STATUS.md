# Status

Last updated: 2026-11-29, end of the repository setup session.

## Done

- Repository structure, `CLAUDE.md`, `README.md`, `.gitignore`, `pyproject.toml` (pytest config), pinned `requirements.txt`.
- `src/data.py`: split logic (`make_split_indices`), creation and verification of the split file, `load_split(train_size)` for train and validation, `load_test()` for test.
- `src/results.py`: results schema, `compute_metrics`, `make_result`, `write_result` and `read_result`, `write_predictions` and `read_predictions`.
- `scripts/make_split.py`: creates or verifies the split and prints class counts.
- `splits/imdb_seed42.json`: created and committed. This is the team's split.
- Tests in `tests/` for the split and the results helpers.
- `.githooks/commit-msg`: strips `Co-Authored-By` and "Generated with Claude Code" lines from commit messages. Enable with `git config core.hooksPath .githooks`.
- Docs in `docs/`.

## Verified (on Windows, Python 3.13, CPU only)

- `pip install -r requirements.txt` in a fresh `.venv` installs cleanly, and `pip check` reports no conflicts.
- `python -m pytest`: 18 passed.
- `python -m scripts.make_split` created the split, and a second run verified it against the fingerprints. Class counts: train 12,500 / 12,500, validation 2,500 / 2,500, test 10,000 / 10,000, and every learning-curve subset (500, 2,000, 10,000, 25,000) is exactly balanced.
- Exact-text overlap between splits was measured. It comes from duplicate reviews in IMDB itself (see `docs/decisions.md`).

## Not verified yet

- No GPU has been used yet, and no model code exists.
- No one other than the author has reviewed `src/data.py` and `src/results.py` for train/test leakage.

## Next

1. Each teammate: clone, set up the environment and enable the git hook (commands in `CLAUDE.md`), run `python -m pytest` and `python -m scripts.make_split`. The script must print "Verified existing split".
2. Someone other than the author reviews `src/data.py` and `src/results.py` for leakage.
3. Role work, each on its own branch:
   - A (data and baseline): `scripts/` entry point for TF-IDF + logistic regression, validation tuning of `C` and n-gram range per training size, final test runs.
   - B (DistilBERT): training script with a CPU smoke-test mode (64 examples, 1 epoch), configurable output directory, checkpoint every epoch, a thin launcher notebook in `notebooks/`.
   - C (evaluation and error analysis): confusion matrices, misclassified examples, top TF-IDF features, learning-curve plot, all from `results/` and `results/predictions/`.
   - D (slides and report): start from `docs/report-outline.md`; use only numbers from `docs/results-log.md`.
4. Add each new command to `CLAUDE.md`.

## Known problems and open questions

- Validation and test share movies (see `docs/decisions.md`). Mention it in the report.
- IMDB has duplicate reviews across splits (97 texts shared by train and test). Kept on purpose; see `docs/decisions.md`.
- The training order alternates labels; any custom training loop must shuffle.
- DistilBERT hyperparameters beyond the starting point are not decided.
- The reason for choosing IMDB over SMS spam in `docs/decisions.md` needs confirmation by the team.
- On Windows, Hugging Face prints a symlink warning (caching still works) and a warning about unauthenticated requests. Both are harmless.
