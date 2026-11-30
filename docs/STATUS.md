# Status

Last updated: 2026-11-29, after the DistilBERT script session (role B, branch `grace/yogert`).

## Done

- Repository structure, `CLAUDE.md`, `README.md`, `.gitignore`, `pyproject.toml` (pytest config), pinned `requirements.txt`.
- `src/data.py`: split logic (`make_split_indices`), creation and verification of the split file, `load_split(train_size)` for train and validation, `load_test()` for test.
- `src/results.py`: results schema, `compute_metrics`, `make_result`, `write_result` and `read_result`, `write_predictions` and `read_predictions`.
- `scripts/make_split.py`: creates or verifies the split and prints class counts.
- `splits/imdb_seed42.json`: created and committed. This is the team's split.
- Tests in `tests/` for the split and the results helpers.
- `.githooks/commit-msg`: strips `Co-Authored-By` and "Generated with Claude Code" lines from commit messages. Enable with `git config core.hooksPath .githooks`.
- Docs in `docs/`.
- `src/distilbert.py` + `scripts/train_distilbert.py`: DistilBERT tuning, final and smoke modes, checkpoint every epoch, optional CPU timing of test inference. Commands in `CLAUDE.md`, mechanics in `docs/decisions.md`.
- `tests/test_distilbert.py`: plumbing tests with training faked (tuning never loads test, final writes result + predictions once, bad argument combinations).

## Verified (on Windows, Python 3.13, CPU only)

- `pip install -r requirements.txt` in a fresh `.venv` installs cleanly, and `pip check` reports no conflicts.
- `python -m pytest`: 18 passed.
- `python -m scripts.make_split` created the split, and a second run verified it against the fingerprints. Class counts: train 12,500 / 12,500, validation 2,500 / 2,500, test 10,000 / 10,000, and every learning-curve subset (500, 2,000, 10,000, 25,000) is exactly balanced.
- Exact-text overlap between splits was measured. It comes from duplicate reviews in IMDB itself (see `docs/decisions.md`).

## Verified (role B, Windows, Python 3.12, CPU only)

- Fresh `.venv` on Python 3.12 (3.13 not installed): requirements install, `pip check` clean, `python -m pytest` 27 passed, `make_split` verified the split.
- `python -m scripts.train_distilbert --smoke` runs end to end on CPU (downloads the model, trains 64 examples for 1 epoch, scores 64 validation examples, saves a checkpoint). `predict()` and the CPU-timing path were exercised on 64 validation examples (not test); GPU-path and CPU-path predictions agreed. These were pipeline checks, not experiment runs, so they are not in `docs/results-log.md`.

## Not verified yet

- No GPU has been used yet. The DistilBERT script has not run on CUDA (fp16 path), and no tuning or final run exists.
- `--final` has only been tested with faked training and prediction.
- No one other than the author has reviewed `src/data.py` and `src/results.py` for train/test leakage.

## Next

1. Each teammate: clone, set up the environment and enable the git hook (commands in `CLAUDE.md`), run `python -m pytest` and `python -m scripts.make_split`. The script must print "Verified existing split".
2. Someone other than the author reviews `src/data.py` and `src/results.py` for leakage.
3. Role work, each on its own branch:
   - A (data and baseline): `scripts/` entry point for TF-IDF + logistic regression, validation tuning of `C` and n-gram range per training size, final test runs.
   - B (DistilBERT): script and Colab launcher (`notebooks/distilbert_gpu.ipynb`) done; the notebook has not been run on Colab yet. Next: push the branch (Colab clones it), run the notebook on a T4, validation tuning (lr {2e-5, 3e-5, 5e-5} x batch {16, 32}, warmup 0.1, mainly at 2,000, checked at 25,000; check whether 500/2,000 need more epochs), record choices in `docs/decisions.md`, then the 4 final runs with `--cpu-timing`.
   - C (evaluation and error analysis): confusion matrices, misclassified examples, top TF-IDF features, learning-curve plot, all from `results/` and `results/predictions/`.
   - D (slides and report): start from `docs/report-outline.md`; use only numbers from `docs/results-log.md`.
4. Add each new command to `CLAUDE.md`.

## Known problems and open questions

- Validation and test share movies (see `docs/decisions.md`). Mention it in the report.
- IMDB has duplicate reviews across splits (97 texts shared by train and test). Kept on purpose; see `docs/decisions.md`.
- The training order alternates labels; any custom training loop must shuffle.
- DistilBERT hyperparameters beyond the starting point are not decided (tuning not run yet).
- CPU timing on Colab is not the same machine as the baseline's CPU timing. Roles A and B must agree where both are timed for a same-hardware comparison.
- `requirements.txt` was pinned on Python 3.13; it also installs cleanly on 3.12. Colab's Python version still needs a check.
- The reason for choosing IMDB over SMS spam in `docs/decisions.md` needs confirmation by the team.
- On Windows, Hugging Face prints a symlink warning (caching still works) and a warning about unauthenticated requests. Both are harmless.
