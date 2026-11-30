# Status

Last updated: 2026-11-30, role A session helping role C: figures regenerated with DistilBERT, analysis draft added (`docs/analysis-report.md`). Branch `role-a-distilbert-figures`. Earlier the same day the group leader decided against a same-hardware CPU timing of DistilBERT (`docs/decisions.md`, 2026-11-30).

## Done

- Repository structure, `CLAUDE.md`, `README.md`, `.gitignore`, `pyproject.toml` (pytest config), pinned `requirements.txt`.
- `src/data.py`: split logic, creation and verification of the split file, `load_split(train_size)` for train and validation, `load_test()` for test.
- `src/results.py`: results schema, `compute_metrics`, `make_result`, `write_result` and `read_result`, `write_predictions` and `read_predictions`.
- `scripts/make_split.py`: creates or verifies the split and prints class counts.
- `splits/imdb_seed42.json`: created and committed. This is the team's split.
- Tests in `tests/` for the split and the results helpers.
- `.githooks/commit-msg`: strips `Co-Authored-By` and "Generated with Claude Code" lines from commit messages. Enable with `git config core.hooksPath .githooks`.
- Docs in `docs/`.
- `src/distilbert.py` + `scripts/train_distilbert.py`: DistilBERT tuning, final and smoke modes, checkpoint every epoch, optional CPU timing of test inference. Commands in `CLAUDE.md`, mechanics in `docs/decisions.md`.
- `tests/test_distilbert.py`: plumbing tests with training faked (tuning never loads test, final writes result + predictions once, bad argument combinations).
- `scripts/time_distilbert_cpu.py` (PR #10): CPU timing of a final DistilBERT checkpoint. Written, never run on a real checkpoint, and now unused (see `docs/decisions.md`, 2026-11-30).
- Colab fix (PR #11): the notebook removes Colab's `torchaudio`/`torchvision`, whose CUDA build clashed with the pinned torch.
- DistilBERT tuning, validation only, 11 runs on a Colab T4: files in `results/tuning/distilbert_tune_*.json`, logged in `docs/results-log.md`. Final settings in `docs/decisions.md` and in the notebook's `FINAL` cell: lr 3e-5, batch 16 at every size; epochs 5 / 2 / 3 / 3 for 500 / 2,000 / 10,000 / 25,000.
- DistilBERT final runs, test set once per size (Colab T4, commit 2a0bca5): `results/distilbert_<n>.json` and `results/predictions/distilbert_<n>.csv` for 500, 2,000, 10,000 and 25,000, logged in `docs/results-log.md`. Test accuracy 0.8709, 0.8818, 0.9044, 0.9139.

## Verified

- `python -m pytest`: 21 passed.
- Each baseline predictions file has 20,000 rows; `read_all_results()` reads all four result files; re-running `final` for an existing size refuses before loading the test set.
- Baseline test accuracy rises with training size (0.8083, 0.8595, 0.8944, 0.9070).

## Verified (role B, Windows, Python 3.12, CPU only)

- Fresh `.venv` on Python 3.12 (3.13 not installed): requirements install, `pip check` clean, `python -m pytest` 27 passed, `make_split` verified the split.
- `python -m scripts.train_distilbert --smoke` runs end to end on CPU (downloads the model, trains 64 examples for 1 epoch, scores 64 validation examples, saves a checkpoint). `predict()` and the CPU-timing path were exercised on 64 validation examples (not test); GPU-path and CPU-path predictions agreed. These were pipeline checks, not experiment runs, so they are not in `docs/results-log.md`.

## Verified (role B, DistilBERT runs)

- Each DistilBERT result file passes `read_result`, each prediction file has 20,000 rows, and accuracy recomputed from each CSV matches its result file.
- DistilBERT test accuracy rises with training size (0.8709, 0.8818, 0.9044, 0.9139).

## Not verified yet

- No one other than the author has reviewed `src/data.py` and `src/results.py` for train/test leakage.

## Next

1. Each teammate: clone, set up the environment and enable the git hook (commands in `CLAUDE.md`), run `python -m pytest` and `python -m scripts.make_split`. The script must print "Verified existing split".
2. Someone other than the author reviews `src/data.py` and `src/results.py` for leakage.
3. Role work, each on its own branch:
   - A (data and baseline): `scripts/` entry point for TF-IDF + logistic regression, validation tuning of `C` and n-gram range per training size, final test runs.
   - B (DistilBERT): script and Colab launcher (`notebooks/distilbert_gpu.ipynb`) merged (PR #8); the notebook clones `main`. Tuning and the 4 final runs are done and logged. The planned CPU timing of the 25,000 model was dropped (see `docs/decisions.md`, 2026-11-30). Role C can now use `results/predictions/distilbert_<n>.csv` for DistilBERT error analysis.
   - C (evaluation and error analysis): confusion matrices, misclassified examples, top TF-IDF features, learning-curve plot, all from `results/` and `results/predictions/`. Done in the `role-a-distilbert-figures` PR: learning curve with both models, DistilBERT confusion matrix, `figures/slide7_cost` (both models, hardware labeled), `results/disagreements_25000.csv`, `results/errors_distilbert_25000.csv` (20 untagged errors), and a draft of report sections 5 and 6 in `docs/analysis-report.md`. Still to do: hand-tag the DistilBERT sample (then extend slides 8 and 9 to DistilBERT), tag both-wrong reviews, top TF-IDF words, confirm the length finding with the real tokenizer.
   - D (slides and report): start from `docs/report-outline.md`; use only numbers from `docs/results-log.md`.
5. Add each new command to `CLAUDE.md`.

## Known problems and open questions

- Baseline grid edges: see `docs/decisions.md` ("Baseline grid not extended"). The best `C` at 10,000 and the best n-gram range at 10,000 and 25,000 are at the grid edge; the differences are about 0.002 validation accuracy.
- Baseline inference time is dominated by vectorizing the 20,000 test reviews. It stays near 9 to 15 s across sizes.
- Validation and test share movies (see `docs/decisions.md`). Mention it in the report.
- IMDB has duplicate reviews across splits (97 texts shared by train and test). Kept on purpose; see `docs/decisions.md`.
- The training order alternates labels; any custom training loop must shuffle.
- DistilBERT's learning rate and batch size were tuned only at 2,000; the top three grid cells were within 0.0002 validation accuracy, far below noise (see `docs/decisions.md`). Mention it in the report.
- DistilBERT tuning times include per-epoch validation passes; final-run training times do not, so do not compare them.
- DistilBERT final training times include writing a checkpoint to Google Drive after every epoch (tuning runs wrote checkpoints to Colab's local disk). The 25,000 final run (536.6 s) took longer than its tuning run (523.0 s) despite skipping validation; this may be the Drive writes, but it was not measured.
- DistilBERT GPU inference time on the same 20,000 reviews varied from 50.1 s to 59.5 s across the 4 final runs, though the model size is the same. Treat differences of that size as run-to-run variation.
- The baseline is timed on a CPU and DistilBERT on a Colab T4 GPU. No same-hardware comparison is run; the report states the hardware of each (see `docs/decisions.md`, 2026-11-30). The baseline result files only say `cpu`.
- `requirements.txt` was pinned on Python 3.13; it also installs cleanly on 3.12. Colab runs Python 3.13, where it was pinned.
- The reason for choosing IMDB over SMS spam in `docs/decisions.md` needs confirmation by the team.
- On Windows, Hugging Face prints a symlink warning (caching still works) and a warning about unauthenticated requests. Both are harmless.
