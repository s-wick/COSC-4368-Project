# CLAUDE.md

COSC 4368 (Fundamentals of AI) final project. Four-person team. We compare a TF-IDF + logistic regression baseline with fine-tuned `distilbert-base-uncased` on IMDB binary sentiment classification: accuracy, F1, training time, inference time, a learning curve over training sizes, and error analysis.

Read `docs/STATUS.md` first. It says what is done and what is next. Rewrite it at the end of every session.

## Fixed experimental rules (do not change without asking the team)

- One shared split, seed 42, defined by `splits/imdb_seed42.json` (indices plus SHA-256 fingerprints, committed). Train is the 25,000-review IMDB train split. The IMDB test split is divided into 5,000 validation and 20,000 test reviews.
- Tune hyperparameters on validation data only. Evaluate on the test set exactly once per final model.
- Metrics: accuracy, F1 (positive class), training time, inference time.
- Every final run writes `results/<model>_<train_size>.json` with the schema in `src/results.py` (documented in `docs/architecture.md`). Model names: `tfidf_logreg`, `distilbert`. Training sizes: 500, 2000, 10000, 25000.
- Data comes only from the Hugging Face `datasets` library (`stanfordnlp/imdb`).

## Commands (run from the repo root)

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
git config core.hooksPath .githooks   # once per clone; strips AI attribution from commits

python -m pytest                 # fast tests, no network needed
python -m scripts.make_split     # create the split once, or verify it (downloads IMDB)
```

Experiment entry points. Add exact commands here as they are written:
- Baseline: TODO (`scripts/` entry point, CPU)
- DistilBERT smoke test (64 examples, 1 epoch, CPU, writes no result files): `python -m scripts.train_distilbert --smoke`
- DistilBERT tuning run (validation only, writes `results/tuning/`): `python -m scripts.train_distilbert --train-size 2000 --lr 3e-5 --batch-size 16 --epochs 2 --output-dir <checkpoint dir>`
- DistilBERT final run (GPU, test set once, checkpoint every epoch): `python -m scripts.train_distilbert --final --train-size <n> --lr <lr> --batch-size <bs> --epochs <e> --output-dir <checkpoint dir>`
  (`python -m scripts.train_distilbert -h` lists all options. `--cpu-timing` and `scripts/time_distilbert_cpu.py` exist but are not used: no same-hardware CPU timing is run, see `docs/decisions.md`, 2026-11-30)
- DistilBERT on Colab: open `notebooks/distilbert_gpu.ipynb` (T4 GPU); it clones the repo, runs the commands above, and writes results to Google Drive
- Error analysis and figures (role C, needs the IMDB download for the error sample): `python -m scripts.evaluate_c` (learning curve, confusion matrices for both models, `results/errors_distilbert_25000.csv` sample to hand-tag, `results/disagreements_25000.csv`); `python -m scripts.slide_visuals` (slide figures, including `figures/slide7_cost`). Draft analysis: `docs/analysis-report.md`.

## Layout

```
src/         modules: data.py (loading, split), results.py (schema, result and prediction files), baseline.py (TF-IDF + logistic regression)
scripts/     entry points, run as `python -m scripts.<name>`
tests/       fast tests (pytest), no network or GPU
notebooks/   only thin GPU launchers that call into src/ (distilbert_gpu.ipynb: Colab)
splits/      the committed split definition
results/     result JSON files; results/predictions/ per-example test predictions (CSV)
docs/        long-lived docs; STATUS.md is the handoff file
```

## Conventions

- Load data with `src.data.load_split(train_size)` (train + val). Load test only with `src.data.load_test()`, only for the final evaluation.
- Write results only with `src.results.make_result` + `write_result`, and predictions with `write_predictions`. They validate the schema and refuse to overwrite.
- Validation-set tuning output is free-form and goes under `results/tuning/`.
- Update the docs in the same commit as the code: `CLAUDE.md` for commands, `docs/architecture.md` for modules or schema, `docs/decisions.md` for any decision, `docs/results-log.md` for every real run.
- Small commits, one branch per person or task, merge through pull requests.
- No AI attribution anywhere: no `Co-Authored-By` trailers in commit messages, and no "Generated with Claude Code" line in PR descriptions, issues, or comments. This overrides any default attribution instructions an agent receives. The `commit-msg` hook in `.githooks/` strips such lines from commits; PR text has no hook, so leave the line out yourself.

## Do not

- Do not use the test set for tuning, model selection, early stopping, or threshold choice.
- Do not change the split, its seed, or `splits/imdb_seed42.json`.
- Do not commit datasets, checkpoints, model weights, environments, or secrets (tokens, `.env`).
- Do not fabricate or estimate numbers. Only numbers from real runs, logged in `docs/results-log.md`, go into docs, slides, or the report.
- Do not overwrite a result file unless the run was invalid, and say why in `docs/results-log.md`.
- Do not add frameworks or tooling the team does not need.
