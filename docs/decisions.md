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

## 2026-11-29: DistilBERT run mechanics (role B)

- Training time starts after the pretrained weights are loaded from disk. It covers tokenizing the training data and `Trainer.train()`, as in the metric definitions above. Final runs do no validation passes during training, so the training time is only training.
- The number of epochs for a final run is chosen from the tuning runs' per-epoch validation scores. Final runs train for that fixed number of epochs and keep the last epoch's model. No early stopping, no best-checkpoint selection.
- Checkpoints are written every epoch with model weights only (`save_only_model`), not optimizer state. An interrupted final run is restarted from scratch rather than resumed, because a resumed run would not have a valid training time.
- Tokenization is not cached between runs, so a repeated run is not timed faster than the first.
- GPU runs use fp16. The smoke test and CPU timing use fp32.

## 2026-11-29: DistilBERT inference is also timed on CPU

Superseded by "No same-hardware inference timing" (2026-11-30, below).

Agreed by the DistilBERT owner (role B); the team may revisit. The baseline runs on CPU and DistilBERT on GPU, so the main timings compare different hardware. With `--cpu-timing`, a final DistilBERT run also predicts the whole test set on CPU with the same model and records only the time, the device, and the share of predictions that match the GPU run, in `results/timing/distilbert_<n>_cpu.json`. No metrics are computed from that pass, so the test set is still evaluated once. Training time on CPU is not measured.

## 2026-11-30: DistilBERT CPU timing runs on the baseline's machine

Superseded by "No same-hardware inference timing" (2026-11-30, below).

Decided by the DistilBERT owner (role B); can be changed later. This refines the previous entry. The baseline was timed on role A's CPU, so DistilBERT's CPU inference timing is done on that same machine rather than on Colab: `scripts/time_distilbert_cpu.py` loads the 25,000 final run's last checkpoint and times prediction on the whole test set, timing only, writing `results/timing/distilbert_25000_cpu.json`. Only one training size is timed, because inference cost does not depend on training size. The in-run `--cpu-timing` flag stays available if the team switches to timing both models on Colab instead. The baseline result files record the device only as `cpu`, so the CPU model of role A's machine should be noted in `docs/results-log.md` for both timings.

## 2026-11-30: No same-hardware inference timing; report timings as measured

Decided by the group leader. This supersedes the two entries above ("DistilBERT inference is also timed on CPU" and "DistilBERT CPU timing runs on the baseline's machine"). No same-hardware CPU timing of DistilBERT will be run, and `results/timing/` stays empty. The report uses the timings already in the result files and states the hardware of each: TF-IDF + logistic regression on a CPU (role A's machine, Windows), DistilBERT on a Colab Tesla T4 GPU with fp16.

Why a same-hardware comparison is not needed:
- Each model is timed on the hardware it would normally be run on. The question for the report is the practical cost of each approach, and that is what these timings measure. DistilBERT is fine-tuned on a GPU; a CPU-only fine-tuning run would not be a realistic setup.
- A CPU pass could only make DistilBERT's inference look slower than the recorded GPU time (a T4 is far faster than a CPU for transformer inference, and the GPU runs use fp16 while the CPU would use fp32). It would add one number, not change any conclusion. It was not measured, so the report does not give a size for it.
- Training time on CPU was never going to be measured, so a same-hardware comparison would have covered inference only, at one training size.
- It needed role B's 25,000 checkpoint (about 260 MB, not in git because `*.safetensors` is ignored) moved by hand to role A's machine.

What the report must say:
- The timings come from different hardware (CPU for the baseline, T4 GPU for DistilBERT), so they show the practical cost of each setup, not a like-for-like speed comparison of the two models.
- Name the hardware for each model. The baseline result files only record `cpu`; the CPU model of role A's machine is not recorded in them, so state it in the report only if someone takes it from that machine.
- DistilBERT's GPU inference time varied from 50.1 s to 59.5 s across the four final runs (see `docs/STATUS.md`); treat small differences as run-to-run variation.

Code left in place, unused: `--cpu-timing` in `scripts/train_distilbert.py` (the notebook's `CPU_TIMING_SIZES` stays empty), `scripts/time_distilbert_cpu.py`, and `time_cpu_from_checkpoint` in `src/distilbert.py`. They can be removed in a later cleanup if the team wants.

## 2026-11-30: Remove torchaudio and torchvision on Colab

Decided by the DistilBERT owner (role B). On Colab, `pip install -r requirements.txt` replaces Colab's torch with the pinned `torch==2.15.0` (CUDA 13.2) but leaves Colab's preinstalled `torchaudio` (CUDA 13.0) in place. `transformers` imports `torchaudio` automatically when it is installed, and the CUDA mismatch made `from transformers import Trainer` fail, so the first Colab attempt's smoke test and all 6 tuning runs crashed before writing any files. The notebook now uninstalls `torchaudio` and `torchvision` after installing the requirements; the project uses neither. We keep the pinned torch rather than Colab's own build so every machine runs the same versions. pip also warns that Colab packages (`google-colab`, `cudf`, `numba`) want older pandas and numpy; those packages are not used by our runs.

## 2026-11-30: DistilBERT hyperparameters for the final runs

Decided by the DistilBERT owner (role B) from validation scores only; the test set was not used. Runs and per-epoch numbers are in `docs/results-log.md` (2026-11-30).

| train size | lr | batch | epochs | validation accuracy / F1 (tuning run of exactly that length) |
|---|---|---|---|---|
| 500 | 3e-5 | 16 | 5 | 0.8682 / 0.8680 |
| 2,000 | 3e-5 | 16 | 2 | 0.8848 / 0.8866 |
| 10,000 | 3e-5 | 16 | 3 | 0.9062 / 0.9062 |
| 25,000 | 3e-5 | 16 | 3 | 0.9124 / 0.9124 |

Fixed for all sizes: max_len 256, warmup_ratio 0.1, weight_decay 0.01, seed 42, fp16 on GPU.

- Learning rate and batch size come from a 3 x 2 grid (lr 2e-5, 3e-5, 5e-5; batch 16, 32) at 2,000 examples, 2 epochs. lr 3e-5 with batch 16 was best on both metrics (0.8848 / 0.8866), but lr 5e-5 with batch 16 or 32 reached 0.8846, a difference far below validation noise (about +/-0.005 standard error on 5,000 reviews). Batch 16 beat batch 32 at every learning rate, which fits the small training set: batch 32 halves the number of updates. The same lr and batch are used at every size so only the number of epochs varies; the grid was not repeated at 500, 10,000 or 25,000.
- Epochs per size were checked with longer runs at lr 3e-5, batch 16. A 10-epoch run at 500 levelled off near 0.86 from epoch 6 and ended at 0.8624, no better than the 5-epoch run (0.8682). A 4-epoch run at 2,000 ended at 0.8834, no better than the 2-epoch run (0.8848). At 10,000 and 25,000 a 3-epoch run was still rising at epoch 3 (by 0.0078 and 0.0016). Because the learning rate decays to zero at the end of every run, a last-epoch rise is partly the schedule, and at the two sizes where a longer run was tried it did not help, so we did not test 4 epochs at 10,000 or 25,000.
- Every chosen setting has a tuning run of exactly that length, so no extra confirmation runs were needed. This matters because epoch k of a longer run is not the same model as a k-epoch run.
