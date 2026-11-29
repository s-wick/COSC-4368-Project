# Results log

One entry per real run, newest last. Only measured numbers go here. Format:

```
## YYYY-MM-DD: <model>, train_size <n>
- Who / branch / commit:
- Command:
- Device:
- Hyperparameters:
- Validation: accuracy ..., F1 ...   (for tuning runs)
- Test: accuracy ..., F1 ...         (final runs only)
- Train time: ... s; inference time: ... s for ... examples
- Result file: results/<model>_<n>.json
- Notes:
```


Baseline runs (role A), 2026-11-29. Branch `role-a-baseline`. The result files record `git_commit` bbd37b2, the commit before the baseline code existed, because the runs were made before the code was committed; the code that produced them is `src/baseline.py` and `scripts/baseline.py` in this branch. All on CPU (Windows, Python 3.13), one run per size, machine otherwise idle. Tuning files: `results/tuning/tfidf_logreg_<n>.json` (full validation grid).

## 2026-11-29: tfidf_logreg, train_size 500
- Who / branch / commit: role A / role-a-baseline / see note above
- Command: `python -m scripts.baseline tune --train-size 500`, then `python -m scripts.baseline final --train-size 500`
- Device: cpu
- Hyperparameters: C=10, ngram_range (1, 2); fixed min_df=2, sublinear_tf=True, max_iter=1000
- Validation: accuracy 0.8100, F1 0.8072
- Test: accuracy 0.8083, F1 0.8060
- Train time: 0.49 s; inference time: 9.84 s for 20000 examples
- Result file: results/tfidf_logreg_500.json
- Notes: 

## 2026-11-29: tfidf_logreg, train_size 2000
- Who / branch / commit: role A / role-a-baseline / see note above
- Command: `python -m scripts.baseline tune --train-size 2000`, then `python -m scripts.baseline final --train-size 2000`
- Device: cpu
- Hyperparameters: C=10, ngram_range (1, 2); fixed min_df=2, sublinear_tf=True, max_iter=1000
- Validation: accuracy 0.8572, F1 0.8570
- Test: accuracy 0.8595, F1 0.8592
- Train time: 1.46 s; inference time: 8.73 s for 20000 examples
- Result file: results/tfidf_logreg_2000.json
- Notes: 

## 2026-11-29: tfidf_logreg, train_size 10000
- Who / branch / commit: role A / role-a-baseline / see note above
- Command: `python -m scripts.baseline tune --train-size 10000`, then `python -m scripts.baseline final --train-size 10000`
- Device: cpu
- Hyperparameters: C=100, ngram_range (1, 3); fixed min_df=2, sublinear_tf=True, max_iter=1000
- Validation: accuracy 0.8970, F1 0.8962
- Test: accuracy 0.8944, F1 0.8935
- Train time: 12.16 s; inference time: 14.36 s for 20000 examples
- Result file: results/tfidf_logreg_10000.json
- Notes: Best C is the top of the grid; neighbouring cells within 0.002 validation accuracy (see decisions.md).

## 2026-11-29: tfidf_logreg, train_size 25000
- Who / branch / commit: role A / role-a-baseline / see note above
- Command: `python -m scripts.baseline tune --train-size 25000`, then `python -m scripts.baseline final --train-size 25000`
- Device: cpu
- Hyperparameters: C=10, ngram_range (1, 3); fixed min_df=2, sublinear_tf=True, max_iter=1000
- Validation: accuracy 0.9064, F1 0.9068
- Test: accuracy 0.9070, F1 0.9071
- Train time: 35.02 s; inference time: 15.15 s for 20000 examples
- Result file: results/tfidf_logreg_25000.json
- Notes: C=10 and C=100 tie on validation accuracy; the tie rule picked C=10.
