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


DistilBERT tuning runs (role B), 2026-11-30. Validation only, no test set. All on Colab (`cuda: Tesla T4`, Python 3.13, fp16), launched from `notebooks/distilbert_gpu.ipynb` at commit e074811 with Colab's `torchaudio` and `torchvision` uninstalled by hand (the step PR #11 later added to the notebook). Fixed for all runs: `distilbert-base-uncased`, max_len 256, warmup_ratio 0.1, weight_decay 0.01, seed 42. Train time includes tokenizing the training data and the per-epoch validation passes. Each run's learning rate decays linearly over the whole run, so epoch k of a longer run is not the same as a k-epoch run. Choices in `docs/decisions.md` (2026-11-30, DistilBERT hyperparameters).

## 2026-11-30: distilbert (tuning), train_size 2000, lr 2e-5, batch 16, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 2e-5 --batch-size 16 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 2e-5, batch_size 16, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8814, F1 0.8826
- Validation by epoch (accuracy / F1): 1: 0.8608 / 0.8516; 2: 0.8814 / 0.8826
- Train time: 44.0 s
- Result file: results/tuning/distilbert_tune_2000_lr2e-05_bs16_ep2_20261130T193811Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 2e-5, batch 32, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 2e-5 --batch-size 32 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 2e-5, batch_size 32, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8690, F1 0.8690
- Validation by epoch (accuracy / F1): 1: 0.8194 / 0.7923; 2: 0.8690 / 0.8690
- Train time: 42.1 s
- Result file: results/tuning/distilbert_tune_2000_lr2e-05_bs32_ep2_20261130T193921Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 3e-5, batch 16, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 3e-5 --batch-size 16 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8848, F1 0.8866
- Validation by epoch (accuracy / F1): 1: 0.8718 / 0.8685; 2: 0.8848 / 0.8866
- Train time: 49.9 s
- Result file: results/tuning/distilbert_tune_2000_lr3e-05_bs16_ep2_20261130T194029Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 3e-5, batch 32, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 3e-5 --batch-size 32 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 32, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8752, F1 0.8762
- Validation by epoch (accuracy / F1): 1: 0.8564 / 0.8482; 2: 0.8752 / 0.8762
- Train time: 46.6 s
- Result file: results/tuning/distilbert_tune_2000_lr3e-05_bs32_ep2_20261130T194142Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 5e-5, batch 16, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 5e-5 --batch-size 16 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 5e-5, batch_size 16, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8846, F1 0.8848
- Validation by epoch (accuracy / F1): 1: 0.8728 / 0.8678; 2: 0.8846 / 0.8848
- Train time: 45.0 s
- Result file: results/tuning/distilbert_tune_2000_lr5e-05_bs16_ep2_20261130T194254Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 5e-5, batch 32, 2 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 5e-5 --batch-size 32 --epochs 2 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 5e-5, batch_size 32, epochs 2; fixed as above
- Validation (last epoch): accuracy 0.8846, F1 0.8855
- Validation by epoch (accuracy / F1): 1: 0.8526 / 0.8400; 2: 0.8846 / 0.8855
- Train time: 47.0 s
- Result file: results/tuning/distilbert_tune_2000_lr5e-05_bs32_ep2_20261130T194406Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 500, lr 3e-5, batch 16, 5 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 500 --lr 3e-5 --batch-size 16 --epochs 5 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 5; fixed as above
- Validation (last epoch): accuracy 0.8682, F1 0.8680
- Validation by epoch (accuracy / F1): 1: 0.7132 / 0.7555; 2: 0.8052 / 0.7714; 3: 0.8042 / 0.7661; 4: 0.8486 / 0.8584; 5: 0.8682 / 0.8680
- Train time: 63.0 s
- Result file: results/tuning/distilbert_tune_500_lr3e-05_bs16_ep5_20261130T195230Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 2000, lr 3e-5, batch 16, 4 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 2000 --lr 3e-5 --batch-size 16 --epochs 4 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 4; fixed as above
- Validation (last epoch): accuracy 0.8834, F1 0.8809
- Validation by epoch (accuracy / F1): 1: 0.8560 / 0.8430; 2: 0.8786 / 0.8844; 3: 0.8796 / 0.8741; 4: 0.8834 / 0.8809
- Train time: 94.2 s
- Result file: results/tuning/distilbert_tune_2000_lr3e-05_bs16_ep4_20261130T195359Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 25000, lr 3e-5, batch 16, 3 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 25000 --lr 3e-5 --batch-size 16 --epochs 3 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 3; fixed as above
- Validation (last epoch): accuracy 0.9124, F1 0.9124
- Validation by epoch (accuracy / F1): 1: 0.9044 / 0.9045; 2: 0.9108 / 0.9109; 3: 0.9124 / 0.9124
- Train time: 523.0 s
- Result file: results/tuning/distilbert_tune_25000_lr3e-05_bs16_ep3_20261130T195557Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 500, lr 3e-5, batch 16, 10 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 500 --lr 3e-5 --batch-size 16 --epochs 10 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 10; fixed as above
- Validation (last epoch): accuracy 0.8624, F1 0.8591
- Validation by epoch (accuracy / F1): 1: 0.7002 / 0.7355; 2: 0.8184 / 0.8353; 3: 0.8588 / 0.8624; 4: 0.8166 / 0.8378; 5: 0.8382 / 0.8175; 6: 0.8590 / 0.8513; 7: 0.8614 / 0.8597; 8: 0.8606 / 0.8581; 9: 0.8618 / 0.8585; 10: 0.8624 / 0.8591
- Train time: 143.5 s
- Result file: results/tuning/distilbert_tune_500_lr3e-05_bs16_ep10_20261130T202143Z.json
- Notes: 

## 2026-11-30: distilbert (tuning), train_size 10000, lr 3e-5, batch 16, 3 epochs
- Who / branch / commit: role B / main (Colab) / e074811
- Command: `python -m scripts.train_distilbert --train-size 10000 --lr 3e-5 --batch-size 16 --epochs 3 --output-dir /content/checkpoints --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 3; fixed as above
- Validation (last epoch): accuracy 0.9062, F1 0.9062
- Validation by epoch (accuracy / F1): 1: 0.8926 / 0.8893; 2: 0.8984 / 0.8947; 3: 0.9062 / 0.9062
- Train time: 246.2 s
- Result file: results/tuning/distilbert_tune_10000_lr3e-05_bs16_ep3_20261130T202432Z.json
- Notes: 


DistilBERT final runs (role B), 2026-11-30. One run per size, test set evaluated once each, settings from `docs/decisions.md` (2026-11-30, DistilBERT hyperparameters for the final runs). Colab (`cuda: Tesla T4`, Python 3.13, fp16), launched from the Final runs cell of `notebooks/distilbert_gpu.ipynb` at commit 2a0bca5. Fixed for all runs: `distilbert-base-uncased`, max_len 256, warmup_ratio 0.1, weight_decay 0.01, seed 42. Train time covers tokenizing the training data and `Trainer.train()` with no validation passes; it includes saving a checkpoint to Google Drive after every epoch. Inference time is GPU prediction on the 20,000 test reviews, including tokenization. Checkpoints stay on Drive under `cosc4368_distilbert/checkpoints/`. Prediction CSVs: `results/predictions/distilbert_<n>.csv`.

## 2026-11-30: distilbert, train_size 500
- Who / branch / commit: role B / main (Colab) / 2a0bca5
- Command: `python -m scripts.train_distilbert --final --train-size 500 --lr 3e-5 --batch-size 16 --epochs 5 --output-dir <Drive checkpoints dir> --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 5; fixed as above
- Validation: accuracy 0.8682, F1 0.8680 (tuning run results/tuning/distilbert_tune_500_lr3e-05_bs16_ep5_20261130T195230Z.json)
- Test: accuracy 0.8709, F1 0.8711
- Train time: 27.34 s; inference time: 50.09 s for 20000 examples
- Result file: results/distilbert_500.json
- Notes: 

## 2026-11-30: distilbert, train_size 2000
- Who / branch / commit: role B / main (Colab) / 2a0bca5
- Command: `python -m scripts.train_distilbert --final --train-size 2000 --lr 3e-5 --batch-size 16 --epochs 2 --output-dir <Drive checkpoints dir> --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 2; fixed as above
- Validation: accuracy 0.8848, F1 0.8866 (tuning run results/tuning/distilbert_tune_2000_lr3e-05_bs16_ep2_20261130T194029Z.json)
- Test: accuracy 0.8818, F1 0.8839
- Train time: 28.65 s; inference time: 50.76 s for 20000 examples
- Result file: results/distilbert_2000.json
- Notes: 

## 2026-11-30: distilbert, train_size 10000
- Who / branch / commit: role B / main (Colab) / 2a0bca5
- Command: `python -m scripts.train_distilbert --final --train-size 10000 --lr 3e-5 --batch-size 16 --epochs 3 --output-dir <Drive checkpoints dir> --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 3; fixed as above
- Validation: accuracy 0.9062, F1 0.9062 (tuning run results/tuning/distilbert_tune_10000_lr3e-05_bs16_ep3_20261130T202432Z.json)
- Test: accuracy 0.9044, F1 0.9046
- Train time: 218.57 s; inference time: 57.99 s for 20000 examples
- Result file: results/distilbert_10000.json
- Notes: 

## 2026-11-30: distilbert, train_size 25000
- Who / branch / commit: role B / main (Colab) / 2a0bca5
- Command: `python -m scripts.train_distilbert --final --train-size 25000 --lr 3e-5 --batch-size 16 --epochs 3 --output-dir <Drive checkpoints dir> --results-dir <Drive results dir>`
- Device: cuda: Tesla T4
- Hyperparameters: lr 3e-5, batch_size 16, epochs 3; fixed as above
- Validation: accuracy 0.9124, F1 0.9124 (tuning run results/tuning/distilbert_tune_25000_lr3e-05_bs16_ep3_20261130T195557Z.json)
- Test: accuracy 0.9139, F1 0.9143
- Train time: 536.58 s; inference time: 59.50 s for 20000 examples
- Result file: results/distilbert_25000.json
- Notes: 
