# Analysis draft: results and error analysis (report sections 5 and 6)

Draft for role C to edit. Every number comes from `results/*.json`, `results/predictions/*.csv` or `docs/results-log.md`. Numbers marked *derived* are differences, ratios or counts computed from those files, not separate runs. Items marked TODO are not done yet.

## 5. Results

### 5.1 Test performance and cost at 25,000 training examples

| | TF-IDF + LR | DistilBERT |
|---|---|---|
| Accuracy | 0.9070 | 0.9139 |
| F1 (positive class) | 0.9071 | 0.9143 |
| Training time | 35.0 s | 536.6 s |
| Inference time (20,000 reviews) | 15.2 s | 59.5 s |
| Hardware | CPU | Colab Tesla T4 GPU (fp16) |

Test set: 20,000 reviews, evaluated once per final model.

DistilBERT is 0.0069 higher in accuracy and 0.0072 higher in F1 (*derived*). Training took about 15 times longer and inference about 4 times longer (*derived*).

**Hardware caveat.** The baseline was timed on a CPU and DistilBERT on a Colab T4 GPU. No same-hardware comparison was run (`docs/decisions.md`, 2026-11-30), so the timings show the practical cost of each pipeline as measured, not a like-for-like speed comparison. The baseline result files record only `cpu`. DistilBERT's GPU inference time on the same 20,000 reviews varied from 50.1 s to 59.5 s across the four final runs, so differences of that size are run-to-run variation. Final training times include writing a checkpoint to Google Drive after every epoch.

### 5.2 Learning curve (`figures/learning_curve`)

| Training size | TF-IDF acc. | DistilBERT acc. | Gap (*derived*) | TF-IDF F1 | DistilBERT F1 |
|---|---|---|---|---|---|
| 500 | 0.8083 | 0.8709 | 0.0626 | 0.8060 | 0.8711 |
| 2,000 | 0.8595 | 0.8818 | 0.0224 | 0.8592 | 0.8839 |
| 10,000 | 0.8944 | 0.9044 | 0.0100 | 0.8935 | 0.9046 |
| 25,000 | 0.9070 | 0.9139 | 0.0070 | 0.9071 | 0.9143 |

DistilBERT is ahead at every size. The gap is largest with 500 examples and shrinks as training data grows: DistilBERT at 500 examples (0.8709) is above TF-IDF at 2,000 (0.8595) and about 0.036 below TF-IDF at 25,000 (0.9070) (*derived*). Both curves are still rising at 25,000. This is one seed and one split, so there are no run-to-run error bars; the binomial standard error of an accuracy near 0.91 on 20,000 reviews is about 0.002 (*derived*), so the 25,000 gap of 0.007 is small but larger than that.

### 5.3 Cost against gain (`figures/slide7_cost`)

Training time grows with data for both models (TF-IDF 0.5 s to 35.0 s, DistilBERT 27.3 s to 536.6 s, 500 to 25,000 examples). DistilBERT's training time is nearly flat from 500 to 2,000 examples (27.3 s, 28.6 s) because it trains for 5 epochs at 500 and 2 at 2,000. Inference time is nearly flat in training size for both models. Moving from the baseline to DistilBERT at 25,000 examples buys 0.007 accuracy for about 500 extra seconds of training and 44 extra seconds of inference on a GPU (*derived*). With 500 examples it buys 0.063 accuracy.

## 6. Error analysis

### 6.1 Confusion matrices at 25,000 (`figures/confusion_*_25000`)

| | True neg, pred pos | True pos, pred neg | Total errors |
|---|---|---|---|
| TF-IDF + LR | 942 | 919 | 1,861 (9.3%) |
| DistilBERT | 904 | 818 | 1,722 (8.6%) |

Neither model has a strong bias toward one class. DistilBERT's improvement is mostly fewer false negatives (919 to 818) and a few fewer false positives (942 to 904) (*derived*).

### 6.2 Where the models disagree (`results/disagreements_25000.csv`, `python -m scripts.evaluate_c`)

| | Reviews |
|---|---|
| Both right | 17,162 |
| TF-IDF right, DistilBERT wrong | 977 |
| DistilBERT right, TF-IDF wrong | 1,116 |
| Both wrong | 745 |

The models disagree on 2,093 of 20,000 reviews (10.5%) (*derived*). DistilBERT wins 1,116 of them and loses 977. An exact McNemar test on the 977 vs 1,116 split gives p = 0.0025 (two-sided binomial test, *derived*). Of the 1,861 TF-IDF errors, 745 (40%) are also DistilBERT errors, so many errors are shared. A shared error is a candidate for a label problem or genuinely ambiguous review. TODO: tag a sample of the 745 both-wrong reviews and a sample of each one-model-wrong group.

### 6.3 Review length (exploratory, test predictions only)

Reviews were split at about 190 words, the approximate equivalent of DistilBERT's 256-token input limit (0.75 words per token; an approximation, not an exact token count). 11,274 test reviews are at or below 190 words and 8,726 are above (*derived*).

| Error rate at 25,000 | ≤ 190 words | > 190 words |
|---|---|---|
| TF-IDF + LR | 9.3% | 9.4% |
| DistilBERT | 6.3% | 11.6% |

TF-IDF's error rate does not depend on length. DistilBERT's roughly doubles on reviews likely to be truncated, and on those it is worse than the baseline (11.6% vs 9.4%). This is consistent with DistilBERT not seeing the end of long reviews. It is a descriptive check, not a causal test: long reviews may also be harder for other reasons. This analysis only reads existing predictions and was not used to change any model or setting. See `figures/slide9_review_length` for the length distribution. TODO: confirm with the real tokenizer (role B's tokenizer, exact token counts) and, if the team wants, report it as a limitation (`max_len` 256 was fixed for all runs).

### 6.4 Hand-tagged error patterns

TF-IDF, 20 random errors from the 25,000 model (`results/errors_tfidf_logreg_25000_tagged.csv`, `figures/slide8_error_categories`): Summary 6, Mixed Sentiment 5, Sarcasm 4, Label Problem 2, Other 2, Negation 1. The sample is small, so these counts are indicative only (20 of 1,861 errors). Median length of the sampled reviews is 248 words. TODO: tag `results/errors_distilbert_25000.csv` (20 random DistilBERT errors, same seed and categories) and compare the category counts. Add two or three short quoted examples per category from the tagged files.

### 6.5 Most influential TF-IDF words

TODO: not computed yet. Take the largest positive and negative logistic regression coefficients from a baseline model fit on the training data (no test data needed).

## For section 7 (limitations), from `docs/STATUS.md` and `docs/decisions.md`

- One dataset, one seed, one split.
- Validation (5,000) and test (20,000) come from the same IMDB test split and share movies.
- 97 review texts appear in both train and test (IMDB duplicates, kept on purpose).
- Timings are on different hardware (CPU vs T4 GPU).
- DistilBERT learning rate and batch size were tuned only at 2,000 examples; the top three grid cells differed by at most 0.0002 validation accuracy. The baseline's best `C` and n-gram range sit at the grid edge at some sizes, with differences of about 0.002 validation accuracy.
- DistilBERT inputs are truncated at 256 tokens (see 6.3).
