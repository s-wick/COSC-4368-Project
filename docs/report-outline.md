# Report outline (4-5 pages)

The professor asked for a clear explanation of the problem, the approach, and the results. Structure: identify a problem, apply existing methods, document results and observations. Page budgets are rough.

## 1. Introduction (about 0.5 page)
- Sentiment classification of movie reviews; why it is a useful test case.
- Research question: does a fine-tuned transformer beat a strong classical baseline, by how much, and at what cost? How does the gap depend on training-set size?
- Summary of findings (written last, from logged results only).

## 2. Related work (about 0.5 page)
Papers to review and cite:
- Maas et al., 2011, "Learning Word Vectors for Sentiment Analysis" (introduces the IMDB dataset).
- Wang and Manning, 2012, "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification" (strong n-gram baselines).
- Vaswani et al., 2017, "Attention Is All You Need" (transformers).
- Devlin et al., 2019, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding".
- Sanh et al., 2019, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter".

## 3. Data and setup (about 0.5 page)
- IMDB, the fixed split (25,000 / 5,000 / 20,000, seed 42), why validation comes from the original test split and its trade-off.
- Nested, balanced learning-curve subsets.
- Metrics and the timing definitions; hardware for each model.

## 4. Methods (about 1 page)
- TF-IDF + logistic regression: features, n-grams, L2 regularization, tuning grid and selection on validation. Course link: logistic regression, regularization, generalization.
- DistilBERT: pre-training and distillation in brief, attention, fine-tuning with a classification head, hyperparameters. Course link: neural networks, attention and transformers, fine-tuning.
- Evaluation protocol: tune on validation, test once.

## 5. Results (about 1-1.5 pages)
- Table: accuracy, F1, training time, inference time for both models at 25,000 examples.
- Figure: learning curve (test accuracy or F1 against training size, both models).
- Table or figure: time cost against accuracy gain.

## 6. Error analysis (about 0.5-1 page)
- Confusion matrices.
- Patterns in misclassified reviews (negation, sarcasm, length, mixed sentiment), with short quoted examples.
- Most influential TF-IDF words per class.
- Where the models disagree.

## 7. Discussion and limitations (about 0.5 page)
- Interpreting the gap and its cost.
- Limitations: one dataset, one seed, validation and test share movies, timings on different hardware, limited DistilBERT tuning.

## 8. Conclusion (a few sentences)

## References

## Appendix or statement: AI usage (see `docs/ai-usage.md`; check the syllabus for requirements)
