# Classical vs. Transformer Sentiment Classification on IMDB

COSC 4368 (Fundamentals of AI) final project.

We compare two text classifiers on IMDB movie-review sentiment (positive or negative):

- **Baseline:** TF-IDF features with logistic regression (scikit-learn).
- **Transformer:** fine-tuned `distilbert-base-uncased` (Hugging Face `transformers`).

Research question: does DistilBERT beat the baseline, by how much, and at what cost in training and inference time? We also measure how the gap changes with training-set size (500, 2,000, 10,000, and 25,000 reviews) and analyze the errors each model makes.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Reproducing results

1. Verify the shared split (downloads IMDB through Hugging Face `datasets`):
   `python -m scripts.make_split`
2. Run the experiments. Entry points are listed in `CLAUDE.md` as they are added.
3. Results are written to `results/<model>_<train_size>.json`, and per-example test predictions to `results/predictions/`.

## Where to look

- `docs/STATUS.md`: current state and next steps.
- `docs/experiment-plan.md`: research question, runs, and rules.
- `docs/architecture.md`: code structure, data flow, and the results schema.
- `docs/decisions.md`: decisions and their reasons.
- `docs/results-log.md`: every real run, with its command and measured numbers.
- `docs/report-outline.md`: outline of the written report.
- `docs/ai-usage.md`: how AI assistance was used.
