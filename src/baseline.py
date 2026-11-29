"""TF-IDF + logistic regression baseline: validation tuning and the timed final fit.

Functions take plain lists of texts and arrays of labels, so they never touch
the dataset or the test set by themselves. ``tune`` sees train and validation
only. ``fit_eval`` is the one place that scores a test set; the caller decides
when that happens (scripts/baseline.py, once per final model).
"""

import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data import SEED
from src.results import compute_metrics

C_GRID = (0.01, 0.1, 1, 10, 100)
NGRAM_GRID = ((1, 1), (1, 2), (1, 3))
# fixed, not tuned; recorded with every result (see docs/decisions.md)
FIXED = {"min_df": 2, "sublinear_tf": True, "max_iter": 1000}


def hyperparameters(C, ngram_range):
    """The full hyperparameter dict stored in a result file."""
    return {"C": C, "ngram_range": list(ngram_range), **FIXED}


def _vectorizer(ngram_range):
    return TfidfVectorizer(ngram_range=tuple(ngram_range), min_df=FIXED["min_df"], sublinear_tf=FIXED["sublinear_tf"])


def _classifier(C):
    return LogisticRegression(C=C, max_iter=FIXED["max_iter"], random_state=SEED)


def tune(train_texts, train_labels, val_texts, val_labels, c_grid=C_GRID, ngram_grid=NGRAM_GRID):
    """Fit every grid point on train, score on validation.

    Returns ``{"grid": [rows], "best": row}``. Best = highest validation
    accuracy; a tie goes to the earlier grid entry (smaller n-gram range, then
    smaller C).
    """
    rows = []
    for ngram_range in ngram_grid:
        vec = _vectorizer(ngram_range)
        X_train = vec.fit_transform(train_texts)  # once per n-gram range, reused for every C
        X_val = vec.transform(val_texts)
        for C in c_grid:
            pred = _classifier(C).fit(X_train, train_labels).predict(X_val)
            m = compute_metrics(val_labels, pred)
            rows.append({"C": C, "ngram_range": list(ngram_range), "val_accuracy": m["accuracy"], "val_f1": m["f1"]})
    best = rows[0]
    for row in rows[1:]:
        if row["val_accuracy"] > best["val_accuracy"]:
            best = row
    return {"grid": rows, "best": best}


def fit_eval(train_texts, train_labels, test_texts, test_labels, C, ngram_range):
    """Fresh timed fit on train, then timed prediction on the evaluation texts.

    ``train_time_sec`` covers vectorizer fit + transform + classifier fit.
    ``inference_time_sec`` covers transform + predict_proba of all evaluation
    texts. Returns metrics, pred, score (P(positive)), both times, and the
    fitted vectorizer and classifier.
    """
    vec, clf = _vectorizer(ngram_range), _classifier(C)

    t0 = time.perf_counter()
    clf.fit(vec.fit_transform(train_texts), train_labels)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    score = clf.predict_proba(vec.transform(test_texts))[:, 1]
    inference_time = time.perf_counter() - t0

    pred = (score >= 0.5).astype(int)
    return {
        "metrics": compute_metrics(np.asarray(test_labels), pred),
        "pred": pred,
        "score": score,
        "train_time_sec": train_time,
        "inference_time_sec": inference_time,
        "vectorizer": vec,
        "classifier": clf,
    }
