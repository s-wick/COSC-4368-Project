# shared/utils.py
import numpy as np
import pandas as pd

N_TEST = 20000

def check_preds(path, n_test=N_TEST):
    """Return a list of problems with a predictions CSV (empty list = OK)."""
    df = pd.read_csv(path)
    expected = ["test_idx", "label", "pred", "score"]
    if list(df.columns) != expected:
        return [f"wrong columns: {list(df.columns)}"]
    problems = []
    if len(df) != n_test:
        problems.append(f"expected {n_test} rows, got {len(df)}")
    if not (df["test_idx"].to_numpy() == np.arange(len(df))).all():
        problems.append("test_idx is not 0..N-1 in order")
    if not set(df["label"].unique()) <= {0, 1}:
        problems.append("label not in {0,1}")
    if not set(df["pred"].unique()) <= {0, 1}:
        problems.append("pred not in {0,1}")
    if df["label"].sum() != n_test // 2:
        problems.append("labels not balanced (expected 10,000 positives)")
    if df.isna().any().any():
        problems.append("missing values")
    return problems

def same_test_labels(path_a, path_b):
    """True if two prediction files have identical test_idx and label columns."""
    a = pd.read_csv(path_a, usecols=["test_idx", "label"])
    b = pd.read_csv(path_b, usecols=["test_idx", "label"])
    return a.equals(b)