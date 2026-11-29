import numpy as np

from src import baseline

POS = ["a great film", "wonderful acting and a great story", "loved it, wonderful", "great fun, loved every minute"]
NEG = ["an awful film", "boring plot and awful acting", "hated it, boring", "awful mess, hated every minute"]
TEXTS = POS * 3 + NEG * 3
LABELS = np.array([1] * 12 + [0] * 12)
VAL_TEXTS = ["great and wonderful", "awful and boring", "loved this great film", "hated this awful film"]
VAL_LABELS = np.array([1, 0, 1, 0])


def test_tune_covers_the_grid_and_picks_the_earliest_best():
    out = baseline.tune(TEXTS, LABELS, VAL_TEXTS, VAL_LABELS)
    grid = out["grid"]
    assert len(grid) == len(baseline.C_GRID) * len(baseline.NGRAM_GRID)
    assert {(r["C"], tuple(r["ngram_range"])) for r in grid} == {
        (c, n) for c in baseline.C_GRID for n in baseline.NGRAM_GRID
    }
    top = max(r["val_accuracy"] for r in grid)
    assert out["best"] == next(r for r in grid if r["val_accuracy"] == top)


def test_fit_eval_shapes_and_consistency():
    r = baseline.fit_eval(TEXTS, LABELS, VAL_TEXTS, VAL_LABELS, C=1, ngram_range=(1, 2))
    assert r["pred"].shape == r["score"].shape == (len(VAL_TEXTS),)
    assert ((r["score"] >= 0) & (r["score"] <= 1)).all()
    assert (r["pred"] == (r["score"] >= 0.5)).all()
    assert r["metrics"]["accuracy"] == 1.0
    assert r["train_time_sec"] > 0 and r["inference_time_sec"] > 0


def test_hyperparameters_are_json_ready():
    hp = baseline.hyperparameters(10, (1, 3))
    assert hp["ngram_range"] == [1, 3] and hp["C"] == 10 and hp["min_df"] == 2
