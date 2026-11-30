"""TF-IDF + logistic regression baseline: tune on validation, then one final test run.

Usage (from the repo root):
    python -m scripts.baseline tune  --train-size 500    # validation only, writes results/tuning/
    python -m scripts.baseline final --train-size 500    # reads the tuning file, evaluates test once

``final`` takes its hyperparameters from the tuning file, so test results can
never influence them, and refuses to run if the result already exists.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np

from src import baseline, data, results

MODEL = "tfidf_logreg"


def tuning_path(train_size):
    return results.RESULTS_DIR / "tuning" / f"{MODEL}_{train_size}.json"


def xy(ds):
    return list(ds["text"]), np.asarray(ds["label"])


def tune(train_size, overwrite):
    path = tuning_path(train_size)
    if path.exists() and not overwrite:
        sys.exit(f"{path} exists; pass --overwrite to redo tuning")
    d = data.load_split(train_size)
    out = baseline.tune(*xy(d["train"]), *xy(d["val"]))
    out.update(
        model=MODEL,
        train_size=train_size,
        n_val=len(d["val"]),
        fixed=baseline.FIXED,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    best = out["best"]
    print(f"wrote {path}")
    print(f"best on validation: C={best['C']} ngram_range={tuple(best['ngram_range'])} "
          f"accuracy={best['val_accuracy']:.4f} F1={best['val_f1']:.4f}")


def final(train_size):
    res_path = results.result_path(MODEL, train_size)
    pred_path = results.predictions_path(MODEL, train_size)
    if res_path.exists() or pred_path.exists():
        sys.exit(f"{res_path} or {pred_path} exists; the test set is evaluated once per final model")
    tp = tuning_path(train_size)
    if not tp.exists():
        sys.exit(f"{tp} not found; run `python -m scripts.baseline tune --train-size {train_size}` first")
    best = json.loads(tp.read_text())["best"]

    X_train, y_train = xy(data.load_split(train_size)["train"])
    X_test, y_test = xy(data.load_test())
    r = baseline.fit_eval(X_train, y_train, X_test, y_test, best["C"], best["ngram_range"])

    result = results.make_result(
        MODEL,
        train_size,
        r["metrics"],
        r["train_time_sec"],
        r["inference_time_sec"],
        len(y_test),
        baseline.hyperparameters(best["C"], best["ngram_range"]),
        "cpu",
    )
    results.write_result(result)
    results.write_predictions(MODEL, train_size, y_test, r["pred"], r["score"])
    m = r["metrics"]
    print(f"wrote {res_path} and {pred_path}")
    print("results-log entry:")
    print(f"- Hyperparameters: C={best['C']}, ngram_range={tuple(best['ngram_range'])}, {baseline.FIXED}")
    print(f"- Validation: accuracy {best['val_accuracy']:.4f}, F1 {best['val_f1']:.4f}")
    print(f"- Test: accuracy {m['accuracy']:.4f}, F1 {m['f1']:.4f}")
    print(f"- Train time: {r['train_time_sec']:.2f} s; inference time: {r['inference_time_sec']:.2f} s for {len(y_test)} examples")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("tune", "final"))
    p.add_argument("--train-size", type=int, required=True, choices=data.TRAIN_SIZES)
    p.add_argument("--overwrite", action="store_true", help="tune only: replace an existing tuning file")
    a = p.parse_args()
    tune(a.train_size, a.overwrite) if a.command == "tune" else final(a.train_size)


if __name__ == "__main__":
    main()
