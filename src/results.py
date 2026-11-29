"""Results schema and helpers for writing and reading result files.

One final test-set evaluation of one model at one training size produces
``results/<model>_<train_size>.json`` (schema below) and, for error analysis,
``results/predictions/<model>_<train_size>.csv``. See docs/architecture.md.
"""

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.data import ROOT, SEED

SCHEMA_VERSION = 1
RESULTS_DIR = ROOT / "results"
MODELS = ("tfidf_logreg", "distilbert")

# field -> allowed type(s); every result file must have exactly these plus the
# optional fields in OPTIONAL
REQUIRED = {
    "schema_version": int,
    "model": str,
    "train_size": int,
    "accuracy": float,
    "f1": float,
    "train_time_sec": float,
    "inference_time_sec": float,
    "n_eval": int,
    "hyperparameters": dict,
    "device": str,
    "seed": int,
    "created_at": str,
}
OPTIONAL = {"git_commit": (str, type(None)), "notes": str}


def compute_metrics(y_true, y_pred):
    """Accuracy and F1 of the positive class (label 1)."""
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1)),
    }


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def make_result(
    model, train_size, metrics, train_time_sec, inference_time_sec, n_eval, hyperparameters, device, notes=""
):
    """Build a validated result dict. ``metrics`` comes from ``compute_metrics``."""
    result = {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "train_size": int(train_size),
        "accuracy": float(metrics["accuracy"]),
        "f1": float(metrics["f1"]),
        "train_time_sec": float(train_time_sec),
        "inference_time_sec": float(inference_time_sec),
        "n_eval": int(n_eval),
        "hyperparameters": dict(hyperparameters),
        "device": device,
        "seed": SEED,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "notes": notes,
    }
    validate_result(result)
    return result


def validate_result(result):
    missing = REQUIRED.keys() - result.keys()
    unknown = result.keys() - REQUIRED.keys() - OPTIONAL.keys()
    if missing or unknown:
        raise ValueError(f"bad result keys: missing={sorted(missing)} unknown={sorted(unknown)}")
    for key, typ in {**REQUIRED, **OPTIONAL}.items():
        if key in result and (not isinstance(result[key], typ) or isinstance(result[key], bool)):
            raise ValueError(f"{key} has type {type(result[key]).__name__}")
    if result["model"] not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if not (0.0 <= result["accuracy"] <= 1.0 and 0.0 <= result["f1"] <= 1.0):
        raise ValueError("accuracy and f1 must be in [0, 1]")


def result_path(model, train_size, results_dir=RESULTS_DIR):
    return Path(results_dir) / f"{model}_{train_size}.json"


def write_result(result, overwrite=False, results_dir=RESULTS_DIR):
    """Write a result file. ``overwrite=True`` is needed to replace one, because
    the test set is evaluated once per final model."""
    validate_result(result)
    path = result_path(result["model"], result["train_size"], results_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True only if the run was invalid")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def read_result(path):
    result = json.loads(Path(path).read_text())
    validate_result(result)
    return result


def read_all_results(results_dir=RESULTS_DIR):
    """All result files, sorted by model then training size."""
    results = [read_result(p) for p in Path(results_dir).glob("*.json")]
    return sorted(results, key=lambda r: (r["model"], r["train_size"]))


def predictions_path(model, train_size, results_dir=RESULTS_DIR):
    return Path(results_dir) / "predictions" / f"{model}_{train_size}.csv"


def write_predictions(model, train_size, y_true, y_pred, score, overwrite=False, results_dir=RESULTS_DIR):
    """Per-example test predictions. Row ``i`` is example ``i`` of ``load_test()``.
    ``score`` is the model's probability (or score) for the positive class."""
    if not len(y_true) == len(y_pred) == len(score):
        raise ValueError("y_true, y_pred and score must have the same length")
    path = predictions_path(model, train_size, results_dir)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_idx", "label", "pred", "score"])
        for i, (t, p, s) in enumerate(zip(y_true, y_pred, score)):
            w.writerow([i, int(t), int(p), float(s)])
    return path


def read_predictions(model, train_size, results_dir=RESULTS_DIR):
    """Return a list of dicts with int ``test_idx``, ``label``, ``pred`` and float ``score``."""
    with predictions_path(model, train_size, results_dir).open(newline="") as f:
        return [
            {"test_idx": int(r["test_idx"]), "label": int(r["label"]), "pred": int(r["pred"]), "score": float(r["score"])}
            for r in csv.DictReader(f)
        ]
