"""IMDB loading and the shared train/validation/test split.

The split is stored as indices into the Hugging Face IMDB dataset
(``splits/imdb_seed42.json``, committed to git) together with a SHA-256
fingerprint of each split's contents. Everyone loads the same examples, and a
changed upstream dataset is detected instead of silently used.

Use ``load_split()`` for training and tuning. It returns train and validation
only. The test set is loaded separately with ``load_test()``, and only for the
single final evaluation of each model.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

DATASET_NAME = "stanfordnlp/imdb"
SEED = 42
VAL_SIZE = 5000
TRAIN_SIZES = (500, 2000, 10000, 25000)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "splits" / "imdb_seed42.json"


def make_split_indices(train_labels, test_labels, val_size=VAL_SIZE, seed=SEED):
    """Return ``(train_idx, val_idx, test_idx)`` as lists of ints.

    ``train_idx`` orders the whole original train split so that every even-length
    prefix is exactly class-balanced: classes are shuffled separately and then
    interleaved. ``train_idx[:n]`` is the training set of size ``n``, so the
    learning-curve subsets are nested.

    ``val_idx`` and ``test_idx`` partition the original test split. Validation
    takes ``val_size // 2`` examples of each class; test is everything else.

    Both IMDB halves are balanced (12,500 per class); the asserts enforce it.
    """
    rng = np.random.default_rng(seed)
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    classes = np.unique(train_labels)
    assert len(classes) == 2, "binary labels expected"

    neg, pos = (rng.permutation(np.flatnonzero(train_labels == c)) for c in classes)
    assert len(neg) == len(pos), "interleaving needs equal class counts"
    train_idx = np.empty(len(train_labels), dtype=np.int64)
    train_idx[0::2] = neg
    train_idx[1::2] = pos

    assert val_size % 2 == 0
    val_parts = []
    for c in classes:
        idx = rng.permutation(np.flatnonzero(test_labels == c))
        assert len(idx) > val_size // 2, "not enough examples for validation"
        val_parts.append(idx[: val_size // 2])
    val_idx = rng.permutation(np.concatenate(val_parts))
    test_idx = np.setdiff1d(np.arange(len(test_labels)), val_idx)

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def fingerprint(texts, labels):
    """SHA-256 over the ordered (label, text) pairs of a split."""
    h = hashlib.sha256()
    for text, label in zip(texts, labels):
        h.update(f"{label}\t{text}\x00".encode("utf-8"))
    return h.hexdigest()


def _load_imdb():
    from datasets import load_dataset

    return load_dataset(DATASET_NAME)


def _select_all(ds, spec):
    return {
        "train": ds["train"].select(spec["train_idx"]),
        "val": ds["test"].select(spec["val_idx"]),
        "test": ds["test"].select(spec["test_idx"]),
    }


def create_split(path=SPLIT_FILE):
    """Create the split file once. Refuses to overwrite an existing one."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; the split must not change")
    ds = _load_imdb()
    train_idx, val_idx, test_idx = make_split_indices(ds["train"]["label"], ds["test"]["label"])
    spec = {
        "dataset": DATASET_NAME,
        "seed": SEED,
        "train_idx": train_idx,  # indices into the original "train" split
        "val_idx": val_idx,  # indices into the original "test" split
        "test_idx": test_idx,  # indices into the original "test" split
    }
    splits = _select_all(ds, spec)
    spec["sha256"] = {name: fingerprint(d["text"], d["label"]) for name, d in splits.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))
    return splits


def _load_verified(path=SPLIT_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m scripts.make_split` once")
    spec = json.loads(path.read_text())
    splits = _select_all(_load_imdb(), spec)
    for name, d in splits.items():
        if fingerprint(d["text"], d["label"]) != spec["sha256"][name]:
            raise ValueError(f"{name} split does not match {path}; the upstream dataset changed")
    return splits


def load_split(train_size=None, path=SPLIT_FILE):
    """Return ``{"train": Dataset, "val": Dataset}`` with columns ``text`` and ``label``.

    ``train_size`` takes the first ``train_size`` examples of the fixed training
    order (balanced and nested). ``None`` means all 25,000.
    """
    splits = _load_verified(path)
    train = splits["train"]
    if train_size is not None:
        if not 0 < train_size <= len(train):
            raise ValueError(f"train_size must be in 1..{len(train)}")
        train = train.select(range(train_size))
    return {"train": train, "val": splits["val"]}


def load_test(path=SPLIT_FILE):
    """Return the test Dataset. Call only for the final evaluation of a model."""
    return _load_verified(path)["test"]
