import numpy as np

from src.data import fingerprint, make_split_indices

# Synthetic labels shaped like IMDB: balanced halves, label blocks like the real data.
TRAIN = [0] * 1000 + [1] * 1000
TEST = [0] * 1000 + [1] * 1000
VAL = 400


def split():
    return make_split_indices(TRAIN, TEST, val_size=VAL, seed=42)


def test_sizes_and_coverage():
    tr, va, te = split()
    assert sorted(tr) == list(range(len(TRAIN)))
    assert len(va) == VAL
    assert len(te) == len(TEST) - VAL
    assert sorted(va + te) == list(range(len(TEST)))


def test_val_and_test_are_disjoint():
    _, va, te = split()
    assert not set(va) & set(te)


def test_deterministic():
    assert split() == split()
    assert split() != make_split_indices(TRAIN, TEST, val_size=VAL, seed=43)


def test_val_is_stratified():
    _, va, _ = split()
    assert np.bincount(np.asarray(TEST)[va]).tolist() == [VAL // 2, VAL // 2]


def test_train_prefixes_are_balanced_and_nested():
    tr, _, _ = split()
    labels = np.asarray(TRAIN)[tr]
    for n in (2, 50, 500, 2000):
        assert np.bincount(labels[:n]).tolist() == [n // 2, n // 2]


def test_train_order_is_shuffled():
    tr, _, _ = split()
    assert tr[:20] != sorted(tr[:20])


def test_fingerprint_detects_changes():
    base = fingerprint(["a", "b"], [0, 1])
    assert base == fingerprint(["a", "b"], [0, 1])
    assert base != fingerprint(["b", "a"], [1, 0])
    assert base != fingerprint(["a", "b"], [1, 1])
    assert base != fingerprint(["ab", ""], [0, 1])
