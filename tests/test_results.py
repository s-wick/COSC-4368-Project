import json

import pytest

from src import results as R


def sample(**overrides):
    r = R.make_result(
        model="tfidf_logreg",
        train_size=500,
        metrics={"accuracy": 0.5, "f1": 0.5},
        train_time_sec=1.0,
        inference_time_sec=0.1,
        n_eval=10,
        hyperparameters={"C": 1.0},
        device="cpu",
    )
    r.update(overrides)
    return r


def test_roundtrip(tmp_path):
    r = sample()
    path = R.write_result(r, results_dir=tmp_path)
    assert path.name == "tfidf_logreg_500.json"
    assert R.read_result(path) == r
    assert R.read_all_results(tmp_path) == [r]


def test_refuses_overwrite(tmp_path):
    R.write_result(sample(), results_dir=tmp_path)
    with pytest.raises(FileExistsError):
        R.write_result(sample(), results_dir=tmp_path)
    R.write_result(sample(notes="rerun"), overwrite=True, results_dir=tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        {"model": "bert"},
        {"accuracy": 1.5},
        {"train_size": "500"},
        {"train_size": True},
        {"extra": 1},
    ],
)
def test_validation_rejects_bad_results(bad):
    with pytest.raises(ValueError):
        R.validate_result(sample(**bad))


def test_validation_rejects_missing_key():
    r = sample()
    del r["f1"]
    with pytest.raises(ValueError):
        R.validate_result(r)


def test_read_rejects_invalid_file(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"model": "distilbert"}))
    with pytest.raises(ValueError):
        R.read_result(path)


def test_predictions_roundtrip(tmp_path):
    R.write_predictions("distilbert", 500, [0, 1, 1], [0, 0, 1], [0.1, 0.4, 0.9], results_dir=tmp_path)
    rows = R.read_predictions("distilbert", 500, results_dir=tmp_path)
    assert rows[1] == {"test_idx": 1, "label": 1, "pred": 0, "score": 0.4}
    with pytest.raises(FileExistsError):
        R.write_predictions("distilbert", 500, [0], [0], [0.0], results_dir=tmp_path)


def test_compute_metrics():
    pytest.importorskip("sklearn")
    m = R.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert m["accuracy"] == 0.75
    assert m["f1"] == pytest.approx(2 / 3)
