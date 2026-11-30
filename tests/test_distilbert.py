"""Fast tests for the DistilBERT pipeline plumbing. Training and prediction are
replaced by fakes: no network, no model download, no GPU."""

import json

import numpy as np
import pytest
from datasets import Dataset

from scripts.train_distilbert import parse_args
from src import data, distilbert as D
from src import results as R


def fake_ds(n):
    return Dataset.from_dict({"text": [f"review {i}" for i in range(n)], "label": [i % 2 for i in range(n)]})


@pytest.fixture
def fakes(monkeypatch):
    calls = {"load_test": 0, "train": 0}

    def load_split(train_size=None):
        return {"train": fake_ds(train_size), "val": fake_ds(100)}

    def load_test():
        calls["load_test"] += 1
        return fake_ds(10)

    def train_model(cfg, train_ds, eval_ds, output_dir):
        calls["train"] += 1
        calls["eval_ds"] = eval_ds
        history = [] if eval_ds is None else [{"epoch": 1.0, "eval_accuracy": 0.5, "eval_f1": 0.5}]
        return D.Trained(None, None, 1.5, history, "cpu: fake")

    def predict(trained, dataset, max_len, use_cpu=False):
        calls["predict_max_len"] = max_len
        n = len(dataset)
        return np.arange(n) % 2, np.full(n, 0.7), 0.25, "cpu: fake"

    monkeypatch.setattr(data, "load_split", load_split)
    monkeypatch.setattr(data, "load_test", load_test)
    monkeypatch.setattr(D, "load_checkpoint", lambda path: (None, None))
    monkeypatch.setattr(D, "_cpu_trainer", lambda model, tokenizer: None)
    monkeypatch.setattr(D, "train_model", train_model)
    monkeypatch.setattr(D, "predict", predict)
    return calls


def test_smoke_config_overrides_size_and_epochs():
    cfg = parse_args(["--smoke", "--train-size", "25000", "--epochs", "3"])
    assert (cfg.train_size, cfg.epochs, cfg.smoke) == (D.SMOKE_SIZE, 1, True)


@pytest.mark.parametrize(
    "argv",
    [
        ["--smoke", "--final"],
        ["--cpu-timing"],
        ["--final", "--train-size", "300"],
        ["--warmup-ratio", "1.5"],
    ],
)
def test_bad_argument_combinations(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_tuning_never_loads_test(fakes, tmp_path):
    cfg = D.Config(train_size=500, results_dir=str(tmp_path), output_dir=str(tmp_path / "ckpt"))
    path = D.run(cfg)
    assert fakes["load_test"] == 0
    assert fakes["eval_ds"] is not None
    out = json.loads(path.read_text())
    assert path.parent == tmp_path / "tuning"
    assert out["train_size"] == 500 and out["validation_by_epoch"][0]["eval_accuracy"] == 0.5
    assert not list(tmp_path.glob("*.json"))  # no final result file


def test_smoke_writes_nothing(fakes, tmp_path):
    cfg = D.Config(smoke=True, results_dir=str(tmp_path), output_dir=str(tmp_path / "ckpt"))
    assert D.run(cfg) is None
    assert fakes["load_test"] == 0
    assert len(fakes["eval_ds"]) == D.SMOKE_SIZE
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_final_writes_result_and_predictions(fakes, tmp_path):
    cfg = D.Config(final=True, train_size=500, cpu_timing=True, results_dir=str(tmp_path), output_dir=str(tmp_path / "ckpt"))
    path = D.run(cfg)
    assert fakes["load_test"] == 1
    assert fakes["eval_ds"] is None  # no validation pass inside the timed training
    result = R.read_result(path)
    assert (result["model"], result["train_size"], result["n_eval"]) == ("distilbert", 500, 10)
    assert result["accuracy"] == 1.0 and result["hyperparameters"]["learning_rate"] == cfg.lr
    assert len(R.read_predictions("distilbert", 500, tmp_path)) == 10
    timing = json.loads((tmp_path / "timing" / "distilbert_500_cpu.json").read_text())
    assert timing["prediction_agreement_with_main_run"] == 1.0


def test_final_refuses_before_training_if_result_exists(fakes, tmp_path):
    cfg = D.Config(final=True, train_size=500, results_dir=str(tmp_path), output_dir=str(tmp_path / "ckpt"))
    D.run(cfg)
    with pytest.raises(FileExistsError):
        D.run(cfg)
    assert fakes["train"] == 1


def test_latest_checkpoint(tmp_path):
    for step in (8, 16, 100):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert D.latest_checkpoint(tmp_path).name == "checkpoint-100"  # numeric, not string order
    single = tmp_path / "checkpoint-8"
    (single / "config.json").write_text("{}")
    assert D.latest_checkpoint(single) == single
    with pytest.raises(FileNotFoundError):
        D.latest_checkpoint(tmp_path / "checkpoint-16")


def test_cpu_timing_from_checkpoint(fakes, tmp_path):
    cfg = D.Config(final=True, train_size=500, max_len=128, results_dir=str(tmp_path), output_dir=str(tmp_path / "ckpt"))
    D.run(cfg)
    run_dir = tmp_path / "ckpt" / "final_run"
    (run_dir / "checkpoint-4").mkdir(parents=True)

    path = D.time_cpu_from_checkpoint(run_dir, 500, tmp_path)
    timing = json.loads(path.read_text())
    assert fakes["predict_max_len"] == 128  # max_len comes from the final result file
    assert timing["prediction_agreement_with_main_run"] == 1.0 and timing["n_eval"] == 10
    assert timing["source"] == "checkpoint checkpoint-4"
    with pytest.raises(FileExistsError):
        D.time_cpu_from_checkpoint(run_dir, 500, tmp_path)


def test_cpu_timing_needs_final_result(fakes, tmp_path):
    (tmp_path / "checkpoint-4").mkdir()
    with pytest.raises(FileNotFoundError):
        D.time_cpu_from_checkpoint(tmp_path, 500, tmp_path)
    assert fakes["load_test"] == 0
