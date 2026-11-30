"""Fine-tune ``distilbert-base-uncased`` on the shared IMDB split.

Three modes (see ``scripts/train_distilbert.py`` for the command line):

- tuning (default): train on ``load_split(train_size)``, score validation after
  every epoch, write a free-form JSON file under ``results/tuning/``. Never loads
  the test set.
- final (``final=True``): train with the chosen hyperparameters, then load the
  test set once, write ``results/distilbert_<n>.json`` and the prediction CSV.
  With ``cpu_timing=True`` the same model's test inference is timed again on CPU
  and written to ``results/timing/`` (no metrics, timing only).
- smoke (``smoke=True``): 64 training examples, 1 epoch, CPU, 64 validation
  examples. Checks that the pipeline runs. Writes nothing to ``results/``.

``time_cpu_from_checkpoint`` (``scripts/time_distilbert_cpu.py``) times test
inference on CPU later, on another machine, from a final run's saved checkpoint.
It is used to time DistilBERT on the same machine as the baseline.

Timing follows docs/decisions.md. Training time covers tokenizing the training
data and ``Trainer.train()``; loading the pretrained weights from disk is not
counted. Inference time covers tokenizing and predicting the whole test set.

torch and transformers are imported inside functions so that importing this
module (and the fast tests) stays cheap.
"""

import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src import data, results

MODEL_NAME = "distilbert-base-uncased"
RESULT_MODEL = "distilbert"  # model name in result files
SMOKE_SIZE = 64
EVAL_BATCH_SIZE = 64


@dataclass
class Config:
    train_size: int = 2000
    lr: float = 2e-5
    batch_size: int = 16
    epochs: int = 2
    max_len: int = 256
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    output_dir: str = "checkpoints/distilbert"
    final: bool = False
    smoke: bool = False
    cpu_timing: bool = False
    results_dir: str = str(results.RESULTS_DIR)

    def __post_init__(self):
        if self.smoke and self.final:
            raise ValueError("--smoke and --final cannot be combined")
        if self.cpu_timing and not self.final:
            raise ValueError("--cpu-timing only applies to --final runs")
        if self.smoke:
            self.train_size = SMOKE_SIZE
            self.epochs = 1
        if self.final and self.train_size not in data.TRAIN_SIZES:
            raise ValueError(f"final runs use a train size in {data.TRAIN_SIZES}")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0, 1)")

    def hyperparameters(self):
        return {
            "model_name": MODEL_NAME,
            "learning_rate": self.lr,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "max_len": self.max_len,
            "warmup_ratio": self.warmup_ratio,
            "weight_decay": self.weight_decay,
        }


@dataclass
class Trained:
    trainer: object  # transformers.Trainer
    tokenizer: object
    train_time_sec: float
    history: list  # per-epoch validation metrics, empty for final runs
    device: str


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def device_name(use_cpu):
    import torch

    if not use_cpu and torch.cuda.is_available():
        return f"cuda: {torch.cuda.get_device_name(0)}"
    return f"cpu: {_cpu_name()}, {torch.get_num_threads()} threads"


def _sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def tokenize(dataset, tokenizer, max_len):
    # No caching: a cached map would make a second run's timing look faster.
    return dataset.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_len),
        batched=True,
        remove_columns=["text"],
        keep_in_memory=True,
        load_from_cache_file=False,
    )


def _hf_metrics(pred):
    return results.compute_metrics(pred.label_ids, pred.predictions.argmax(-1))


def _training_args(cfg, output_dir, use_cpu, evaluate):
    import torch
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        warmup_steps=cfg.warmup_ratio,  # a float in [0, 1) is a ratio of total steps in transformers 5
        weight_decay=cfg.weight_decay,
        eval_strategy="epoch" if evaluate else "no",
        save_strategy="epoch",
        save_only_model=True,  # no optimizer state: an interrupted run is restarted, not resumed (timing)
        logging_strategy="epoch",
        fp16=not use_cpu and torch.cuda.is_available(),
        use_cpu=use_cpu,
        seed=data.SEED,
        report_to="none",
    )


def train_model(cfg, train_ds, eval_ds, output_dir):
    """Fine-tune from the pretrained weights. ``eval_ds=None`` skips validation."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        set_seed,
    )

    use_cpu = cfg.smoke
    set_seed(data.SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    eval_tok = tokenize(eval_ds, tokenizer, cfg.max_len) if eval_ds is not None else None

    _sync()
    start = time.perf_counter()
    train_tok = tokenize(train_ds, tokenizer, cfg.max_len)
    trainer = Trainer(
        model=model,
        args=_training_args(cfg, output_dir, use_cpu, evaluate=eval_tok is not None),
        data_collator=DataCollatorWithPadding(tokenizer),
        train_dataset=train_tok,  # Trainer shuffles; the fixed order alternates labels
        eval_dataset=eval_tok,
        processing_class=tokenizer,
        compute_metrics=_hf_metrics,
    )
    trainer.train()
    _sync()
    train_time = time.perf_counter() - start

    history = [
        {k: v for k, v in entry.items() if k == "epoch" or k.startswith("eval_")}
        for entry in trainer.state.log_history
        if "eval_accuracy" in entry
    ]
    return Trained(trainer, tokenizer, train_time, history, device_name(use_cpu))


def _cpu_trainer(model, tokenizer):
    """A prediction-only Trainer on CPU in fp32."""
    import tempfile

    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=tempfile.gettempdir(),  # nothing is written when only predicting
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        use_cpu=True,
        report_to="none",
    )
    return Trainer(
        model=model.to("cpu").float(),
        args=args,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
    )


def predict(trained, dataset, max_len, use_cpu=False):
    """Return ``(pred, score, seconds, device)``. ``seconds`` covers tokenization
    and prediction. ``score`` is the softmax probability of the positive class.
    ``use_cpu`` moves the model to CPU first (for CPU timing)."""
    trainer = _cpu_trainer(trained.trainer.model, trained.tokenizer) if use_cpu else trained.trainer
    _sync()
    start = time.perf_counter()
    tok = tokenize(dataset, trained.tokenizer, max_len)
    logits = trainer.predict(tok).predictions
    _sync()
    seconds = time.perf_counter() - start

    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return logits.argmax(axis=1), probs[:, 1], seconds, device_name(use_cpu)


def timing_path(train_size, results_dir):
    return Path(results_dir) / "timing" / f"{RESULT_MODEL}_{train_size}_cpu.json"


def _write_cpu_timing(train_size, seconds, device, cpu_pred, main_pred, results_dir, source):
    """Timing only: no metrics are computed from the CPU pass, so the test set is
    still evaluated once. Agreement with the final run's predictions is a sanity check."""
    path = timing_path(train_size, results_dir)
    if path.exists():
        raise FileExistsError(f"{path} exists")
    timing = {
        "model": RESULT_MODEL,
        "train_size": train_size,
        "inference_time_sec": seconds,
        "n_eval": len(cpu_pred),
        "device": device,
        "prediction_agreement_with_main_run": float(np.mean(np.asarray(cpu_pred) == np.asarray(main_pred))),
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": results._git_commit(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timing, indent=2) + "\n")
    print(f"CPU inference {seconds:.1f}s for {len(cpu_pred)} reviews on {device}; wrote {path}")
    return path


def latest_checkpoint(path):
    """``path`` is a checkpoint directory, or a run directory holding ``checkpoint-<step>``
    directories; for a run directory the last one (the final model) is returned."""
    path = Path(path)
    steps = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if steps:
        return steps[-1]
    if (path / "config.json").exists():
        return path
    raise FileNotFoundError(f"no checkpoint in {path}")


def load_checkpoint(path):
    """Return ``(model, tokenizer)`` saved by a training run."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    return AutoModelForSequenceClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path)


def time_cpu_from_checkpoint(checkpoint, train_size, results_dir=results.RESULTS_DIR):
    """Time test inference on this machine's CPU with a final run's saved model.

    For a same-hardware comparison with the baseline: run it on the machine the
    baseline was timed on. Needs the final run's result and prediction files in
    ``results_dir``. Writes ``results/timing/distilbert_<n>_cpu.json`` once.
    """
    results_dir = Path(results_dir)
    if timing_path(train_size, results_dir).exists():
        raise FileExistsError(f"{timing_path(train_size, results_dir)} exists")
    final = results.read_result(results.result_path(RESULT_MODEL, train_size, results_dir))
    main_pred = [r["pred"] for r in results.read_predictions(RESULT_MODEL, train_size, results_dir)]
    ckpt = latest_checkpoint(checkpoint)
    model, tokenizer = load_checkpoint(ckpt)
    trained = Trained(_cpu_trainer(model, tokenizer), tokenizer, 0.0, [], "")

    test = data.load_test()
    pred, _, seconds, device = predict(trained, test, final["hyperparameters"]["max_len"], use_cpu=True)
    return _write_cpu_timing(train_size, seconds, device, pred, main_pred, results_dir, source=f"checkpoint {ckpt.name}")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run(cfg):
    """Run one configuration. Returns the path of the file written (None for smoke)."""
    results_dir = Path(cfg.results_dir)
    n = cfg.train_size
    if cfg.final:
        # fail before spending GPU time, not after
        outputs = [results.result_path(RESULT_MODEL, n, results_dir), results.predictions_path(RESULT_MODEL, n, results_dir)]
        if cfg.cpu_timing:
            outputs.append(timing_path(n, results_dir))
        for path in outputs:
            if path.exists():
                raise FileExistsError(f"{path} exists; final runs are done once (see CLAUDE.md)")

    mode = "smoke" if cfg.smoke else "final" if cfg.final else "tune"
    run_name = f"{mode}_{n}_lr{cfg.lr:g}_bs{cfg.batch_size}_ep{cfg.epochs}_{_stamp()}"
    output_dir = Path(cfg.output_dir) / run_name

    splits = data.load_split(n)
    val = splits["val"].select(range(SMOKE_SIZE)) if cfg.smoke else splits["val"]
    trained = train_model(cfg, splits["train"], None if cfg.final else val, output_dir)
    print(f"[{run_name}] train time {trained.train_time_sec:.1f}s on {trained.device}")
    for epoch in trained.history:
        print(f"  epoch {epoch['epoch']:g}: val accuracy {epoch['eval_accuracy']:.4f}, val F1 {epoch['eval_f1']:.4f}")

    if cfg.smoke:
        return None
    if not cfg.final:
        out = {
            "model": RESULT_MODEL,
            "train_size": n,
            "hyperparameters": cfg.hyperparameters(),
            "validation_by_epoch": trained.history,
            "train_time_sec": trained.train_time_sec,
            "device": trained.device,
            "seed": data.SEED,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": results._git_commit(),
            "checkpoint_dir": str(output_dir),
        }
        path = results_dir / "tuning" / f"{RESULT_MODEL}_{run_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"wrote {path}")
        return path

    test = data.load_test()
    y_true = list(test["label"])
    pred, score, seconds, device = predict(trained, test, cfg.max_len)
    metrics = results.compute_metrics(y_true, pred)
    result = results.make_result(
        model=RESULT_MODEL,
        train_size=n,
        metrics=metrics,
        train_time_sec=trained.train_time_sec,
        inference_time_sec=seconds,
        n_eval=len(y_true),
        hyperparameters=cfg.hyperparameters(),
        device=device,
        notes=f"checkpoints: {output_dir}",
    )
    path = results.write_result(result, results_dir=results_dir)
    results.write_predictions(RESULT_MODEL, n, y_true, pred, score, results_dir=results_dir)
    print(f"test accuracy {metrics['accuracy']:.4f}, F1 {metrics['f1']:.4f}, inference {seconds:.1f}s on {device}")
    print(f"wrote {path}")

    if cfg.cpu_timing:
        cpu_pred, _, cpu_seconds, cpu_device = predict(trained, test, cfg.max_len, use_cpu=True)
        _write_cpu_timing(n, cpu_seconds, cpu_device, cpu_pred, pred, results_dir, source="same process as the final run")
    return path
