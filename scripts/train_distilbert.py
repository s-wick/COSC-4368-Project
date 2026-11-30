"""Fine-tune DistilBERT on the shared IMDB split.

Usage (from the repo root):
    python -m scripts.train_distilbert --smoke                       # CPU, 64 examples, 1 epoch
    python -m scripts.train_distilbert --train-size 2000 --lr 3e-5   # tuning: validation only
    python -m scripts.train_distilbert --final --train-size 25000 --lr 3e-5 --cpu-timing

Tuning runs write results/tuning/; final runs write results/distilbert_<n>.json and
results/predictions/distilbert_<n>.csv, once per training size. Checkpoints go to
--output-dir/<run name>/ after every epoch. See src/distilbert.py.
"""

import argparse

from src.distilbert import Config, run


def parse_args(argv=None):
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-size", type=int, default=d.train_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--max-len", type=int, default=d.max_len)
    p.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--output-dir", default=d.output_dir, help="checkpoint directory (default: %(default)s)")
    p.add_argument("--results-dir", default=d.results_dir)
    p.add_argument("--final", action="store_true", help="evaluate on the test set once and write the result file")
    p.add_argument("--smoke", action="store_true", help="CPU smoke test: 64 examples, 1 epoch, no result files")
    p.add_argument("--cpu-timing", action="store_true", help="with --final: also time test inference on CPU")
    a = p.parse_args(argv)
    try:
        return Config(**{k: v for k, v in vars(a).items()})
    except ValueError as e:
        p.error(str(e))


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
