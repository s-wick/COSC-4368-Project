"""Time DistilBERT test inference on this machine's CPU, from a final run's checkpoint.

Usage (from the repo root, on the machine the baseline was timed on):
    python -m scripts.time_distilbert_cpu --train-size 25000 --checkpoint <final run dir or checkpoint dir>

Needs results/distilbert_<n>.json and results/predictions/distilbert_<n>.csv from
the final run. A run directory (for example final_25000_lr3e-05_...) resolves to
its last checkpoint, which is the final model. Computes no metrics, only the time;
writes results/timing/distilbert_<n>_cpu.json once.
"""

import argparse

from src import results
from src.distilbert import time_cpu_from_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-size", type=int, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--results-dir", default=str(results.RESULTS_DIR))
    a = p.parse_args(argv)
    time_cpu_from_checkpoint(a.checkpoint, a.train_size, a.results_dir)


if __name__ == "__main__":
    main()
