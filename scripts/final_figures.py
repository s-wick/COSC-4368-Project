"""Slide figures that need both models. Run from the repo root:

    py -m scripts.final_figures

Reads results/<model>_<n>.json, results/predictions/<model>_<n>.csv and the two
hand-tagged error files. Writes PDF + PNG pairs to figures/:

  slide6_learning_curve      accuracy and F1 vs training size, both models
  slide8_confusion           confusion matrices at 25,000 examples, side by side
  slide7_cost                training and inference time, both models (log scale)
  slide8_error_categories_both   hand-tagged error categories, both models
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter

from shared.style import (COLORS, FIG_FULL, LABELS, MARKERS, apply_style, save)

SIZES = [500, 2000, 10000, 25000]
MODELS = ["tfidf_logreg", "distilbert"]
KEY = {"tfidf_logreg": "tfidf", "distilbert": "distilbert"}
CATEGORIES = ["Summary", "Mixed Sentiment", "Sarcasm", "Negation",
              "Label Problem", "Other"]  # same fixed order as slide 8


def load_results(model):
    rows = []
    for n in SIZES:
        with open(f"results/{model}_{n}.json") as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows).sort_values("train_size")


def device_label(device):
    """'cuda: Tesla T4' -> 'GPU: Tesla T4';  'cpu: ...' -> 'CPU'."""
    d = str(device)
    if d.lower().startswith("cuda"):
        return "GPU: " + d.split(":", 1)[1].strip() if ":" in d else "GPU"
    return "CPU"


# ------------------------------------------------------------ slide 6
def slide6_learning_curve():
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0] + 1.0, 3.0))
    for m in MODELS:
        df = load_results(m)
        k = KEY[m]
        for ax, col in zip(axes, ["accuracy", "f1"]):
            ax.plot(df["train_size"], df[col], color=COLORS[k], marker=MARKERS[k],
                    label=LABELS[k])
    for ax, title in zip(axes, ["Accuracy", "F1 (positive class)"]):
        ax.set_xscale("log")
        ax.set_xlabel("Training examples")
        ax.set_title(title)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "figures/slide6_learning_curve")


# ------------------------------------------------------------ slide 8 (a)
def slide8_confusion(n=25000):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0], 2.8))
    for ax, m in zip(axes, MODELS):
        df = pd.read_csv(f"results/predictions/{m}_{n}.csv")
        cm = pd.crosstab(df["label"], df["pred"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
        cmap = LinearSegmentedColormap.from_list("m", ["white", COLORS[KEY[m]]])
        ax.imshow(cm, cmap=cmap)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["neg", "pos"])
        ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("Predicted")
        ax.set_title(f"{LABELS[KEY[m]]}\n({(df.label == df.pred).mean():.1%} accurate)")
    axes[0].set_ylabel("True")
    fig.tight_layout()
    save(fig, "figures/slide8_confusion")


# ------------------------------------------------------------ slide 7
def slide7_cost():
    """Training and inference time, log y-axis. Hardware comes from the JSONs."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0] + 1.5, 3.2))
    for m in MODELS:
        df = load_results(m)
        k = KEY[m]
        hw = device_label(df["device"].iloc[-1])
        for ax, col in zip(axes, ["train_time_sec", "inference_time_sec"]):
            ax.plot(df["train_size"], df[col], color=COLORS[k], marker=MARKERS[k],
                    label=f"{LABELS[k]} ({hw})")
            for x, y in zip(df["train_size"], df[col]):
                ax.annotate(f"{y:.0f}s" if y >= 10 else f"{y:.1f}s", (x, y),
                            textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=7.5, color=COLORS[k])
    for ax, title in zip(axes, ["Training time", "Inference time (20,000 reviews)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training examples")
        ax.set_ylabel("Seconds (log scale)")
        ax.set_title(title)
        ax.margins(y=0.25)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())  # plain numbers, no 10^k notation
        lo, hi = ax.get_ylim()
        nice = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
        if hi / lo > 100:  # wide range: powers of ten only, so labels don't crowd
            nice = [0.1, 1, 10, 100, 1000, 10000]
        ax.set_yticks([t for t in nice if lo <= t <= hi])
    axes[0].legend(loc="upper left", fontsize=8)
    fig.text(0.5, -0.02, "Different hardware: times are as measured, not like-for-like.",
             ha="center", fontsize=8.5, color="#555555")
    fig.tight_layout()
    save(fig, "figures/slide7_cost")


# ------------------------------------------------------------ slide 8 (b)
def slide8_error_categories_both():
    apply_style()
    tags = {"tfidf_logreg": "results/errors_tfidf_logreg_25000_tagged.csv",
            "distilbert": "results/errors_distilbert_25000_tagged.csv"}
    counts = {}
    for m, path in tags.items():
        df = pd.read_csv(path)
        unknown = set(df["category"].dropna().unique()) - set(CATEGORIES)
        if unknown:
            print(f"WARNING: unknown categories in {path}: {unknown}")
        counts[m] = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)

    fig, ax = plt.subplots(figsize=(FIG_FULL[0], 3.4))
    y = np.arange(len(CATEGORIES))[::-1]
    h = 0.38
    for off, m in zip((h / 2, -h / 2), MODELS):
        k = KEY[m]
        ax.barh(y + off, counts[m].to_numpy(), h, color=COLORS[k], label=LABELS[k])
        for yi, v in zip(y + off, counts[m].to_numpy()):
            ax.text(v + 0.12, yi, str(v), va="center", fontsize=8.5)
    ax.set_yticks(y, CATEGORIES)
    ax.set_xlabel("Misclassified reviews (of 20 sampled per model)")
    ax.set_title("Hand-tagged errors, 25,000-example models")
    ax.set_xlim(0, max(c.max() for c in counts.values()) + 1.2)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "figures/slide8_error_categories_both")

# ------------------------------------------------------------ slide 8 (b), share version
def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (stays inside 0..1 for small n)."""
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return max(0.0, c - h), min(1.0, c + h)


def slide8_error_share(ci=False, totals=None, name="figures/slide8_error_share"):
    """Error categories as a SHARE of each model's 20 sampled errors.

    Both models' bars sum to 100%, so the chart shows what the mistakes are
    made of, not how many each model made. The headline total comes from the
    prediction files (errors = label != pred at 25,000 examples). ci=True adds
    Wilson 95% whiskers, which show how little 20 reviews can pin down.
    """
    apply_style()
    tags = {"tfidf_logreg": "results/errors_tfidf_logreg_25000_tagged.csv",
            "distilbert": "results/errors_distilbert_25000_tagged.csv"}
    if totals is None:
        totals = {}
        for m in MODELS:
            d = pd.read_csv(f"results/predictions/{m}_25000.csv")
            totals[m] = int((d["label"] != d["pred"]).sum())
    counts = {}
    for m, path in tags.items():
        df = pd.read_csv(path)
        unknown = set(df["category"].dropna().unique()) - set(CATEGORIES)
        if unknown:
            print(f"WARNING: unknown categories in {path}: {unknown}")
        counts[m] = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    n = {m: int(counts[m].sum()) for m in MODELS}

    fig, ax = plt.subplots(figsize=(FIG_FULL[0], 3.8))
    y = np.arange(len(CATEGORIES))[::-1]
    h = 0.38
    for off, m in zip((h / 2, -h / 2), MODELS):
        k = KEY[m]
        share = 100 * counts[m].to_numpy() / n[m]
        ax.barh(y + off, share, h, color=COLORS[k], label=LABELS[k])
        if ci:
            lo_hi = np.array([wilson(c, n[m]) for c in counts[m].to_numpy()]) * 100
            ax.errorbar(share, y + off,
                        xerr=[share - lo_hi[:, 0], lo_hi[:, 1] - share],
                        fmt="none", ecolor="#333333", elinewidth=1, capsize=2)
            label_x = lo_hi[:, 1] + 1.2  # past the end of each whisker
        else:
            label_x = share + 0.8
        for yi, v, lx in zip(y + off, share, label_x):
            ax.text(lx, yi, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(y, CATEGORIES)
    ax.set_xlabel("Share of the model's 20 sampled errors (each model sums to 100%)")
    ax.set_xlim(0, 75 if ci else 55)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("What each model's mistakes are made of\n"
                 "(shares, not totals: DistilBERT made fewer errors overall, "
                 f"{totals['distilbert']:,} vs {totals['tfidf_logreg']:,} of 20,000)",
                 fontsize=9.5)
    fig.tight_layout()
    save(fig, name)


if __name__ == "__main__":
    slide6_learning_curve()
    slide8_confusion()
    slide7_cost()
    slide8_error_categories_both()
    slide8_error_share()
    print("wrote figures/slide6_learning_curve, slide8_confusion, slide7_cost, "
          "slide8_error_categories_both")