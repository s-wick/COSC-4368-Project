"""Slide visuals that do not depend on DistilBERT, in slide order.

Run from the repo root:  py -m scripts.slide_visuals
Writes PDF + PNG pairs to figures/.

  Slide 3  figures/slide3_split          split diagram (25k train / 5k val / 20k test)
  Slide 5  figures/slide5_tuning         baseline tuning grid (validation accuracy)
  Slide 7  figures/slide7_cost_tfidf     TF-IDF training and inference time (CPU)
  Slide 8  figures/slide8_error_categories   hand-tagged error categories
  Slide 9  figures/slide9_review_length  test-review length vs. the 256-token cutoff
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter

from shared.style import (COLORS, FIG_FULL, FIG_SLIDE, LABELS, MARKERS,
                          apply_style, save)

SIZES = [500, 2000, 10000, 25000]
GREEN = COLORS["tfidf"]
# Split/data colors. Deliberately not green or purple: those mean TF-IDF and
# DistilBERT, and the data split belongs to both.
C_TRAIN, C_VAL, C_TEST = "#3B7DD8", "#F2A33A", "#E4572E"
# Same order every time, so DistilBERT's tags can be compared later.
CATEGORIES = ["Summary", "Mixed Sentiment", "Sarcasm", "Negation",
              "Label Problem", "Other"]


# ---------------------------------------------------------------- slide 3
def slide3_split():
    """One bar for the 50,000 labeled reviews, nested subsets under 'train'."""
    apply_style()
    fig, ax = plt.subplots(figsize=FIG_SLIDE)
    ax.set_axis_off()
    ax.set_xlim(0, 50000)
    ax.set_ylim(-3.3, 2.2)

    parts = [("Train", 0, 25000, C_TRAIN, "white"),
             ("Validation", 25000, 5000, C_VAL, "black"),
             ("Test", 30000, 20000, C_TEST, "white")]
    for name, start, width, face, txt in parts:
        ax.add_patch(Rectangle((start, 0), width, 1.2, facecolor=face,
                               edgecolor="white", linewidth=2))
        ax.text(start + width / 2, 0.6, f"{name}\n{width:,}", ha="center",
                va="center", color=txt, fontsize=11 if width > 10000 else 8.5)

    ax.text(0, 1.55, "IMDB: 50,000 labeled reviews, class-balanced",
            fontsize=11, va="bottom")
    ax.text(27500, -0.25, "tuning only", ha="center", va="top", fontsize=9)
    ax.text(40000, -0.25, "final evaluation (once per model)", ha="center",
            va="top", fontsize=9)

    # nested training subsets, drawn to scale under the train bar
    ax.text(0, -1.0, "Training subsets (nested, balanced)", fontsize=10,
            va="center")
    for i, n in enumerate(reversed(SIZES)):
        y = -1.45 - 0.45 * i
        # shades of the train color; the split is shared by both models
        ax.add_patch(Rectangle((0, y), n, 0.32, facecolor=C_TRAIN,
                               alpha=0.35 + 0.20 * i, edgecolor="none"))
        ax.text(n + 400, y + 0.16, f"{n:,}", va="center", fontsize=9)
    save(fig, "figures/slide3_split")


# ---------------------------------------------------------------- slide 5
def _grid_df(n):
    with open(f"results/tuning/tfidf_logreg_{n}.json") as f:
        grid = json.load(f)["grid"]
    df = pd.DataFrame(grid)
    df["ngram"] = df["ngram_range"].apply(lambda r: f"({r[0]},{r[1]})")
    return df


def slide5_tuning():
    """Validation accuracy over C x n-gram range, one panel per training size.

    Colors are scaled per panel (the differences are small at larger sizes),
    so read the printed numbers, not the shading, when comparing panels.
    The best cell (first maximum in grid order, A's tie rule) is outlined.
    """
    apply_style()
    cmap = LinearSegmentedColormap.from_list("g", ["white", GREEN])
    fig, axes = plt.subplots(1, 4, figsize=(FIG_SLIDE[0] + 3, 3.3), sharey=True)
    for ax, n in zip(axes, SIZES):
        df = _grid_df(n)
        piv = df.pivot(index="C", columns="ngram", values="val_accuracy")
        ngrams = sorted(piv.columns)
        cs = sorted(piv.index)
        mat = piv.loc[cs, ngrams].to_numpy()
        ax.imshow(mat, cmap=cmap, aspect="auto",
                  vmin=mat.min() - 0.002, vmax=mat.max())
        ax.grid(False)
        best = df["val_accuracy"].idxmax()  # first max in grid order
        b_c, b_ng = df.loc[best, "C"], df.loc[best, "ngram"]
        for i, c in enumerate(cs):
            for j, ng in enumerate(ngrams):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                        fontsize=7.5)
                if c == b_c and ng == b_ng:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor="black", linewidth=2))
        ax.set_xticks(range(len(ngrams)), ngrams)
        ax.set_yticks(range(len(cs)), [f"{c:g}" for c in cs])
        ax.set_xlabel("n-gram range")
        ax.set_title(f"{n:,} train")
    axes[0].set_ylabel("C")
    fig.suptitle("TF-IDF + LR: validation accuracy (best cell outlined)", y=1.02)
    fig.tight_layout()
    save(fig, "figures/slide5_tuning")


# ---------------------------------------------------------------- slide 7
def slide7_cost_tfidf():
    """TF-IDF training and inference time. DistilBERT (GPU) is added later."""
    apply_style()
    rows = []
    for n in SIZES:
        with open(f"results/tfidf_logreg_{n}.json") as f:
            r = json.load(f)
        rows.append((n, r["train_time_sec"], r["inference_time_sec"], r["device"]))
    df = pd.DataFrame(rows, columns=["n", "train", "infer", "device"])

    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0] + 1.5, 3.0))
    for ax, col, title in zip(axes, ["train", "infer"],
                              ["Training time", "Inference time (20,000 reviews)"]):
        ax.plot(df["n"], df[col], color=GREEN, marker=MARKERS["tfidf"],
                label=f'{LABELS["tfidf"]} ({df["device"].iloc[0].upper()})')
        for x, y in zip(df["n"], df[col]):
            ax.annotate(f"{y:.1f}s", (x, y), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Training examples")
        ax.set_ylabel("Seconds")
        ax.set_title(title)
        ax.set_ylim(0, df[col].max() * 1.25)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "figures/slide7_cost_tfidf")


def slide7_cost_both():
    """Training and inference time, both models, hardware in the legend.

    The baseline ran on a CPU, DistilBERT on a Colab T4 GPU: this shows
    practical cost as measured, not a same-hardware speed comparison.
    Log y axis: the two models differ by about 15x in training time.
    """
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0] + 1.5, 3.2))
    for model, key in [("tfidf_logreg", "tfidf"), ("distilbert", "distilbert")]:
        rs = []
        for n in SIZES:
            with open(f"results/{model}_{n}.json") as f:
                rs.append(json.load(f))
        dev = rs[0]["device"].replace("cuda: ", "GPU ").replace("cpu", "CPU")
        for ax, col in zip(axes, ["train_time_sec", "inference_time_sec"]):
            ys = [r[col] for r in rs]
            ax.plot(SIZES, ys, color=COLORS[key], marker=MARKERS[key],
                    label=f"{LABELS[key]} ({dev})")
            for x, y in zip(SIZES, ys):
                ax.annotate(f"{y:.1f}s" if y < 10 else f"{y:.0f}s", (x, y),
                            textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=8,
                            color=COLORS[key])
    for ax, title in zip(axes, ["Training time",
                                "Inference time (20,000 reviews)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training examples")
        ax.set_ylabel("Seconds (log scale)")
        ax.set_title(title)
    for ax, ticks in zip(axes, [[1, 10, 100, 500], [10, 20, 50]]):
        ax.set_yticks(ticks, [f"{t}" for t in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "figures/slide7_cost")


# ---------------------------------------------------------------- slide 8
def slide8_error_categories():
    """Counts of hand-tagged categories in the 20-error sample (TF-IDF, 25k)."""
    apply_style()
    df = pd.read_csv("results/errors_tfidf_logreg_25000_tagged.csv")
    counts = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    unknown = set(df["category"].unique()) - set(CATEGORIES)
    if unknown:
        print("WARNING: categories not in the fixed list:", unknown)

    fig, ax = plt.subplots(figsize=FIG_FULL)
    y = np.arange(len(CATEGORIES))[::-1]
    ax.barh(y, counts.to_numpy(), color=GREEN)
    for yi, v in zip(y, counts.to_numpy()):
        ax.text(v + 0.1, yi, str(v), va="center")
    ax.set_yticks(y, CATEGORIES)
    ax.set_xlabel("Misclassified reviews")
    ax.set_title(f"{LABELS['tfidf']}: hand-tagged errors\n"
                 f"(random sample of {len(df)} of 1,861 errors, 25k model)")
    ax.set_xlim(0, counts.max() + 1)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "figures/slide8_error_categories")


# ---------------------------------------------------------------- slide 9
def slide9_review_length(words_per_token=0.75):
    """Histogram of test-review word counts with the approximate 256-token line.

    Needs A's load_test() (downloads IMDB the first time). The marker is an
    approximation: 256 wordpiece tokens is roughly 190 words, so reviews to
    the right of the line are probably truncated. B can replace this with an
    exact count using the real tokenizer.
    """
    from src.data import load_test

    apply_style()
    texts = load_test()["text"]
    words = np.array([len(t.split()) for t in texts])
    cutoff = 256 * words_per_token
    share = (words > cutoff).mean()

    fig, ax = plt.subplots(figsize=FIG_FULL)
    ax.hist(np.clip(words, 0, 1000), bins=60, color=C_TRAIN)
    ax.axvspan(cutoff, 1000, color=C_VAL, alpha=0.18, zorder=0)  # likely truncated
    ax.axvline(cutoff, color=C_TEST, linestyle="--", linewidth=2)
    ax.text(420, ax.get_ylim()[1] * 0.92,
            f"~256 tokens (~{cutoff:.0f} words)\n~{share:.0%} of reviews are longer",
            va="top", fontsize=9)
    ax.set_xlabel("Words per review (clipped at 1,000)")
    ax.set_ylabel("Test reviews")
    ax.set_title("Test-review length vs. the 256-token cutoff")
    fig.tight_layout()
    save(fig, "figures/slide9_review_length")
    print(f"median words: {np.median(words):.0f}; "
          f"share above ~{cutoff:.0f} words: {share:.1%}")


if __name__ == "__main__":
    slide3_split()
    slide5_tuning()
    slide7_cost_tfidf()
    slide7_cost_both()
    slide8_error_categories()
    slide9_review_length()