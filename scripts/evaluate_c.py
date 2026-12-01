import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from shared.style import COLORS, LABELS, MARKERS, FIG_FULL, FIG_HALF, apply_style, save

# result-file model name -> style key
KEY = {"tfidf_logreg": "tfidf", "distilbert": "distilbert"}
SIZES = [500, 2000, 10000, 25000]


def load_results(model):
    rows = []
    for n in SIZES:
        try:
            with open(f"results/{model}_{n}.json") as f:
                rows.append(json.load(f))
        except FileNotFoundError:
            pass  # run not finished yet
    return pd.DataFrame(rows)


def plot_learning_curve(models=("tfidf_logreg", "distilbert")):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL[0], 2.8))
    for m in models:
        df = load_results(m)
        if df.empty:
            continue
        k = KEY[m]
        for ax, col in zip(axes, ["accuracy", "f1"]):
            ax.plot(df["train_size"], df[col], color=COLORS[k],
                    marker=MARKERS[k], label=LABELS[k])
    for ax, title in zip(axes, ["Accuracy", "F1 (positive class)"]):
        ax.set_xscale("log")
        ax.set_xlabel("Training examples")
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    save(fig, "figures/learning_curve")


def plot_confusion(model, n):
    apply_style()
    df = pd.read_csv(f"results/predictions/{model}_{n}.csv")
    cm = pd.crosstab(df["label"], df["pred"]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    cmap = LinearSegmentedColormap.from_list("m", ["white", COLORS[KEY[model]]])
    fig, ax = plt.subplots(figsize=FIG_HALF)
    ax.imshow(cm, cmap=cmap)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["neg", "pos"])
    ax.set_yticks([0, 1], ["neg", "pos"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(LABELS[KEY[model]])
    save(fig, f"figures/confusion_{model}_{n}")
    return cm


def sample_errors(model, n, k=20, seed=42):
    """k random misclassified test reviews with text, for hand-tagging."""
    from src.data import load_test  # A's loader; returns text and label columns
    test = load_test()
    df = pd.read_csv(f"results/predictions/{model}_{n}.csv")
    wrong = df[df["label"] != df["pred"]].sample(k, random_state=seed).copy()
    wrong["text"] = [test[int(i)]["text"] for i in wrong["test_idx"]]
    wrong["words"] = wrong["text"].str.split().str.len()
    wrong["category"] = ""  # fill in by hand
    wrong.to_csv(f"results/errors_{model}_{n}.csv", index=False)
    return wrong


def disagreement(n):
    """Join both models' test predictions at size n; count and save the cases
    where exactly one is right. Reads existing prediction files only."""
    a = pd.read_csv(f"results/predictions/tfidf_logreg_{n}.csv")
    b = pd.read_csv(f"results/predictions/distilbert_{n}.csv")
    d = a.merge(b, on="test_idx", suffixes=("_tfidf", "_distilbert"))
    assert len(d) == len(a) == len(b) and (d["label_tfidf"] == d["label_distilbert"]).all()
    d["label"] = d["label_tfidf"]
    t_ok, b_ok = d["pred_tfidf"] == d["label"], d["pred_distilbert"] == d["label"]
    counts = {"both right": int((t_ok & b_ok).sum()),
              "tfidf right, distilbert wrong": int((t_ok & ~b_ok).sum()),
              "distilbert right, tfidf wrong": int((~t_ok & b_ok).sum()),
              "both wrong": int((~t_ok & ~b_ok).sum())}
    cols = ["test_idx", "label", "pred_tfidf", "score_tfidf", "pred_distilbert", "score_distilbert"]
    d.loc[t_ok != b_ok, cols].to_csv(f"results/disagreements_{n}.csv", index=False)
    return counts


if __name__ == "__main__":
    plot_learning_curve()
    for m in KEY:
        print(m, plot_confusion(m, 25000).tolist())
    # TF-IDF sample already exists and is hand-tagged; do not overwrite it.
    print(sample_errors("distilbert", 25000)[["test_idx", "label", "pred", "words"]])
    print(disagreement(25000))