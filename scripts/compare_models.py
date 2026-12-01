"""Head-to-head comparison of TF-IDF + LR and DistilBERT on the 20,000 test reviews.

Run from the repo root:  py -m scripts.compare_models

Needs results/predictions/{tfidf_logreg,distilbert}_<n>.csv for all four sizes.
Writes:
  figures/accuracy_by_length.(pdf|png)
  results/errors_distilbert_25000.csv      20 random DistilBERT errors (tag by hand)
  results/disagreement_sample_25000.csv          10 reviews where the models disagree (tag by hand)

McNemar's exact test: among reviews where exactly one model is right, if the
models were equally good each would win about half of them. The p-value is a
two-sided binomial test on those counts. It says whether the gap is bigger than
luck would produce on THIS test set; it does not account for run-to-run
variation in training (we have one run per size).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

from shared.style import COLORS, LABELS, FIG_FULL, apply_style, save

SIZES = [500, 2000, 10000, 25000]
A, B = "tfidf_logreg", "distilbert"
KEY = {A: "tfidf", B: "distilbert"}
CUTOFF_WORDS = 192  # ~256 tokens, approximate (see slide 9)


def load_preds(model, n):
    return pd.read_csv(f"results/predictions/{model}_{n}.csv")


def paired(n):
    a, b = load_preds(A, n), load_preds(B, n)
    assert (a["label"].values == b["label"].values).all(), "different test labels"
    df = pd.DataFrame({"test_idx": a["test_idx"], "label": a["label"],
                       "pred_tfidf": a["pred"], "pred_bert": b["pred"],
                       "score_tfidf": a["score"], "score_bert": b["score"]})
    df["tfidf_ok"] = df["pred_tfidf"] == df["label"]
    df["bert_ok"] = df["pred_bert"] == df["label"]
    return df


def gap_and_mcnemar():
    rows = []
    for n in SIZES:
        d = paired(n)
        only_tfidf = int((d.tfidf_ok & ~d.bert_ok).sum())  # TF-IDF right, DistilBERT wrong
        only_bert = int((~d.tfidf_ok & d.bert_ok).sum())
        p = binomtest(min(only_tfidf, only_bert), only_tfidf + only_bert, 0.5).pvalue
        rows.append({"train_size": n,
                     "tfidf_acc": d.tfidf_ok.mean(), "bert_acc": d.bert_ok.mean(),
                     "gap_pts": 100 * (d.bert_ok.mean() - d.tfidf_ok.mean()),
                     "only_tfidf_right": only_tfidf, "only_bert_right": only_bert,
                     "mcnemar_p": p})
    out = pd.DataFrame(rows)
    print("\n== Accuracy gap and McNemar's exact test ==")
    print(out.to_string(index=False, formatters={
        "tfidf_acc": "{:.4f}".format, "bert_acc": "{:.4f}".format,
        "gap_pts": "{:+.2f}".format, "mcnemar_p": "{:.2e}".format}))
    return out


def agreement(n=25000):
    d = paired(n)
    t = pd.Series({
        "both right": int((d.tfidf_ok & d.bert_ok).sum()),
        "both wrong": int((~d.tfidf_ok & ~d.bert_ok).sum()),
        "only DistilBERT right": int((~d.tfidf_ok & d.bert_ok).sum()),
        "only TF-IDF right": int((d.tfidf_ok & ~d.bert_ok).sum()),
    })
    print(f"\n== Agreement at {n:,} training examples (20,000 test reviews) ==")
    print(t.to_string())
    return d


def attach_text(df):
    from src.data import load_test  # A's loader; row i of load_test() is test_idx i
    texts = load_test()["text"]
    df = df.copy()
    df["text"] = [texts[int(i)] for i in df["test_idx"]]
    df["words"] = df["text"].str.split().str.len()
    return df


def by_length(d):
    d = attach_text(d)
    edges = [0, 100, CUTOFF_WORDS, 300, np.inf]
    labels = ["<100", f"100-{CUTOFF_WORDS}", f"{CUTOFF_WORDS}-300", "300+"]
    d["bin"] = pd.cut(d["words"], bins=edges, labels=labels, right=False)
    g = d.groupby("bin", observed=True).agg(n=("label", "size"),
                                            tfidf=("tfidf_ok", "mean"),
                                            bert=("bert_ok", "mean"))
    g["gap_pts"] = 100 * (g["bert"] - g["tfidf"])
    print("\n== Accuracy by review length (words), 25,000-example models ==")
    print(g.to_string(formatters={"tfidf": "{:.4f}".format, "bert": "{:.4f}".format,
                                  "gap_pts": "{:+.2f}".format}))

    apply_style()
    fig, ax = plt.subplots(figsize=FIG_FULL)
    x = np.arange(len(g)); w = 0.38
    ax.bar(x - w / 2, g["tfidf"], w, color=COLORS["tfidf"], label=LABELS["tfidf"])
    ax.bar(x + w / 2, g["bert"], w, color=COLORS["distilbert"], label=LABELS["distilbert"])
    ax.set_xticks(x, [f"{l}\n(n={n:,})" for l, n in zip(g.index, g["n"])])
    ax.set_ylim(min(g["tfidf"].min(), g["bert"].min()) - 0.03, 1.0)
    ax.set_xlabel("Words per review")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy by review length (25,000-example models)")
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "figures/accuracy_by_length")
    return d


def error_samples(d, seed=42):
    # 20 random DistilBERT errors, same method as the TF-IDF sample
    errs = d[~d.bert_ok].sample(20, random_state=seed).copy()
    errs["category"] = ""
    errs[["test_idx", "label", "pred_bert", "score_bert", "text", "words", "category"]] \
        .rename(columns={"pred_bert": "pred", "score_bert": "score"}) \
        .to_csv("results/errors_distilbert_25000.csv", index=False)

    # 10 disagreements: 5 where only DistilBERT is right, 5 where only TF-IDF is right
    only_b = d[~d.tfidf_ok & d.bert_ok].sample(5, random_state=seed)
    only_t = d[d.tfidf_ok & ~d.bert_ok].sample(5, random_state=seed)
    dis = pd.concat([only_b.assign(who_right="DistilBERT"), only_t.assign(who_right="TF-IDF")])
    dis["category"] = ""
    dis[["test_idx", "label", "pred_tfidf", "pred_bert", "who_right", "text", "words", "category"]] \
        .to_csv("results/disagreement_sample_25000.csv", index=False)
    print("\nwrote results/errors_distilbert_25000.csv and results/disagreement_sample_25000.csv "
          "(copy to *_tagged.csv before tagging by hand)")


if __name__ == "__main__":
    gap_and_mcnemar()
    d = agreement(25000)
    d = by_length(d)
    error_samples(d)