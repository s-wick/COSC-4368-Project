# figures/style.py
import matplotlib.pyplot as plt
import os

# One color per model. Used in every plot and slide.
COLORS = {
    "tfidf": "#2A9D5C",       # green
    "distilbert": "#5B2A86",  # purple
}
LABELS = {
    "tfidf": "TF-IDF + LR",
    "distilbert": "DistilBERT",
}
MARKERS = {"tfidf": "o", "distilbert": "s"}  # shape also differs, so it works in grayscale

# Sizes in inches. A NeurIPS/ICLR text column is about 5.5 in wide.
FIG_FULL = (5.5, 3.2)   # full width
FIG_HALF = (2.7, 2.4)   # half width, e.g. one confusion matrix
FIG_SLIDE = (8, 4.5)    # for slides

def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,  
    })

def save(fig, name):
    """Save as PDF into figures/ (paper) and PNG (slides)."""
    os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
    fig.savefig(f"{name}.pdf")
    fig.savefig(f"{name}.png", dpi=200)