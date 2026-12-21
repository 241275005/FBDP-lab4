import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output")
    parser.add_argument("--figure", default="docs/roc_pr.png")
    a = parser.parse_args()
    data = Path(a.output)
    m = json.loads((data / "metrics.json").read_text())
    pts = json.loads((data / "curves.json").read_text())
    fpr = [p["FPR"] for p in pts]
    tpr = [p["TPR"] for p in pts]
    prec = [p["Precision"] for p in pts]
    baseline = m["test_class_counts"]["1"] / m["test_count"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    ax[0].plot(fpr, tpr, color="#166b92", lw=2, label=f"AUC = {m['ROC_AUC']:.4f}")
    ax[0].plot([0, 1], [0, 1], "--", color="#777777", label="Random baseline")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].plot(tpr, prec, color="#166b92", lw=2, label=f"AUC = {m['PR_AUC']:.4f}")
    ax[1].axhline(baseline, ls="--", color="#777777", label=f"Positive rate = {baseline:.4f}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", xlim=(0,1), ylim=(0,1.02))
    for subplot in ax:
        subplot.grid(alpha=0.2)
        subplot.legend(loc="best")
    Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
