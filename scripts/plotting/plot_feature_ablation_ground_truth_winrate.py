'''
Grouped bar chart: eHYDRA's win rate against the full Feature Ablation grid
(all 20 configs), per synthetic cluster, for direction (cosine_similarity)
vs. region (topk10_iou). Visualises the output of
compare_feature_ablation_ground_truth_to_hydra.py, and is the figure for the
"right region, wrong sign" finding: eHYDRA wins on direction almost
everywhere, but Feature Ablation frequently wins on region overlap alone.

Usage:
    python3 scripts/plotting/plot_feature_ablation_ground_truth_winrate.py
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.plot_config import METHOD_COLOURS, apply_thesis_style

OUT_DIR = PROJECT_ROOT / "outputs" / "plots" / "feature_ablation"

CLUSTER_LABELS = {
    "high_frequency": "High-frequency",
    "short_rough": "Short/rough",
    "smooth": "Smooth",
    "spiky": "Spiky",
}
METRIC_LABELS = {
    "cosine_similarity": "Direction\n(cosine similarity)",
    "topk10_iou": "Region\n(top-10% IoU)",
}
METRIC_COLOURS = {
    "cosine_similarity": METHOD_COLOURS["ehydra"],
    "topk10_iou": METHOD_COLOURS["feature_ablation"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparison-csv", default="data/synthetic_dataset/ground_truth_evaluation/fa_vs_hydra_ground_truth.csv")
    parser.add_argument("--metrics", nargs="*", default=["cosine_similarity", "topk10_iou"])
    parser.add_argument("--clusters", nargs="*", default=["high_frequency", "short_rough", "smooth", "spiky"])
    parser.add_argument("--out-path", default=str(OUT_DIR / "feature_ablation_ground_truth_winrate.png"))
    args = parser.parse_args()

    apply_thesis_style()

    df = pd.read_csv(PROJECT_ROOT / args.comparison_csv)
    win_rates = df.groupby(["cluster", "metric"])["hydra_wins"].mean().unstack("metric")
    win_rates = win_rates.reindex(index=args.clusters, columns=args.metrics)

    n_clusters = len(args.clusters)
    n_metrics = len(args.metrics)
    x = np.arange(n_clusters)
    width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for i, metric in enumerate(args.metrics):
        offset = (i - (n_metrics - 1) / 2) * width
        values = win_rates[metric].values
        bars = ax.bar(x + offset, values, width=width, label=METRIC_LABELS.get(metric, metric),
                       color=METRIC_COLOURS.get(metric, f"C{i}"), edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)

    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([CLUSTER_LABELS.get(c, c) for c in args.clusters])
    ax.set_ylim(0, 1.12)
    ax.set_title("eHYDRA wins on direction; Feature Ablation often wins on region alone")
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(0.9, 0.9), ncol=1, borderaxespad=0)

    ax.grid(False)
    ax.get_yaxis().set_visible(False)
    ax.spines["left"].set_visible(False)

    fig.text(0.01, -0.03,
              "Synthetic ground-truth clusters, all 20 (n\\_segments x background) Feature Ablation configs per cluster.",
              fontsize=8, style="italic", ha="left")

    fig.tight_layout()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"-> {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()