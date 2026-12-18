'''
Win rate vs eHYDRA: oracle (best-per-dataset, hindsight only) vs the single
best fixed config vs the thesis-reported default. Visualises the output of
check_feature_ablation_hindsight_selection.py.

Usage:
    python3 scripts/plotting/plot_feature_ablation_hindsight.py
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.plot_config import METHOD_COLOURS, apply_thesis_style

OUT_DIR = PROJECT_ROOT / "outputs" / "plots" / "feature_ablation"
THESIS_DEFAULT_N_SEGMENTS = 20
THESIS_DEFAULT_BACKGROUND = "fa_local_mean"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-dataset", default="outputs/saliency/feature_ablation_sensitivity_full128/fa_hindsight_selection.csv")
    parser.add_argument("--fixed-configs", default="outputs/saliency/feature_ablation_sensitivity_full128/fa_hindsight_selection_fixed_configs.csv")
    parser.add_argument("--out-path", default=str(OUT_DIR / "feature_ablation_hindsight.png"))
    args = parser.parse_args()

    apply_thesis_style()

    per_dataset = pd.read_csv(PROJECT_ROOT / args.per_dataset)
    fixed = pd.read_csv(PROJECT_ROOT / args.fixed_configs)

    oracle_win_rate = per_dataset["oracle_beats_hydra"].mean()
    best_fixed_row = fixed.loc[fixed["win_rate_vs_hydra"].idxmax()]
    default_row = fixed[(fixed.n_segments == THESIS_DEFAULT_N_SEGMENTS) & (fixed.background == THESIS_DEFAULT_BACKGROUND)].iloc[0]

    labels = [
        "Oracle\n(best per-dataset,\nhindsight only)",
        f"Best fixed config\n(n={int(best_fixed_row.n_segments)}, {best_fixed_row.background.replace('fa_', '')})",
        f"Thesis default\n(n={THESIS_DEFAULT_N_SEGMENTS}, {THESIS_DEFAULT_BACKGROUND.replace('fa_', '')})",
    ]
    values = [oracle_win_rate, best_fixed_row.win_rate_vs_hydra, default_row.win_rate_vs_hydra]
    colours = ["#888888", METHOD_COLOURS["feature_ablation"], "#D65F5F"]

    fig, ax = plt.subplots(figsize=(6.5, 5))
    bars = ax.bar(labels, values, color=colours, width=0.55, edgecolor="white", linewidth=0.8)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=10, fontweight="bold")

    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1.2, label="Chance (50%)")
    ax.set_ylim(0, max(values) + 0.12)
    ax.set_title("Feature Ablation's win over eHYDRA requires hindsight")
    ax.legend(fontsize=9, loc="upper right")

    ax.grid(False)
    ax.get_yaxis().set_visible(False)
    ax.spines["left"].set_visible(False)

    fig.text(0.01, -0.02,
          f"Feature Ablation vs eHYDRA, {len(per_dataset)} UCR datasets. Oracle = best Feature Ablation\n"
          f"config per dataset, chosen with knowledge of the outcome (not achievable in deployment).",
          fontsize=8, style="italic", ha="left")

    fig.tight_layout()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"-> {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()