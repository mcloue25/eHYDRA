'''
The combined Feature Ablation instability figure: eHYDRA as a flat line (no
hyperparameters to vary), Feature Ablation as a cloud across its own
segment-count x background configuration space. This is priority item #3 from
the eHYDRA journal-paper handoff -- "eHYDRA is a line. Feature Ablation is a
cloud that sometimes sits above the line and sometimes below it."

Two panels:
  (a) mean AUCS~_top vs n_segments, one line per background, eHYDRA flat
      reference line overlaid.
  (b) cost vs fidelity -- mean_time_s vs mean_aucs_top per grid cell, eHYDRA's
      own timing+fidelity point overlaid as a single marker. Skipped
      automatically if the grid summary has no mean_time_s column (i.e. it
      was generated before the timing instrumentation was added to
      classes/feature_ablation_sensitivity.py -- rerun with --force to add it).

Usage:
    python3 scripts/plotting/plot_feature_ablation_instability.py
    python3 scripts/plotting/plot_feature_ablation_instability.py \\
        --fa-grid-summary outputs/saliency/feature_ablation_sensitivity_full128/fa_sensitivity_grid_summary.csv \\
        --hydra-deletion-samples outputs/saliency/captum_comparison/captum_deletion_samples.csv
'''
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.plot_config import METHOD_COLOURS, apply_thesis_style

OUT_DIR = PROJECT_ROOT / "outputs" / "plots" / "feature_ablation"

# Distinct, colourblind-safe qualitative palette for the four background
# conditions -- these aren't in METHOD_COLOURS (that dict is keyed by method,
# not by Feature Ablation's own internal hyperparameter), so a small local
# palette is defined here instead of overloading it.
BACKGROUND_COLOURS: dict[str, str] = {
    "fa_zero": "#4878CF",
    "fa_global_mean": "#6ACC65",
    "fa_local_mean": "#D65F5F",
    "fa_train_centroid": "#B47CC7",
}
BACKGROUND_LABELS: dict[str, str] = {
    "fa_zero": "zero",
    "fa_global_mean": "global mean",
    "fa_local_mean": "local mean (thesis default)",
    "fa_train_centroid": "train centroid",
}


def load_hydra_reference(hydra_deletion_samples_path: Path, hydra_timing_samples_path: Path | None = None) -> dict:
    ''' eHYDRA's own mean aucs_top (from captum_deletion_samples.csv) and mean_time_s
        (from the SEPARATE captum_timing_samples.csv -- CaptumComparison writes timing
        to its own file, column 'explain_time_s', not merged into the deletion samples),
        for the flat reference line/point.
    '''
    df = pd.read_csv(hydra_deletion_samples_path)
    hydra = df[df.method == "hydra"]
    if hydra.empty:
        raise ValueError(f"No 'hydra' rows found in {hydra_deletion_samples_path}")
    ref = {"mean_aucs_top": hydra["aucs_top"].mean()}

    if hydra_timing_samples_path is not None and hydra_timing_samples_path.exists():
        timing_df = pd.read_csv(hydra_timing_samples_path)
        hydra_timing = timing_df[timing_df.method == "hydra"]
        if not hydra_timing.empty:
            ref["mean_time_s"] = hydra_timing["explain_time_s"].mean()
    elif hydra_timing_samples_path is not None:
        # fall back to the pre-aggregated captum_timing_summary.csv (same directory,
        # written by CaptumComparison.timing_summary) if the per-sample file is missing
        summary_path = hydra_timing_samples_path.with_name("captum_timing_summary.csv")
        if summary_path.exists():
            summary_df = pd.read_csv(summary_path)
            hydra_row = summary_df[summary_df.method == "hydra"]
            if not hydra_row.empty:
                ref["mean_time_s"] = float(hydra_row["mean_time_s"].iloc[0])
    return ref


def plot_grid_panel(ax, grid: pd.DataFrame, hydra_ref: dict):
    ''' Panel (a): mean AUCS~_top vs n_segments, one line per background, eHYDRA
        flat reference line overlaid.
    '''
    segment_counts = sorted(grid["n_segments"].unique())
    for bg_name, sub in grid.groupby("background"):
        sub = sub.set_index("n_segments").reindex(segment_counts)
        colour = BACKGROUND_COLOURS.get(bg_name, "#888888")
        label = BACKGROUND_LABELS.get(bg_name, bg_name)
        ax.plot(segment_counts, sub["mean_aucs_top"], marker="o", markersize=5,
                 color=colour, label=f"Feature Ablation ({label})", linewidth=1.6)

    ax.axhline(hydra_ref["mean_aucs_top"], color=METHOD_COLOURS["ehydra"], linewidth=2.4,
                linestyle="-", label="eHYDRA (no hyperparameters)", zorder=5)

    ax.set_xscale("log")
    ax.set_xticks(segment_counts)
    ax.set_xticklabels([str(n) for n in segment_counts])
    ax.set_xlabel("n_segments")
    ax.set_ylabel(r"Mean AUCS$\tilde{}_{top}$")
    ax.set_title("Faithfulness vs. segment count and background")
    ax.legend(fontsize=8, loc="best")


def plot_cost_fidelity_panel(ax, grid: pd.DataFrame, hydra_ref: dict):
    ''' Panel (b): mean_time_s vs mean_aucs_top per grid cell, eHYDRA's own
        timing+fidelity point overlaid.
    '''
    for bg_name, sub in grid.groupby("background"):
        colour = BACKGROUND_COLOURS.get(bg_name, "#888888")
        label = BACKGROUND_LABELS.get(bg_name, bg_name)
        ax.scatter(sub["mean_time_s"], sub["mean_aucs_top"], color=colour, s=45,
                    edgecolor="white", linewidth=0.6, label=f"Feature Ablation ({label})", zorder=3)
        for _, row in sub.iterrows():
            ax.annotate(f"n={int(row['n_segments'])}", (row["mean_time_s"], row["mean_aucs_top"]),
                         fontsize=6.5, color=colour, xytext=(3, 3), textcoords="offset points")

    if "mean_time_s" in hydra_ref:
        ax.scatter([hydra_ref["mean_time_s"]], [hydra_ref["mean_aucs_top"]], color=METHOD_COLOURS["ehydra"],
                    s=140, marker="*", edgecolor="white", linewidth=0.8, label="eHYDRA", zorder=5)

    ax.set_xlabel("Mean time per sample (s)")
    ax.set_ylabel(r"Mean AUCS$\tilde{}_{top}$")
    ax.set_title("Cost vs. fidelity")
    ax.legend(fontsize=8, loc="best")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fa-grid-summary", default="outputs/saliency/feature_ablation_sensitivity/fa_sensitivity_grid_summary.csv")
    parser.add_argument("--hydra-deletion-samples", default="outputs/saliency/captum_comparison/captum_deletion_samples.csv")
    parser.add_argument("--hydra-timing-samples", default="outputs/saliency/captum_comparison/captum_timing_samples.csv")
    parser.add_argument("--out-path", default=str(OUT_DIR / "feature_ablation_instability.png"))
    args = parser.parse_args()

    apply_thesis_style()

    grid = pd.read_csv(PROJECT_ROOT / args.fa_grid_summary)
    hydra_ref = load_hydra_reference(PROJECT_ROOT / args.hydra_deletion_samples, PROJECT_ROOT / args.hydra_timing_samples)
    if "mean_time_s" not in hydra_ref:
        print(f"[WARN] No eHYDRA timing found at {PROJECT_ROOT / args.hydra_timing_samples} -- "
              f"panel (b) will show the Feature Ablation grid but the eHYDRA reference point will be omitted.")

    has_timing = "mean_time_s" in grid.columns
    if not has_timing:
        print("[WARN] fa_grid_summary has no 'mean_time_s' column (sensitivity sweep was run before timing "
              "instrumentation was added). Panel (b) cost-vs-fidelity will be skipped. Rerun "
              "run_feature_ablation_sensitivity.py with --force to add timing.")

    n_panels = 2 if has_timing else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5.5))
    axes = [axes] if n_panels == 1 else list(axes)

    plot_grid_panel(axes[0], grid, hydra_ref)
    if has_timing:
        plot_cost_fidelity_panel(axes[1], grid, hydra_ref)

    fig.suptitle("eHYDRA is a line. Feature Ablation is a cloud.", fontsize=13, y=1.02)
    fig.tight_layout()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"-> {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()