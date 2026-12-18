#!/usr/bin/env python3
'''
Score-drop heatmaps by signal-morphology cluster and masking strategy: one panel per masking
fraction (5%, 10%, 20%), rows are clusters, columns are top / random / bottom saliency masking,
with one colour scale shared across the three panels. Cluster names appear on the left-most
panel only; the panels sit on a fixed grid so all three heatmaps have identical size.

Run it with no arguments:
    python3 scripts/plotting/plot_cluster_score_drop_heatmap.py

Which results are plotted is set by RUN_DIR below (edit that one line, or pass --run-dir).
Data are taken from, in order:
    1. <RUN_DIR>/analysis/combined_saliency_summary_with_clusters.csv   (output of `main.py analyse-saliency`)
    2. <RUN_DIR>/analysis/combined_saliency_summary.csv
    3. <RUN_DIR>/per_dataset/<model>_summary_<dataset>.csv   (read directly, no combine step needed)
Clusters are attached from the cluster CSV if the summary does not already carry them.
Dataset-level rows are averaged to one value per cluster / fraction / mode.

Output: outputs/plots/core_faithfulness/mean_score_drop_by_cluster.png
'''
from pathlib import Path
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.globals_config import MODE_ORDER, CLUSTER_NAMES
from utils.plot_config import MODE_LABELS, CLUSTER_SHORT, apply_thesis_style

# ---- edit these two lines to change which results are plotted and where the figure goes ----
RUN_DIR = "outputs/saliency/full_rerun_20260619_1518"
OUTPUT_DIR = "outputs/plots/core_faithfulness"
CMAP = "coolwarm"  # sequential and single-hue: the score drop is a magnitude, so a diverging map (coolwarm) would imply a midpoint that does not exist
# --------------------------------------------------------------------------------------------

CLUSTER_CSV_CANDIDATES = [
    "outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv",
    "outputs/clustering/csv/ucr_dataset_clusters_k4.csv",
]
FRACTIONS_TO_PLOT = [0.05, 0.10, 0.20]
COLUMN_LABELS = {
    "mean_score_drop": "Mean score drop",
    "mean_bounded_relative_score_drop": "Mean bounded relative score drop",
}


def resolve(path):
    ''' Relative paths are tried from the current directory first, then from the project root
    '''
    path = Path(path)
    if path.is_absolute() or (Path.cwd() / path).exists():
        return path if path.is_absolute() else Path.cwd() / path
    return PROJECT_ROOT / path


def load_summary(run_dir, model):
    ''' Dataset-level summary rows for this run, from the analysis output if it exists, else straight from per_dataset/
    '''
    run_dir = resolve(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}. Edit RUN_DIR at the top of this script or pass --run-dir.")
    for name in ("combined_saliency_summary_with_clusters.csv", "combined_saliency_summary.csv"):
        path = run_dir / "analysis" / name
        if path.exists():
            print(f"[INFO] Reading {path}")
            return pd.read_csv(path)
    files = sorted((run_dir / "per_dataset").glob(f"{model.lower()}_summary_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No results found in {run_dir}: neither analysis/combined_saliency_summary*.csv nor "
            f"per_dataset/{model.lower()}_summary_*.csv. Check RUN_DIR."
        )
    print(f"[INFO] Reading {len(files)} per-dataset files from {run_dir / 'per_dataset'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def attach_clusters(df):
    ''' Merge the cluster labels onto a summary that does not have them yet
    '''
    for rel in CLUSTER_CSV_CANDIDATES:
        path = resolve(rel)
        if path.exists():
            merged = df.merge(pd.read_csv(path)[["dataset", "cluster"]], on="dataset", how="left")
            print(f"[INFO] Attached clusters from {path} ({merged['cluster'].notna().mean():.0%} of rows matched)")
            return merged
    raise FileNotFoundError("The results have no 'cluster' column and no cluster CSV was found. Looked for: "
                            + ", ".join(str(resolve(r)) for r in CLUSTER_CSV_CANDIDATES) + ". `python main.py cluster` creates one.")


def load_cluster_summary(run_dir, model, score_column):
    df = load_summary(run_dir, model)
    if "cluster" not in df.columns:
        df = attach_clusters(df)
    required = {"model", "fraction", "mode", "cluster", score_column}
    missing = required - set(df.columns)
    if missing:
        hint = " Run `python main.py analyse-saliency` to add the bounded column." if score_column.startswith("mean_bounded") else ""
        raise KeyError(f"Results are missing required columns: {sorted(missing)} (found: {sorted(df.columns)}).{hint}")
    n_datasets = df[df["model"].astype(str).str.upper() == model.upper()].groupby("cluster")["dataset"].nunique() if "dataset" in df.columns else None
    summary = df.groupby(["model", "fraction", "mode", "cluster"], as_index=False).agg(value=(score_column, "mean"))
    return summary, n_datasets


def plot_cluster_score_drop_heatmap(run_dir=RUN_DIR, output_dir=OUTPUT_DIR, score_column="mean_score_drop", model="HYDRA",
                                    stem="mean_score_drop_by_cluster", title=False, save_pdf=False, cmap=CMAP):
    apply_thesis_style()
    plt.rcParams["mathtext.fontset"] = "dejavuserif"  # the n=... in the row labels should match the serif text
    summary, n_datasets = load_cluster_summary(run_dir, model, score_column)
    summary = summary[summary["model"].astype(str).str.upper() == model.upper()]
    cluster_ids = sorted(CLUSTER_NAMES)
    cluster_name_order = [CLUSTER_NAMES[c] for c in cluster_ids]
    metric_label = COLUMN_LABELS.get(score_column, score_column)

    # compact row labels with the number of datasets per cluster, as in the paper's tables
    row_labels = []
    for cid in cluster_ids:
        label = CLUSTER_SHORT.get(CLUSTER_NAMES[cid], CLUSTER_NAMES[cid])
        if n_datasets is not None and cid in n_datasets.index:
            label += f" ($n{{=}}{int(n_datasets[cid])}$)"
        row_labels.append(label)

    in_scope = summary[summary["fraction"].apply(lambda f: np.isclose(f, FRACTIONS_TO_PLOT).any())]
    if in_scope.empty:
        raise ValueError(f"No {model} rows found for fractions {FRACTIONS_TO_PLOT}.")
    # sequential scale anchored at zero (no effect), unless some cells are negative
    vmin, vmax = min(0.0, in_scope["value"].min()), in_scope["value"].max()

    # fixed grid: equal-width panels, left margin reserved for the row labels, colourbar in its own axis
    # (no sharey: clearing the y-ticks of panels 2 and 3 would clear the shared axis, and panel 1's labels with it)
    # sized close to its final column width so the text stays legible when included at full width
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    fig.subplots_adjust(left=0.205, right=0.885, bottom=0.17, top=0.86, wspace=0.07)
    cbar_ax = fig.add_axes([0.905, 0.17, 0.014, 0.69])

    for i, (ax, frac) in enumerate(zip(axes, FRACTIONS_TO_PLOT)):
        is_first, is_last = i == 0, i == len(axes) - 1
        df = summary[np.isclose(summary["fraction"], frac)].copy()
        df["cluster_name"] = pd.Categorical(df["cluster"].map(CLUSTER_NAMES), categories=cluster_name_order, ordered=True)
        df["mode"] = pd.Categorical(df["mode"], categories=MODE_ORDER, ordered=True)
        pivot = (df.pivot(index="cluster_name", columns="mode", values="value")
                   .reindex(index=cluster_name_order, columns=MODE_ORDER))

        sns.heatmap(pivot, annot=True, fmt=".2f", cmap=cmap, vmin=vmin, vmax=vmax,
                    linewidths=0.8, linecolor="white", annot_kws={"fontsize": 8.5},
                    cbar=is_last, cbar_ax=cbar_ax if is_last else None,
                    cbar_kws={"label": metric_label} if is_last else None,
                    yticklabels=is_first, ax=ax)

        ax.grid(False)  # the shared thesis style turns the grid on, which would draw over the cells
        ax.tick_params(length=0)
        ax.set_title(f"{int(round(frac * 100))}% masking", fontsize=9.5, pad=6)
        ax.set_xlabel("")
        ax.set_xticklabels([MODE_LABELS[m] for m in MODE_ORDER], rotation=0, fontsize=8.5)
        ax.set_ylabel("Cluster" if is_first else "", fontsize=9.5)
        if is_first:
            ax.set_yticklabels(row_labels, rotation=0, va="center", fontsize=8.5)

    cbar = axes[-1].collections[0].colorbar
    cbar.outline.set_visible(False)
    cbar.ax.grid(False)
    cbar.ax.tick_params(length=0, labelsize=8)
    cbar.set_label(metric_label, fontsize=9)
    # fig.supxlabel("Saliency-guided masking strategy", fontsize=9.5, y=0.045)
    if title:
        fig.suptitle(f"{model}: {metric_label} by cluster and masking strategy", fontsize=11, y=0.99)

    output_dir = resolve(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"-> {png_path}")
    if save_pdf:
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"-> {pdf_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=RUN_DIR, help=f"Saliency run folder (default: {RUN_DIR})")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help=f"Where the figure is written (default: {OUTPUT_DIR})")
    parser.add_argument("--score-column", default="mean_score_drop", choices=sorted(COLUMN_LABELS),
                        help="Which score-drop column to plot (default: raw mean score drop)")
    parser.add_argument("--model", default="HYDRA")
    parser.add_argument("--stem", default="mean_score_drop_by_cluster", help="Output file name without extension")
    parser.add_argument("--title", action="store_true", help="Add a figure title (off by default, the LaTeX caption carries it)")
    parser.add_argument("--cmap", default=CMAP, help=f"Matplotlib/seaborn colour map (default: {CMAP})")
    parser.add_argument("--pdf", action="store_true", help="Also write a vector PDF")
    args = parser.parse_args()
    plot_cluster_score_drop_heatmap(args.run_dir, args.output_dir, score_column=args.score_column, model=args.model,
                                    stem=args.stem, title=args.title, save_pdf=args.pdf, cmap=args.cmap)


if __name__ == "__main__":
    main()