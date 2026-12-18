#!/usr/bin/env python3
"""
Cost-versus-fidelity scatter for the comparison section of the paper: mean AUCS~_top
(faithfulness) against median per-sample explanation time (cost, log scale), one point per
method, full 128-dataset archive.

Data: by default the values transcribed from the paper's tables are used (FALLBACK below),
so the figure matches the tables exactly. To plot a saved run instead, pass --run-dir, which
reads
    <run-dir>/captum_deletion_summary.csv   (method, mean_aucs_top)
    <run-dir>/captum_timing_summary.csv     (method, median_time_s)
Note that a re-run's CSVs can differ from the tables, so check the two agree before using --run-dir.

Design choices (journal figure, designed at roughly final column width):
  * Dashed reference lines through eHYDRA split the plane into four trade-off regions
    (faster / slower x more / less faithful), so the figure shows directly which methods
    beat eHYDRA on cost, on fidelity, on both or on neither.
  * Colour is the method colour used in every other figure of the paper; marker shape
    encodes whether the method needs explanation-time configuration (background, baseline
    or coalition sampling).
  * Labels are placed by hand (no adjustText dependency), so the layout is reproducible.
  * No title (the LaTeX caption carries it) and no gridlines.
  * Times below 1 ms (MrSQM) are drawn at 1 ms and labelled "<1 ms", as in the paper's tables.

Usage:
    python3 scripts/plotting/plot_cost_vs_fidelity.py
    python3 scripts/plotting/plot_cost_vs_fidelity.py --run-dir outputs/saliency/captum_comparison_tshap_full128   # from a saved run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.plot_config import METHOD_COLOURS, METHOD_LABELS, apply_thesis_style

OUT_PATH = PROJECT_ROOT / "outputs" / "plots" / "complexity" / "cost_vs_fidelity.png"

TIME_FLOOR = 1e-3  # seconds; anything faster is drawn here and labelled "<1 ms"

# method key in the result CSVs, and whether it needs explanation-time configuration
METHODS = {
    "hydra": False,              # eHYDRA
    "mrsqm": False,
    "feature_ablation": True,    # segment count + baseline
    "shapley_sampling": True,    # coalition sampling + baseline
    "tshap_zero": True,          # background
    "tshap_centroid": True,
    "tshap_train": True,
}
# the result CSVs key eHYDRA as "hydra" while plot_config keys it as "ehydra"
TO_CFG = {"hydra": "ehydra"}

# default data: (median time_s, mean AUCS~_top) transcribed from the paper's tables
FALLBACK = {
    "hydra": (0.0239, 0.357), "mrsqm": (0.001, 0.246), "feature_ablation": (0.0401, 0.363),
    "shapley_sampling": (0.8507, 0.370), "tshap_zero": (0.0142, 0.366),
    "tshap_centroid": (0.0139, 0.407), "tshap_train": (0.8305, 0.423),
}

# hand-placed labels: offset (points) from the marker, alignment, optional text override
LABELS = {
    "hydra":            dict(dx=0,  dy=-12, ha="center", va="top",    bold=True),
    "feature_ablation": dict(dx=9,  dy=0,   ha="left",   va="center"),
    "shapley_sampling": dict(dx=9,  dy=0,   ha="left",   va="center", text="Shapley\nSampling"),
    "tshap_zero":       dict(dx=-9, dy=0,   ha="right",  va="center"),
    "tshap_centroid":   dict(dx=-9, dy=0,   ha="right",  va="center"),
    "tshap_train":      dict(dx=0,  dy=9,   ha="center", va="bottom"),
    "mrsqm":            dict(dx=9,  dy=0,   ha="left",   va="center", text="MrSQM (<1 ms)"),
}


def load_points(run_dir: Path) -> dict[str, tuple[float, float]]:
    ''' (median time, mean AUCS~_top) per method read from a saved run directory
    '''
    dele_path = run_dir / "captum_deletion_summary.csv"
    time_path = run_dir / "captum_timing_summary.csv"
    if not (dele_path.exists() and time_path.exists()):
        raise SystemExit(f"[ERROR] {run_dir} is missing captum_deletion_summary.csv and/or captum_timing_summary.csv")
    dele = pd.read_csv(dele_path).set_index("method")
    tim = pd.read_csv(time_path).set_index("method")
    points = {}
    for key in METHODS:
        if key in dele.index and key in tim.index:
            points[key] = (float(tim.loc[key, "median_time_s"]), float(dele.loc[key, "mean_aucs_top"]))
        else:
            print(f"[WARN] method '{key}' missing from {run_dir}, not plotted")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=None, help="Optional saved run to plot instead of the paper's values.")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()

    apply_thesis_style()
    points = load_points(Path(args.run_dir)) if args.run_dir else dict(FALLBACK)
    ref_t, ref_y = points["hydra"]

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    xlim, ylim = (6e-4, 3.5), (0.20, 0.47)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # reference lines through eHYDRA, and the four trade-off regions they define
    ax.axvline(ref_t, color="#BBBBBB", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.axhline(ref_y, color="#BBBBBB", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    corner = dict(fontsize=7.5, style="italic", color="#8C8C8C", transform=ax.transAxes)
    ax.text(0.02, 0.965, "faster, more faithful", ha="left", va="top", **corner)
    ax.text(0.98, 0.965, "slower, more faithful", ha="right", va="top", **corner)
    ax.text(0.02, 0.035, "faster, less faithful", ha="left", va="bottom", **corner)
    ax.text(0.98, 0.035, "slower, less faithful", ha="right", va="bottom", **corner)

    for key, (t, y) in points.items():
        cfg = TO_CFG.get(key, key)
        colour = METHOD_COLOURS.get(cfg, "#AAAAAA")
        is_ehydra = key == "hydra"
        needs_config = METHODS[key]
        t_plot = max(t, TIME_FLOOR)
        ax.scatter(t_plot, y, s=95 if is_ehydra else 62, marker="o" if needs_config else "s",
                   color=colour, edgecolor="white", linewidth=0.9, zorder=4)
        spec = LABELS[key]
        text = spec.get("text", METHOD_LABELS.get(cfg, cfg))
        ax.annotate(text, xy=(t_plot, y), xytext=(spec["dx"], spec["dy"]), textcoords="offset points",
                    ha=spec["ha"], va=spec["va"], fontsize=8.5, color=colour,
                    fontweight="bold" if spec.get("bold") else "normal", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=[2, 5], numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="both", labelsize=8.5)
    ax.set_xlabel("Median explanation time per sample (s, log scale)", fontsize=9.5)
    ax.set_ylabel(r"Mean $\widetilde{\mathrm{AUCS}}_{\mathrm{top}}$", fontsize=9.5)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markersize=7,
               label="No explanation-time configuration"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=7,
               label="Requires background, baseline or coalition sampling"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8,
               handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"-> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()