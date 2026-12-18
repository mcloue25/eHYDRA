'''
Paired significance testing: eHYDRA vs each Feature Ablation (n_segments,
background) config, on the same test samples, same metric (aucs_top).

Same logic as compare_methods_significance.py (Wilcoxon signed-rank, paired on
sample id), applied to the Feature Ablation sensitivity grid instead of the
TSHAP method+background conditions. Answers: "in how many of the 20 grid
cells is eHYDRA statistically indistinguishable from Feature Ablation, and in
how many is it significantly better/worse?" -- turns the grid chart into a
p-value table.

Requires two prior runs, matched on the SAME dataset list:
    python scripts/tscaptum/run_captum_comparison.py --datasets-per-cluster 10 --no-tshap --no-mrsqm
    python scripts/analysis/run_feature_ablation_sensitivity.py --datasets-per-cluster 10
(or --all-datasets on both, for the full archive -- just keep them matched)

Usage:
    python3 scripts/analysis/test_feature_ablation_significance.py
    python3 scripts/analysis/test_feature_ablation_significance.py --alpha 0.01
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def paired_test(hydra_vals, other_vals):
    ''' Wilcoxon signed-rank test, hydra vs other, on paired same-sample values.
        Identical logic to compare_methods_significance.paired_test.
    '''
    hydra_vals = np.asarray(hydra_vals, dtype=float)
    other_vals = np.asarray(other_vals, dtype=float)

    valid = ~(np.isnan(hydra_vals) | np.isnan(other_vals))
    n_nan_dropped = int((~valid).sum())
    hydra_vals, other_vals = hydra_vals[valid], other_vals[valid]

    diffs = hydra_vals - other_vals
    n_wins = int((diffs > 0).sum())
    n_ties = int((diffs == 0).sum())
    n_compared = len(diffs) - n_ties

    if n_compared == 0:
        return {"mean_diff": np.nan, "hydra_wins": n_wins, "n_compared": n_compared, "p_value": np.nan, "n_nan_dropped": n_nan_dropped}

    try:
        _, p = stats.wilcoxon(hydra_vals, other_vals)
    except ValueError:
        p = np.nan  # e.g. all remaining differences are zero

    return {
        "mean_diff": float(np.mean(diffs)),
        "hydra_wins": n_wins,
        "n_compared": n_compared,
        "p_value": p,
        "n_nan_dropped": n_nan_dropped,
    }


def load_hydra_samples(captum_output_dir: Path) -> pd.DataFrame:
    ''' Loads eHYDRA's per-sample aucs_top from a CaptumComparison run
        (captum_deletion_samples.csv), keyed on (dataset, sample_idx).
    '''
    path = captum_output_dir / "captum_deletion_samples.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/tscaptum/run_captum_comparison.py "
            "on the same dataset list first (see module docstring)."
        )
    df = pd.read_csv(path)
    hydra = df[df.method == "hydra"][["dataset", "sample_idx", "aucs_top"]].rename(columns={"aucs_top": "hydra_aucs_top"})
    return hydra


def load_fa_grid_samples(fa_output_dir: Path) -> pd.DataFrame:
    ''' Loads the Feature Ablation grid's per-sample aucs_top
        (fa_sensitivity_deletion_samples.csv), one row per (dataset, sample_idx, n_segments, background).
    '''
    path = fa_output_dir / "fa_sensitivity_deletion_samples.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/analysis/run_feature_ablation_sensitivity.py "
            "on the same dataset list first (see module docstring)."
        )
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captum-output-dir", default="outputs/saliency/captum_comparison")
    parser.add_argument("--fa-output-dir", default="outputs/saliency/feature_ablation_sensitivity")
    parser.add_argument("--out-path", default=None, help="Defaults to <fa-output-dir>/fa_significance_vs_hydra.csv")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    hydra = load_hydra_samples(PROJECT_ROOT / args.captum_output_dir)
    fa_grid = load_fa_grid_samples(PROJECT_ROOT / args.fa_output_dir)

    merged = fa_grid.merge(hydra, on=["dataset", "sample_idx"], how="inner")
    n_dropped = len(fa_grid) - len(merged)
    if n_dropped > 0:
        print(f"[WARN] {n_dropped} Feature Ablation rows had no matching eHYDRA sample "
              f"(dataset/sample_idx mismatch between the two runs) and were dropped. "
              f"Make sure both runs used the same dataset list and --max-samples-per-dataset / --seed.")

    rows = []
    for (n_segments, background), sub in merged.groupby(["n_segments", "background"]):
        result = paired_test(sub["hydra_aucs_top"].values, sub["aucs_top"].values)
        rows.append({
            "n_segments": n_segments,
            "background": background,
            "comparison": f"hydra vs feature_ablation(n_segments={n_segments}, background={background})",
            **result,
        })

    combined = pd.DataFrame(rows).sort_values(["n_segments", "background"]).reset_index(drop=True)
    combined["significant"] = combined["p_value"] < args.alpha
    combined["hydra_win_rate"] = combined["hydra_wins"] / combined["n_compared"]

    pd.set_option("display.width", 160)
    print("\nPaired Wilcoxon test: eHYDRA vs each Feature Ablation grid config (metric: aucs_top)")
    print(combined[["n_segments", "background", "mean_diff", "hydra_win_rate", "n_compared", "n_nan_dropped", "p_value", "significant"]]
          .round(4).to_string(index=False))

    n_hydra_sig_better = int(((combined.significant) & (combined.mean_diff > 0)).sum())
    n_hydra_sig_worse = int(((combined.significant) & (combined.mean_diff < 0)).sum())
    n_indistinguishable = int((~combined.significant).sum())
    print(f"\nOf {len(combined)} grid configs: eHYDRA significantly better in {n_hydra_sig_better}, "
          f"significantly worse in {n_hydra_sig_worse}, statistically indistinguishable in {n_indistinguishable} "
          f"(alpha={args.alpha}).")

    out_path = Path(args.out_path) if args.out_path else (PROJECT_ROOT / args.fa_output_dir / "fa_significance_vs_hydra.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
