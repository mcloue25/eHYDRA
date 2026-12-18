'''
Formalises the eHYDRA-vs-Feature-Ablation synthetic ground-truth comparison:
for every cluster and every (n_segments, background) grid config, does
eHYDRA's fixed value beat Feature Ablation's, per metric?

Reads:
  - eHYDRA's per-cluster reference values: all_clusters_summary.json, from
    evaluate_synthetic_ground_truth.py (one fixed value per cluster per metric
    -- eHYDRA has no hyperparameters to sweep).
  - Feature Ablation's per-cluster grid: <cluster>_fa_grid_summary.csv, from
    evaluate_feature_ablation_synthetic_ground_truth.py (20 rows per cluster,
    one per (n_segments, background) config).

Outputs a long-format comparison table (one row per cluster x config x
metric) plus a win-rate summary per cluster and overall, for however many
metrics you ask for (default: cosine_similarity, since it's the sign-
correctness metric with the cleanest interpretation -- see topk10_iou etc.
for region-overlap instead).

Usage:
    python3 scripts/analysis/compare_feature_ablation_ground_truth_to_hydra.py
    python3 scripts/analysis/compare_feature_ablation_ground_truth_to_hydra.py \\
        --metrics cosine_similarity topk10_iou topk5_iou
'''
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CLUSTERS = ["high_frequency", "short_rough", "smooth", "spiky"]
DEFAULT_METRICS = ["cosine_similarity"]

# A metric where a HIGHER value is worse (none of the current metrics are —
# all of cosine_similarity / topk*_iou / confmat_f1 are "higher is better").
# Kept as an explicit set for clarity/future-proofing rather than assuming.
LOWER_IS_BETTER_METRICS: set[str] = set()


def load_hydra_reference(ground_truth_eval_dir: Path) -> dict:
    ''' eHYDRA's fixed per-cluster values from evaluate_synthetic_ground_truth.py.
    '''
    path = ground_truth_eval_dir / "all_clusters_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run evaluate_synthetic_ground_truth.py first.")
    with open(path) as f:
        return json.load(f)


def load_fa_grid(ground_truth_eval_dir: Path, cluster: str) -> pd.DataFrame:
    ''' Feature Ablation's per-cluster grid from evaluate_feature_ablation_synthetic_ground_truth.py.
    '''
    path = ground_truth_eval_dir / "feature_ablation" / f"{cluster}_fa_grid_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run evaluate_feature_ablation_synthetic_ground_truth.py first.")
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground-truth-eval-dir", default="data/synthetic_dataset/ground_truth_evaluation",
                         help="Parent of all_clusters_summary.json and feature_ablation/<cluster>_fa_grid_summary.csv "
                              "(matches utils.globals_config.GROUND_TRUTH_EVAL_DIR by default).")
    parser.add_argument("--clusters", nargs="*", default=DEFAULT_CLUSTERS)
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    parser.add_argument("--out-path", default=None, help="Defaults to <ground-truth-eval-dir>/fa_vs_hydra_ground_truth.csv")
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / args.ground_truth_eval_dir
    hydra_ref = load_hydra_reference(eval_dir)

    rows = []
    for cluster in args.clusters:
        if cluster not in hydra_ref:
            print(f"[WARN] {cluster!r} not found in all_clusters_summary.json — skipping.")
            continue
        fa_grid = load_fa_grid(eval_dir, cluster)

        for metric in args.metrics:
            if metric not in hydra_ref[cluster]:
                print(f"[WARN] metric {metric!r} not found for cluster {cluster!r} in all_clusters_summary.json — skipping.")
                continue
            hydra_value = hydra_ref[cluster][metric]
            higher_is_better = metric not in LOWER_IS_BETTER_METRICS

            for _, row in fa_grid.iterrows():
                fa_value = row[metric]
                hydra_wins = (hydra_value > fa_value) if higher_is_better else (hydra_value < fa_value)
                rows.append({
                    "cluster": cluster,
                    "metric": metric,
                    "n_segments": row["n_segments"],
                    "background": row["background"],
                    "hydra_value": hydra_value,
                    "feature_ablation_value": fa_value,
                    "gap": (hydra_value - fa_value) if higher_is_better else (fa_value - hydra_value),
                    "hydra_wins": hydra_wins,
                })

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        print("No comparable (cluster, metric) pairs found — check --clusters / --metrics against what's in the two input files.")
        return

    pd.set_option("display.width", 160)
    for metric in args.metrics:
        metric_df = comparison[comparison.metric == metric]
        if metric_df.empty:
            continue
        print(f"\n=== {metric} — hydra win rate per cluster ({len(metric_df) // len(metric_df.cluster.unique())} configs each) ===")
        per_cluster = metric_df.groupby("cluster").agg(
            hydra_win_rate=("hydra_wins", "mean"),
            n_configs_hydra_wins=("hydra_wins", "sum"),
            n_configs=("hydra_wins", "count"),
            mean_gap=("gap", "mean"),
        )
        print(per_cluster.round(4).to_string())
        overall_win_rate = metric_df["hydra_wins"].mean()
        print(f"Overall (all clusters x configs): hydra win rate = {overall_win_rate:.4f} "
              f"({int(metric_df['hydra_wins'].sum())}/{len(metric_df)})")

    out_path = Path(args.out_path) if args.out_path else (eval_dir / "fa_vs_hydra_ground_truth.csv")
    comparison.to_csv(out_path, index=False)
    print(f"\nSaved full comparison: {out_path}")


if __name__ == "__main__":
    main()
