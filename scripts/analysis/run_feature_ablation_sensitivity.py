'''
Feature Ablation hyperparameter sensitivity sweep -- segment count x background.

Runs Feature Ablation across a grid of its own two free hyperparameters
(n_segments, baseline/background) on the same fitted eHYDRA model and test
samples used elsewhere in the thesis, to check whether its AUCS~_top win over
eHYDRA in the full-archive comparison (n_segments=20, local-mean baseline)
survives elsewhere in that configuration space, or requires that specific
combination.

See classes/feature_ablation_sensitivity.py for the scoring logic. Output
CSVs land in --output-dir:
    fa_sensitivity_<dataset>_deletion.csv / _pairwise.csv   (per-dataset, cached)
    fa_sensitivity_deletion_samples.csv / _pairwise_samples.csv  (concatenated)
    fa_sensitivity_grid_summary.csv     -- mean AUCS~_top per (n_segments, background) cell;
                                            source table for the combined instability figure
    fa_sensitivity_pairwise_summary.csv -- mean Pearson / Spearman / top-window IoU per
                                            adjacent-config pair, within each isolated sweep

Usage examples
    # 38-dataset subset (10 closest-to-centroid per cluster), full default grid
    python scripts/analysis/run_feature_ablation_sensitivity.py --datasets-per-cluster 10

    # narrower grid, explicit dataset list, quick smoke test
    python scripts/analysis/run_feature_ablation_sensitivity.py \\
        --datasets Chinatown GunPoint \\
        --segment-counts 5 10 20 40 \\
        --backgrounds fa_zero fa_local_mean \\
        --max-samples-per-dataset 5

    # rerun after a code change to the sweep itself, bypassing the per-dataset cache
    python scripts/analysis/run_feature_ablation_sensitivity.py --datasets-per-cluster 10 --force
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from classes.feature_ablation_sensitivity import FeatureAblationSensitivity
from utils.cli import select_datasets_from_closest


def parse_args():
    ''' For handling args passed in the CLI -- mirrors run_captum_comparison.py's shape
    '''
    parser = argparse.ArgumentParser(description="Feature Ablation segment-count x background sensitivity sweep.")

    # NOTE - Dataset selection (same conventions as run_captum_comparison.py)
    parser.add_argument("--datasets", nargs="*", default=None, help="Explicit dataset names. Overrides --all-datasets and --datasets-per-cluster.")
    parser.add_argument("--all-datasets", action="store_true", help="Run on every dataset in --cluster-csv. Overrides --datasets-per-cluster.")
    parser.add_argument("--datasets-per-cluster", type=int, default=10,
        help="Take N closest-to-centroid datasets per cluster (10 -> 38-dataset subset, matching the thesis CPU/38-dataset timing condition). Default: 10.")
    parser.add_argument("--closest-csv", default="outputs/clustering/csv/closest_20_datasets_per_cluster.csv", help="Pre-computed closest-to-centroid CSV used with --datasets-per-cluster.")
    parser.add_argument("--cluster-csv", default="outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv", help="Full cluster assignment CSV. Used with --all-datasets.")
    parser.add_argument("--output-dir", default="outputs/saliency/feature_ablation_sensitivity")

    # NOTE - The grid itself
    parser.add_argument("--segment-counts", type=int, nargs="*", default=[5, 10, 20, 40, 80],
        help="Feature Ablation n_segments values to sweep. Must include 20 (the thesis default) for the background sweep to run. Default: 5 10 20 40 80.")
    parser.add_argument("--backgrounds", nargs="*", default=["fa_zero", "fa_global_mean", "fa_local_mean", "fa_train_centroid"],
        help="Feature Ablation background/baseline conditions to sweep. Must include fa_local_mean (the thesis default) for the segment-count sweep to run. "
             "Options: fa_zero, fa_global_mean, fa_local_mean, fa_train_centroid.")

    parser.add_argument("--max-samples-per-dataset", type=int, default=20, help="Cap on correctly-classified test samples evaluated per dataset.")
    parser.add_argument("--deletion-n-steps", type=int, default=20, help="Number of equally-spaced fractions on the Turbé deletion curve.")
    parser.add_argument("--iou-fraction", type=float, default=0.10, help="Top-window fraction used for the pairwise IoU metric.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Bypass the per-dataset skip-cache and recompute even if cached CSVs already exist.")
    parser.add_argument("--device", default="cpu", help="PyTorch device string ('cpu', 'cuda', 'mps'). Default: cpu.")
    return parser.parse_args()


def main():
    ''' Main function for running the sensitivity sweep pipeline
    '''
    args = parse_args()
    # Resolve dataset list -- explicit list takes highest priority
    if args.datasets:
        datasets = args.datasets
    elif args.all_datasets:
        clusters = pd.read_csv(PROJECT_ROOT / args.cluster_csv)
        datasets = clusters["dataset"].dropna().unique().tolist()
        print(f"Loaded {len(datasets)} datasets from {args.cluster_csv}")
    else:
        datasets = select_datasets_from_closest(PROJECT_ROOT / args.closest_csv, datasets_per_cluster=args.datasets_per_cluster)

    n_configs = len(args.segment_counts) * len(args.backgrounds)
    print(f"Datasets: {len(datasets)}")
    print(f"segment_counts: {args.segment_counts}")
    print(f"backgrounds: {args.backgrounds}")
    print(f"Grid size: {n_configs} configs/sample x up to {args.max_samples_per_dataset} samples/dataset x {len(datasets)} datasets")

    sensitivity = FeatureAblationSensitivity(
        datasets=datasets,
        output_dir=PROJECT_ROOT / args.output_dir,
        segment_counts=tuple(args.segment_counts),
        background_names=tuple(args.backgrounds),
        max_samples_per_dataset=args.max_samples_per_dataset,
        deletion_n_steps=args.deletion_n_steps,
        iou_fraction=args.iou_fraction,
        force=args.force,
        seed=args.seed,
        device=args.device,
    )
    sensitivity.run()

    print(f"\nDone. Outputs saved to: {PROJECT_ROOT / args.output_dir}")


if __name__ == "__main__":
    main()
