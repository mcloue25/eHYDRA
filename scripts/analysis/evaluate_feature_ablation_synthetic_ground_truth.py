'''
Score Feature Ablation saliency (across the segment-count x background grid)
against the synthetic ground-truth Phi, for direct comparison against eHYDRA's
own synthetic ground-truth numbers from evaluate_synthetic_ground_truth.py.

Mirrors evaluate_synthetic_ground_truth.py's cluster-loading and scoring logic
exactly -- same trained models (<cluster>_hydra_model.pkl), same test sets,
same saliency_ground_truth_metrics.evaluate_one_sample scoring -- swapping only
the explainer: HydraModelExplainable.explain() -> Feature Ablation via tsCaptum,
run at every (n_segments, background) grid config from
classes/feature_ablation_sensitivity.py.

Answers: does eHYDRA's localisation advantage on the calibrated synthetic
clusters (1.40-1.95x the chance floor, per the thesis) hold against Feature
Ablation across its own hyperparameter space, or only at the single reported
config?

Scope note: only "predicted"-class saliency is supported (the
--spiky-saliency-mode "margin" option in evaluate_synthetic_ground_truth.py has
no Feature Ablation analogue -- margin saliency is specific to eHYDRA's own
closed-form derivation). This matches evaluate_synthetic_ground_truth.py's own
documented default/recommendation (predicted mode outperforms margin on every
sign-based metric there).

Usage:
    python3 scripts/analysis/evaluate_feature_ablation_synthetic_ground_truth.py
    python3 scripts/analysis/evaluate_feature_ablation_synthetic_ground_truth.py --cluster spiky
    python3 scripts/analysis/evaluate_feature_ablation_synthetic_ground_truth.py \\
        --segment-counts 20 80 --backgrounds fa_zero fa_local_mean --n-eval 50
'''
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SYNTH_DIR = os.path.join(REPO_ROOT, "scripts", "synthetic_dataset_generation")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, SYNTH_DIR)
sys.path.insert(0, REPO_ROOT)

import dataset_io  # from scripts/synthetic_dataset_generation
from saliency_ground_truth_metrics import evaluate_one_sample
from utils.data_utils import adapt_hydra_input_shape
from utils.globals_config import DEFAULT_DATA_DIR, DEFAULT_MODEL_DIR, GROUND_TRUTH_EVAL_DIR, CLUSTER_KEYS, TOPK_FRACTIONS
from classes.captum_comparison import HydraTsCaptumAdapter, make_tscaptum_explainer
from classes.feature_ablation_sensitivity import (
    DEFAULT_SEGMENT_COUNTS,
    DEFAULT_BACKGROUND_NAMES,
    build_feature_ablation_backgrounds,
)


def explain_signed_feature_ablation(explainer, x: np.ndarray, pred_label: int, n_segments: int, baseline):
    ''' Same call as feature_ablation_sensitivity.explain_one_sample_feature_ablation,
        but returns the SIGNED attribution (no np.abs): confusion_matrix_metrics needs
        np.sign(phi) to compare against Phi's signed convention, which the sensitivity
        module's own |.| version would destroy.
    '''
    x_3d = x[np.newaxis, np.newaxis, :].astype(np.float32)
    labels = np.array([pred_label])
    resolved_baseline = float(x.mean()) if baseline is None else baseline
    raw = explainer.explain(
        samples=x_3d,
        labels=labels,
        batch_size=1,
        n_segments=n_segments,
        normalise=False,
        baseline=resolved_baseline,
    )
    return raw[0, 0, :].astype(np.float32)


def evaluate_one_cluster(cluster_key, data_dir, model_dir, n_eval, magnitude_tol, segment_counts, background_names, out_dir):
    ''' Loads a trained cluster's model + train/test sets, builds the Feature Ablation
        explainer once, and scores every (n_segments, background) grid cell against Phi
        for each test sample.
        Returns: a per-sample-per-config metrics DataFrame.
    '''
    model_path = os.path.join(model_dir, f"{cluster_key}_hydra_model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    X_train_raw, _, _, _ = dataset_io.load_dataset(data_dir, cluster_key, "train")
    X_train_2d = adapt_hydra_input_shape(X_train_raw)

    X_test, y_test, attribs_test, meta = dataset_io.load_dataset(data_dir, cluster_key, "test")
    X_test_2d = adapt_hydra_input_shape(X_test)
    Phi_test = attribs_test[:, 0, :]  # (N, T)

    n_eval = min(n_eval, X_test_2d.shape[0]) if n_eval else X_test_2d.shape[0]

    adapter = HydraTsCaptumAdapter(model)
    explainer = make_tscaptum_explainer("feature_ablation", adapter)
    backgrounds = build_feature_ablation_backgrounds(X_train_2d)

    if cluster_key == "spiky":
        print("  [spiky] using 'predicted'-class saliency only -- margin mode has no Feature Ablation analogue")

    rows = []
    for i in range(n_eval):
        x = X_test_2d[i].astype(np.float32)
        Phi = Phi_test[i]
        pred_label = int(model.predict(x[None, :])[0])

        for n_segments, bg_name in itertools.product(segment_counts, background_names):
            try:
                phi = explain_signed_feature_ablation(explainer, x, pred_label, n_segments, backgrounds[bg_name])
            except Exception as e:
                print(f"    [WARN] sample {i}, n_segments={n_segments}, background={bg_name} failed: {e}")
                phi = np.zeros_like(x, dtype=np.float32)

            m = evaluate_one_sample(phi, Phi, topk_fractions=TOPK_FRACTIONS, magnitude_tol=magnitude_tol)
            m.update({"sample": i, "true_label": int(y_test[i]), "n_segments": n_segments, "background": bg_name})
            rows.append(m)

        if (i + 1) % 25 == 0:
            print(f"... {i + 1}/{n_eval}")

    return pd.DataFrame(rows)


def main():
    ''' Main function for evaluating how the Feature Ablation grid performs on the synthetic datasets
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cluster", choices=CLUSTER_KEYS + ["all"], default="all")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", default=os.path.join(GROUND_TRUTH_EVAL_DIR, "feature_ablation"))
    parser.add_argument("--n-eval", type=int, default=None, help="evaluate only the first N test samples per cluster (default: all)")
    parser.add_argument("--magnitude-tol", type=float, default=0.05)
    parser.add_argument("--segment-counts", type=int, nargs="*", default=list(DEFAULT_SEGMENT_COUNTS))
    parser.add_argument("--backgrounds", nargs="*", default=list(DEFAULT_BACKGROUND_NAMES),
                         help="Options: fa_zero, fa_global_mean, fa_local_mean, fa_train_centroid.")
    args = parser.parse_args()

    clusters = CLUSTER_KEYS if args.cluster == "all" else [args.cluster]
    os.makedirs(args.out_dir, exist_ok=True)

    all_summaries = {}
    for cluster_key in clusters:
        print(f"[{cluster_key}]")
        df = evaluate_one_cluster(cluster_key, args.data_dir, args.model_dir, args.n_eval, args.magnitude_tol,
                                   args.segment_counts, args.backgrounds, args.out_dir)
        raw_path = os.path.join(args.out_dir, f"{cluster_key}_fa_per_sample.csv")
        df.to_csv(raw_path, index=False)

        numeric_cols = [c for c in df.columns if c not in ("sample", "true_label", "n_segments", "background") and pd.api.types.is_numeric_dtype(df[c])]
        summary = df.groupby(["n_segments", "background"], as_index=False)[numeric_cols].mean()
        summary_path = os.path.join(args.out_dir, f"{cluster_key}_fa_grid_summary.csv")
        summary.to_csv(summary_path, index=False)

        preview_cols = [c for c in ["n_segments", "background", "cosine_similarity", "topk10_iou"] if c in summary.columns]
        print(summary[preview_cols].round(4).to_string(index=False))
        print(f"per-sample: {raw_path}")
        print(f"grid summary: {summary_path}\n")
        all_summaries[cluster_key] = summary.to_dict(orient="records")

    combined_path = os.path.join(args.out_dir, "all_clusters_fa_grid_summary.json")
    with open(combined_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"combined summary -> {combined_path}")
    print("\nCompare against outputs/saliency/ground_truth_eval/all_clusters_summary.json "
          "(eHYDRA's own numbers from evaluate_synthetic_ground_truth.py) for the same clusters/metrics.")


if __name__ == "__main__":
    main()
