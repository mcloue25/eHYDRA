'''
Feature Ablation hyperparameter sensitivity: segment-count x background sweep.

Directly answers the reviewer-facing problem raised in the eHYDRA journal-paper
prep: Feature Ablation beats eHYDRA on both AUCS~_top (0.363 vs. 0.358) and speed
in the full 128-dataset comparison (captum_comparison.py, n_segments=20,
baseline=per-sample local mean). This module checks how much that 0.363 number
itself moves under Feature Ablation's own two free hyperparameters -- segment
count and baseline/background -- with no principled selection method for either.

Rhetorical structure deliberately mirrors the already-established TSHAP
background-instability finding (background choice alone flips TSHAP's standing
against eHYDRA -- see captum_comparison.tshap_backgrounds /
diagnose_tshap_background_reversal.py): the four background conditions here
are the Feature Ablation analogue of tshap_zero / tshap_centroid / tshap_train,
and the pairwise similarity metrics (Pearson / Spearman / top-window IoU) are
exactly those already used for eHYDRA's own seed-stability control
(see classes/sanity_checks.py, utils/saliency_stability.py) -- no new metric
introduced.

Reuses HydraTsCaptumAdapter / make_tscaptum_explainer / turbe_deletion_curve
from classes/captum_comparison.py directly; that file is untouched.

CHANGE NOTE: this version adds a `time_s` column (per-sample, per-config wall
time for the Feature Ablation call only, not the deletion-curve scoring) to
support a cost-vs-fidelity view alongside plot_cost_vs_fidelity.py's existing
fixed-config numbers -- see run_feature_ablation_cost_vs_fidelity.py. Existing
cached CSVs from before this change do NOT have this column and will NOT be
regenerated automatically (the skip-cache only checks file existence, not
schema) -- pass --force on the next run to regenerate with timing included.
'''
from __future__ import annotations

import gc
import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from classes.captum_comparison import (
    HydraTsCaptumAdapter,
    make_tscaptum_explainer,
    turbe_deletion_curve,
)
from classes.models.hydra_explainable import HydraModelExplainable
from classes.windowshap import get_predicted_class_score
from utils.data_utils import load_dataset
from utils.saliency_stability import pearson_correlation, spearman_correlation, top_window_iou


DEFAULT_SEGMENT_COUNTS: tuple[int, ...] = (5, 10, 20, 40, 80)
DEFAULT_BACKGROUND_NAMES: tuple[str, ...] = ("fa_zero", "fa_global_mean", "fa_local_mean", "fa_train_centroid")

# The (n_segments, background) actually used in the thesis-reported full-archive
# comparison (captum_comparison.py: n_segments=20, baseline=float(x.mean())).
# Used as the fixed value on the "other" axis when isolating one sweep.
THESIS_DEFAULT_N_SEGMENTS = 20
THESIS_DEFAULT_BACKGROUND = "fa_local_mean"


def build_feature_ablation_backgrounds(X_train: np.ndarray) -> dict[str, float | np.ndarray | None]:
    ''' Background/baseline conditions for Feature Ablation's baseline hyperparameter.
        Deliberately mirrors captum_comparison.tshap_backgrounds so the two
        instability analyses read as a matched pair in the paper:
            fa_zero           <-> tshap_zero      (0.0 everywhere)
            fa_train_centroid <-> tshap_centroid  (X_train.mean(axis=0), full profile)
        fa_global_mean has no TSHAP analogue -- it's the natural "scalar but not
        per-sample" point between fa_zero and fa_local_mean.
        fa_local_mean is resolved per-sample at explain time (None here), since
        unlike the other three it can't be precomputed at the dataset level. It
        is also the value already hardcoded in captum_comparison.py's
        explain_one_sample_tscaptum, i.e. the thesis default -- see
        THESIS_DEFAULT_BACKGROUND.
    '''
    T = X_train.shape[-1]
    return {
        "fa_zero": 0.0,
        "fa_global_mean": float(X_train.mean()),
        "fa_local_mean": None,
        "fa_train_centroid": X_train.mean(axis=0).reshape(1, 1, T).astype(np.float32),
    }


def explain_one_sample_feature_ablation(explainer, x: np.ndarray, pred_label: int, n_segments: int, baseline):
    ''' Runs Feature Ablation on one sample at an explicit (n_segments, baseline) config.
        baseline=None resolves to the per-sample local mean (fa_local_mean / thesis
        default). Otherwise this is exactly captum_comparison.explain_one_sample_tscaptum
        with the baseline made an explicit argument instead of hardcoded.
    '''
    x_3d = x[np.newaxis, np.newaxis, :].astype(np.float32)  # (1, 1, T)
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
    return np.abs(raw[0, 0, :]).astype(np.float32)


@dataclass
class FeatureAblationSensitivity:
    ''' Runs Feature Ablation across a (segment_count x background) grid on the same
        fitted eHYDRA model and test samples, to quantify how much its AUCS~_top and
        its saliency maps move under its own two free hyperparameters.

        Two outputs per the handoff spec:
          (a) does AUCS~_top itself shift meaningfully across the grid (does the
              Feature-Ablation win over eHYDRA hold outside n_segments=20 /
              local-mean specifically)?
          (b) pairwise attribution-map similarity between adjacent configs, using
              the same Pearson / Spearman / top-window-IoU metrics already used
              for eHYDRA's cross-seed stability.
    '''
    datasets: Sequence[str]
    output_dir: Path | str = Path("outputs/saliency/feature_ablation_sensitivity")
    segment_counts: tuple[int, ...] = DEFAULT_SEGMENT_COUNTS
    background_names: tuple[str, ...] = DEFAULT_BACKGROUND_NAMES
    max_samples_per_dataset: int | None = 20
    deletion_n_steps: int = 20
    iou_fraction: float = 0.10
    force: bool = False
    seed: int = 42
    device: str | torch.device | None = None

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.device is None:
            self.device = torch.device("cpu")
        elif not isinstance(self.device, torch.device):
            self.device = torch.device(self.device)
        # every (segment_count, background) combination in the grid, evaluated once per sample
        self.configs: list[tuple[int, str]] = list(itertools.product(self.segment_counts, self.background_names))
        if THESIS_DEFAULT_N_SEGMENTS not in self.segment_counts:
            print(f"[WARN] THESIS_DEFAULT_N_SEGMENTS={THESIS_DEFAULT_N_SEGMENTS} not in segment_counts={self.segment_counts}; "
                  f"the background sweep (fixed at n_segments={THESIS_DEFAULT_N_SEGMENTS}) will fail.")
        if THESIS_DEFAULT_BACKGROUND not in self.background_names:
            print(f"[WARN] THESIS_DEFAULT_BACKGROUND={THESIS_DEFAULT_BACKGROUND!r} not in background_names={self.background_names}; "
                  f"the segment-count sweep (fixed at background={THESIS_DEFAULT_BACKGROUND!r}) will fail.")


    def run_dataset(self, dataset: str):
        ''' Runs the full grid on one dataset. Returns (deletion_df, pairwise_df).
        '''
        deletion_path = self.output_dir / f"fa_sensitivity_{dataset}_deletion.csv"
        pairwise_path = self.output_dir / f"fa_sensitivity_{dataset}_pairwise.csv"

        if not self.force and deletion_path.exists() and pairwise_path.exists():
            print(f"[SKIP] {dataset} already done.")
            return pd.read_csv(deletion_path), pd.read_csv(pairwise_path)

        print(f"\nFeatureAblationSensitivity: {dataset}")
        X_train, y_train, X_test, y_test, _ = load_dataset(dataset)

        # NOTE - Fit eHYDRA once; identical model/samples used for every config in the grid
        hydra_model = HydraModelExplainable(input_dim=X_train.shape[-1], seed=self.seed, device=self.device)
        hydra_model.fit(X_train, y_train)
        adapter = HydraTsCaptumAdapter(hydra_model)
        explainer = make_tscaptum_explainer("feature_ablation", adapter)
        backgrounds = build_feature_ablation_backgrounds(X_train)

        preds = hydra_model.predict(X_test)
        correct_indices = np.where(preds == y_test)[0]
        if self.max_samples_per_dataset is not None:
            rng = np.random.default_rng(self.seed)
            if len(correct_indices) > self.max_samples_per_dataset:
                correct_indices = rng.choice(correct_indices, size=self.max_samples_per_dataset, replace=False)

        deletion_rows: list[dict] = []
        pairwise_rows: list[dict] = []

        for count, idx in enumerate(correct_indices, start=1):
            print(f"  Sample {count}/{len(correct_indices)} | test_idx={idx}")
            x = np.asarray(X_test[idx], dtype=np.float32)
            pred_label = int(hydra_model.predict(x[None, :])[0])
            score_before = get_predicted_class_score(hydra_model, x[None, :], pred_label)

            maps: dict[tuple[int, str], np.ndarray] = {}
            for n_segments, bg_name in self.configs:
                start = time.perf_counter()
                try:
                    imp = explain_one_sample_feature_ablation(
                        explainer, x, pred_label, n_segments, backgrounds[bg_name]
                    )
                except Exception as e:
                    print(f"    [WARN] n_segments={n_segments}, background={bg_name} failed: {e}")
                    imp = np.zeros_like(x, dtype=np.float32)
                elapsed = time.perf_counter() - start
                maps[(n_segments, bg_name)] = imp

                curve = turbe_deletion_curve(
                    hydra_model=hydra_model,
                    x=x,
                    pred_label=pred_label,
                    importance=imp,
                    score_before=score_before,
                    n_steps=self.deletion_n_steps,
                )
                deletion_rows.append({
                    "dataset": dataset,
                    "sample_idx": int(idx),
                    "true_label": int(y_test[idx]),
                    "pred_label": pred_label,
                    "n_segments": n_segments,
                    "background": bg_name,
                    "aucs_top": curve["aucs_top"],
                    "aucs_bottom": curve["aucs_bottom"],
                    "f1s": curve["f1s"],
                    "time_s": elapsed,
                })

            # ---- (b) pairwise attribution-map similarity, one axis isolated at a time ----

            # segment-count sweep: background held at the thesis default, adjacent counts compared
            if THESIS_DEFAULT_BACKGROUND in self.background_names:
                fixed_bg_maps = [(n, maps[(n, THESIS_DEFAULT_BACKGROUND)]) for n in self.segment_counts]
                for (n_a, map_a), (n_b, map_b) in zip(fixed_bg_maps, fixed_bg_maps[1:]):
                    pairwise_rows.append({
                        "dataset": dataset, "sample_idx": int(idx), "sweep": "segment_count",
                        "config_a": f"n={n_a}", "config_b": f"n={n_b}",
                        "pearson": pearson_correlation(map_a, map_b),
                        "spearman": spearman_correlation(map_a, map_b),
                        "top_window_iou": top_window_iou(map_a, map_b, fraction=self.iou_fraction),
                    })

            # background sweep: segment count held at the thesis default, every background pair compared
            if THESIS_DEFAULT_N_SEGMENTS in self.segment_counts:
                fixed_n_maps = [(bg, maps[(THESIS_DEFAULT_N_SEGMENTS, bg)]) for bg in self.background_names]
                for (bg_a, map_a), (bg_b, map_b) in itertools.combinations(fixed_n_maps, 2):
                    pairwise_rows.append({
                        "dataset": dataset, "sample_idx": int(idx), "sweep": "background",
                        "config_a": bg_a, "config_b": bg_b,
                        "pearson": pearson_correlation(map_a, map_b),
                        "spearman": spearman_correlation(map_a, map_b),
                        "top_window_iou": top_window_iou(map_a, map_b, fraction=self.iou_fraction),
                    })

        deletion_df = pd.DataFrame(deletion_rows)
        pairwise_df = pd.DataFrame(pairwise_rows)
        deletion_df.to_csv(deletion_path, index=False)
        pairwise_df.to_csv(pairwise_path, index=False)

        del hydra_model, adapter, explainer
        gc.collect()
        return deletion_df, pairwise_df


    def run(self):
        ''' Runs every dataset, concatenates, and writes the grid + pairwise summary
            tables the paper figure/discussion needs.
        '''
        all_deletion, all_pairwise, failed = [], [], []

        for i, dataset in enumerate(self.datasets, start=1):
            print(f"\n[{i}/{len(self.datasets)}] {dataset}")
            try:
                d, p = self.run_dataset(dataset)
                all_deletion.append(d)
                all_pairwise.append(p)
            except Exception as e:
                print(f"  [ERROR] {dataset} failed and will be skipped: {e}")
                failed.append({"dataset": dataset, "error": str(e)})

        if failed:
            pd.DataFrame(failed).to_csv(self.output_dir / "fa_sensitivity_failed_datasets.csv", index=False)
            print(f"\n[WARN] {len(failed)} datasets failed — see fa_sensitivity_failed_datasets.csv")

        deletion = pd.concat(all_deletion, ignore_index=True)
        pairwise = pd.concat(all_pairwise, ignore_index=True)
        deletion.to_csv(self.output_dir / "fa_sensitivity_deletion_samples.csv", index=False)
        pairwise.to_csv(self.output_dir / "fa_sensitivity_pairwise_samples.csv", index=False)

        # NOTE - This grid (mean_aucs_top by n_segments x background) is the source
        # table for the combined instability figure: eHYDRA is a flat line at its
        # own known AUCS~_top; Feature Ablation is every cell of this table.
        grid_summary = deletion.groupby(["n_segments", "background"], as_index=False).agg(
            mean_aucs_top=("aucs_top", "mean"),
            std_aucs_top=("aucs_top", "std"),
            mean_time_s=("time_s", "mean"),
            median_time_s=("time_s", "median"),
            n_samples=("aucs_top", "count"),
        )
        grid_summary_path = self.output_dir / "fa_sensitivity_grid_summary.csv"
        grid_summary.to_csv(grid_summary_path, index=False)

        pairwise_summary = pairwise.groupby(["sweep", "config_a", "config_b"], as_index=False).agg(
            mean_pearson=("pearson", "mean"),
            mean_spearman=("spearman", "mean"),
            mean_top_window_iou=("top_window_iou", "mean"),
            n_pairs=("pearson", "count"),
        )
        pairwise_summary_path = self.output_dir / "fa_sensitivity_pairwise_summary.csv"
        pairwise_summary.to_csv(pairwise_summary_path, index=False)

        print("\nAUCS\u0303_top grid (mean over samples), n_segments x background:")
        print(grid_summary.pivot(index="n_segments", columns="background", values="mean_aucs_top").to_string())
        print("\nPairwise attribution-map similarity summary:")
        print(pairwise_summary.to_string(index=False))
        print(f"\nSaved: {grid_summary_path}")
        print(f"Saved: {pairwise_summary_path}")

        return {
            "deletion": deletion,
            "pairwise": pairwise,
            "grid_summary": grid_summary,
            "pairwise_summary": pairwise_summary,
        }