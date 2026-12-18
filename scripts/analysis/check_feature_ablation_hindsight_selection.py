'''
"No ground truth at deployment" test -- priority item #4 from the eHYDRA
journal-paper handoff.

A practitioner picking a Feature Ablation config has to commit to ONE
(n_segments, background) choice before seeing which one performs best on
their data -- they can't pick per-dataset in hindsight. This script checks
whether Feature Ablation's aggregate advantage (where it has one) survives
that constraint, by comparing:
  (a) ORACLE: for each dataset, take Feature Ablation's best-performing grid
      config for THAT dataset specifically (this requires already knowing the
      answer -- not achievable in practice).
  (b) FIXED: for each of the 20 grid configs, use that SAME config across
      every dataset (this is what a practitioner actually does).
If (a) beats eHYDRA far more often / by a wider margin than any single
config in (b), that's direct evidence the win requires cherry-picking --
i.e. "extra effort, which may not be resolvable in practice" (Georgiana's
phrasing, quoted in the handoff).

Also reports how often the oracle's per-dataset best config even IS the
thesis-reported default (n_segments=20, background=fa_local_mean) -- if that
fraction is low, no single default (including the one used in the thesis)
generalises across datasets, which is itself the headline finding regardless
of whether eHYDRA wins outright.

Requires a completed run of run_feature_ablation_sensitivity.py (reads its
per-dataset deletion samples) and a matched run of run_captum_comparison.py
(reads eHYDRA's per-dataset deletion samples) -- see module docstrings there
for exact commands. Both runs must have used the SAME dataset list.

Usage:
    python3 scripts/analysis/check_feature_ablation_hindsight_selection.py
    python3 scripts/analysis/check_feature_ablation_hindsight_selection.py \\
        --fa-output-dir outputs/saliency/feature_ablation_sensitivity_full128
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

THESIS_DEFAULT_N_SEGMENTS = 20
THESIS_DEFAULT_BACKGROUND = "fa_local_mean"


def load_per_dataset_means(captum_output_dir: Path, fa_output_dir: Path):
    ''' Returns (hydra_by_dataset, fa_by_dataset_config):
          hydra_by_dataset: Series indexed by dataset -> mean aucs_top
          fa_by_dataset_config: DataFrame indexed by dataset, columns
              (n_segments, background) -> mean aucs_top
    '''
    hydra_path = captum_output_dir / "captum_deletion_samples.csv"
    fa_path = fa_output_dir / "fa_sensitivity_deletion_samples.csv"
    if not hydra_path.exists():
        raise FileNotFoundError(f"{hydra_path} not found -- run run_captum_comparison.py first (see module docstring).")
    if not fa_path.exists():
        raise FileNotFoundError(f"{fa_path} not found -- run run_feature_ablation_sensitivity.py first (see module docstring).")

    hydra_df = pd.read_csv(hydra_path)
    hydra_by_dataset = hydra_df[hydra_df.method == "hydra"].groupby("dataset")["aucs_top"].mean()

    fa_df = pd.read_csv(fa_path)
    fa_by_dataset_config = fa_df.groupby(["dataset", "n_segments", "background"])["aucs_top"].mean().unstack(["n_segments", "background"])

    common = hydra_by_dataset.index.intersection(fa_by_dataset_config.index)
    n_dropped = len(hydra_by_dataset) + len(fa_by_dataset_config) - 2 * len(common)
    if n_dropped > 0:
        print(f"[WARN] {n_dropped} dataset-rows present in only one of the two runs were dropped "
              f"(dataset list mismatch between the captum_comparison and sensitivity runs).")

    return hydra_by_dataset.loc[common], fa_by_dataset_config.loc[common]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--captum-output-dir", default="outputs/saliency/captum_comparison")
    parser.add_argument("--fa-output-dir", default="outputs/saliency/feature_ablation_sensitivity")
    parser.add_argument("--out-path", default=None, help="Defaults to <fa-output-dir>/fa_hindsight_selection.csv")
    args = parser.parse_args()

    hydra_by_dataset, fa_by_dataset_config = load_per_dataset_means(
        PROJECT_ROOT / args.captum_output_dir, PROJECT_ROOT / args.fa_output_dir
    )
    n_datasets = len(hydra_by_dataset)
    configs = list(fa_by_dataset_config.columns)  # list of (n_segments, background) tuples

    # ---- (a) ORACLE: best FA config per dataset, chosen with hindsight ----
    oracle_best_value = fa_by_dataset_config.max(axis=1)
    oracle_best_config = fa_by_dataset_config.idxmax(axis=1)
    oracle_beats_hydra = oracle_best_value > hydra_by_dataset
    oracle_matches_default = oracle_best_config.apply(lambda c: c == (THESIS_DEFAULT_N_SEGMENTS, THESIS_DEFAULT_BACKGROUND))

    per_dataset = pd.DataFrame({
        "dataset": hydra_by_dataset.index,
        "hydra_aucs_top": hydra_by_dataset.values,
        "oracle_best_fa_aucs_top": oracle_best_value.values,
        "oracle_best_config": [f"n={c[0]},bg={c[1]}" for c in oracle_best_config.values],
        "oracle_beats_hydra": oracle_beats_hydra.values,
        "oracle_matches_thesis_default": oracle_matches_default.values,
    })

    # ---- (b) FIXED: each config applied uniformly across all datasets ----
    fixed_rows = []
    for config in configs:
        n_segments, background = config
        fixed_values = fa_by_dataset_config[config]
        beats = fixed_values > hydra_by_dataset
        fixed_rows.append({
            "n_segments": n_segments,
            "background": background,
            "mean_aucs_top": fixed_values.mean(),
            "mean_gap_vs_hydra": (fixed_values - hydra_by_dataset).mean(),
            "win_rate_vs_hydra": beats.mean(),
            "n_datasets_won": int(beats.sum()),
        })
    fixed_summary = pd.DataFrame(fixed_rows).sort_values(["n_segments", "background"]).reset_index(drop=True)

    # ---- headline comparison ----
    oracle_win_rate = oracle_beats_hydra.mean()
    oracle_mean_gap = (oracle_best_value - hydra_by_dataset).mean()
    best_fixed_row = fixed_summary.loc[fixed_summary["win_rate_vs_hydra"].idxmax()]
    default_row = fixed_summary[
        (fixed_summary.n_segments == THESIS_DEFAULT_N_SEGMENTS) & (fixed_summary.background == THESIS_DEFAULT_BACKGROUND)
    ]

    pd.set_option("display.width", 160)
    print(f"\n{n_datasets} datasets compared.\n")
    print("Fixed-config win rates (same config applied to every dataset):")
    print(fixed_summary.round(4).to_string(index=False))

    print(f"\nORACLE (best-per-dataset, hindsight only): win rate = {oracle_win_rate:.4f} "
          f"({int(oracle_beats_hydra.sum())}/{n_datasets} datasets), mean gap over eHYDRA = {oracle_mean_gap:+.4f}")
    print(f"BEST FIXED CONFIG (n={int(best_fixed_row.n_segments)}, background={best_fixed_row.background}): "
          f"win rate = {best_fixed_row.win_rate_vs_hydra:.4f}, mean gap = {best_fixed_row.mean_gap_vs_hydra:+.4f}")
    if not default_row.empty:
        d = default_row.iloc[0]
        print(f"THESIS DEFAULT (n={THESIS_DEFAULT_N_SEGMENTS}, background={THESIS_DEFAULT_BACKGROUND}): "
              f"win rate = {d.win_rate_vs_hydra:.4f}, mean gap = {d.mean_gap_vs_hydra:+.4f}")

    match_rate = oracle_matches_default.mean()
    print(f"\nThe oracle's per-dataset best config IS the thesis default in only "
          f"{match_rate:.1%} of datasets ({int(oracle_matches_default.sum())}/{n_datasets}).")
    if match_rate < 0.5:
        print("-> No single fixed config (including the thesis default) generalises across most datasets: "
              "the best Feature Ablation configuration genuinely differs dataset-to-dataset, so any one choice "
              "a practitioner commits to in advance is, at best, a guess.")

    out_path = Path(args.out_path) if args.out_path else (PROJECT_ROOT / args.fa_output_dir / "fa_hindsight_selection.csv")
    per_dataset.to_csv(out_path, index=False)
    fixed_summary_path = out_path.with_name(out_path.stem + "_fixed_configs.csv")
    fixed_summary.to_csv(fixed_summary_path, index=False)
    print(f"\nSaved: {out_path}")
    print(f"Saved: {fixed_summary_path}")


if __name__ == "__main__":
    main()
