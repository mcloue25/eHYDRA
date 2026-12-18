''' 02_projection_fidelity.py -- Point 2: quantify what eHYDRA's approximation costs.

eHYDRA applies each ridge weight, divided by sigma, to the RAW winning activations / counts. The real model first applies clamp(0), sqrt, centring and
a zero mask. So eHYDRA explains a LINEARISED surrogate of the classifier. This script measures how far that surrogate is from the real model:

  (1) SCORE LEVEL (per dataset, across series)
        corr(L, s)      L = sum_j (w_j / sigma_j) z_j  (the linearised score eHYDRA distributes)   vs   s = the real decision score
        corr(sum S, s)  total saliency vs the real decision score
        exactness       decision == b + sum_j w_j z'_j  (verifies the decomposition used below; should be ~1e-7)
  (2) MAP LEVEL: eHYDRA against two projections that DO account for the square root
        contrib   weight (w/sigma) * (sqrt(z) - mu) / z      exact per-feature contribution of the real model, spread over the winning positions
        gradient  weight (w/sigma) / (2 sqrt(z))             local derivative of the real model w.r.t. each raw count
        per-series Spearman correlation of the maps and overlap (IoU) of the top-10% windows
  (3) FAITHFULNESS: do the sqrt-aware maps score better under the paper's masking protocol and deletion curves? If not, the approximation is benign for
        the paper's claims; if they do, there is room to improve the method.

OUTPUT  outputs/review_response/02_fidelity/  per_dataset.csv, summary.csv, report.md, fidelity_table.tex

Usage:  python scripts/review_response/02_projection_fidelity.py --quick
        python scripts/review_response/02_projection_fidelity.py                       # 38-dataset subset
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, effect_sizes, fit_hydra, fmt_p, get_device, holm, latex_table, out_dir,  # noqa: E402
                     resolve_datasets, save_text, wilcoxon_p)

MODES = {"ehydra": "eHYDRA (paper)", "contrib": "Exact-contribution projection", "gradient": "Gradient projection"}


def safe_corr(a, b, fn):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(fn(a, b)[0])


def run_dataset(ds, args, device):
    from classes.fast_eval import FastScorer, deletion_curves_fast, evaluate_masking_fast
    from classes.fast_projection import explain_batch, feature_weights
    from utils.saliency_stability import top_window_iou
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
    sc = FastScorer(model); preds = sc.predict(xte)
    idx = np.where(preds == yte)[0][:args.max_samples_per_dataset]
    if len(idx) < 2:
        return None
    X, pl = xte[idx], preds[idx]
    S, ex = explain_batch(model, X, return_extra=True)
    z = torch.as_tensor(ex["z_raw"], device=model.device); cidx = torch.as_tensor(ex["class_idx"], device=model.device)
    w_adj = feature_weights(model, z, cidx, "ehydra")
    sig, mu = model.scaler.sigma.to(model.device), model.scaler.mu.to(model.device)
    sq = z.clamp(0).sqrt()
    lin = (w_adj * z).sum(1).cpu().numpy()                                      # linearised score eHYDRA distributes
    true_contrib = (w_adj * (sq - mu) * (sq != 0)).sum(1).cpu().numpy()          # exact sum of per-feature contributions (before intercept)
    icpt = np.atleast_1d(model.classifier.intercept_); ci = ex["class_idx"]
    scores = ex["scores"][np.arange(len(X)), ci] if ex["scores"].ndim == 2 else ex["scores"]
    b = icpt[ci] if len(icpt) > 1 else icpt[0]
    exact_err = float(np.abs(true_contrib + b - scores).max())
    row = {"dataset": ds, "n": len(X), "decomposition_error": exact_err,
           "pearson_linear_vs_score": safe_corr(lin, scores, pearsonr), "spearman_linear_vs_score": safe_corr(lin, scores, spearmanr),
           "pearson_sumS_vs_score": safe_corr(S.sum(1), scores, pearsonr), "mean_sumS_over_linear": float(np.mean(S.sum(1) / (np.abs(lin) + 1e-9) * np.sign(lin)))}
    maps = {m: S if m == "ehydra" else explain_batch(model, X, mode=m) for m in MODES}
    for m in ("contrib", "gradient"):
        row[f"spearman_map_ehydra_vs_{m}"] = float(np.nanmean([spearmanr(np.abs(S[i]), np.abs(maps[m][i])).correlation for i in range(len(X))]))
        row[f"top10_iou_ehydra_vs_{m}"] = float(np.mean([top_window_iou(np.abs(S[i]), np.abs(maps[m][i]), fraction=0.10) for i in range(len(X))]))
    for m, mp in maps.items():
        sample_df, _ = evaluate_masking_fast(model, xte, yte, importance_fn=lambda Xc, mp=mp, m=m: explain_batch(model, Xc, mode=m), fractions=(0.10,),
                                             random_repeats=args.random_repeats, seed=args.seed, max_samples=args.max_samples_per_dataset, scorer=sc)
        g = sample_df.groupby("mode").agg(f=("flipped", "mean"), d=("bounded_relative_score_drop", "mean"))
        row[f"gap_flip_{m}"] = float(g.loc["top", "f"] - g.loc["random", "f"]); row[f"gap_drop_{m}"] = float(g.loc["top", "d"] - g.loc["random", "d"])
        row[f"aucs_top_{m}"] = float(deletion_curves_fast(sc, X, pl, np.abs(mp)).aucs_top.mean())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/02_fidelity")
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if args.quick:
        args.max_samples_per_dataset = 10; args.random_repeats = 3
    device = get_device(args); od = out_dir(args); datasets = resolve_datasets(args)
    banner(f"02 projection fidelity | {len(datasets)} datasets | device {device}")
    rows = []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds} ...", flush=True)
        try:
            r = run_dataset(ds, args, device)
        except Exception as e:
            print(f"   !! {ds} failed: {type(e).__name__}: {e}"); continue
        if r:
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("nothing finished")
    df.to_csv(od / "per_dataset.csv", index=False)

    def ci(col):
        m, lo, hi = bootstrap_ci(df[col].dropna().values, n_boot=args.n_boot); return m, lo, hi
    banner("RESULTS (mean over datasets, 95% bootstrap CI)")
    print(f"decomposition identity max error (should be ~1e-7): {df.decomposition_error.max():.1e}")
    out = []
    for label, col in [("corr(linearised score, real score)", "pearson_linear_vs_score"), ("corr(sum of saliency, real score)", "pearson_sumS_vs_score"),
                       ("Spearman of maps: eHYDRA vs exact-contribution", "spearman_map_ehydra_vs_contrib"), ("Spearman of maps: eHYDRA vs gradient", "spearman_map_ehydra_vs_gradient"),
                       ("Top-10% window IoU: eHYDRA vs exact-contribution", "top10_iou_ehydra_vs_contrib"), ("Top-10% window IoU: eHYDRA vs gradient", "top10_iou_ehydra_vs_gradient")]:
        m, lo, hi = ci(col); out.append({"Quantity": label, "Mean [95% CI]": f"{m:.3f} [{lo:.3f}, {hi:.3f}]", "Datasets": int(df[col].notna().sum())}); print(f"  {label:52s} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    pv, rows2 = [], []
    for m in MODES:
        r = {"Projection": MODES[m]}
        for metric, lab in (("gap_flip", "Flip gap"), ("gap_drop", "Score-drop gap"), ("aucs_top", "AUCS~top")):
            mean, lo, hi = bootstrap_ci(df[f"{metric}_{m}"].values, n_boot=args.n_boot); r[lab] = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
            if m != "ehydra":
                d = (df[f"{metric}_{m}"] - df[f"{metric}_ehydra"]).values; r[f"{lab} vs paper"] = f"{np.mean(d):+.3f} (p={fmt_p(wilcoxon_p(d))})"; pv.append(wilcoxon_p(d))
        rows2.append(r)
    faith = pd.DataFrame(rows2); print("\nFaithfulness of the projections (top-minus-random gaps at 10% masking; AUCS~top):"); print(faith.to_string(index=False))
    padj = holm(np.array(pv)) if pv else []
    lines = ["# Projection fidelity report", "",
             f"* Linearised score tracks the real score with r = {df.pearson_linear_vs_score.mean():.2f} (mean over datasets); total saliency with r = {df.pearson_sumS_vs_score.mean():.2f}.",
             f"* eHYDRA's map vs the exact-contribution map: mean Spearman {df.spearman_map_ehydra_vs_contrib.mean():.2f}, top-10% window IoU {df.top10_iou_ehydra_vs_contrib.mean():.2f}.",
             f"* Holm-adjusted p-values for 'variant minus paper' (6 tests): {', '.join(fmt_p(p) for p in padj)}.",
             "", "Reading: high correlations and similar faithfulness mean the sqrt/zero-mask approximation is benign for the paper's claims and you can say so, citing these numbers. "
             "If a sqrt-aware projection is clearly more faithful, the method has an easy improvement (and eHYDRA should be described as an approximation)."]
    (od / "report.md").write_text("\n".join(lines) + "\n"); print("\n" + "\n".join(lines))
    pd.DataFrame(out).to_csv(od / "summary.csv", index=False)
    save_text(od / "fidelity_table.tex", latex_table(pd.DataFrame(out), "How closely eHYDRA's linearised projection tracks the real classifier and the square-root-aware projections (mean over datasets).",
                                                     "tab:projection_fidelity", col_format="lcc"))
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
