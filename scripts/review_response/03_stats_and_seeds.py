''' 03_stats_and_seeds.py -- Point 3: confidence intervals, effect sizes, multiplicity control, several seeds, and TF32 on vs off.

Two modes
  (A) --from-csv FILE [FILE ...]   RE-ANALYSE results you already have (no GPU, seconds). Accepts the repo's sample-level masking files
                                   (e.g. outputs/saliency/masking/hydra_samples.csv with columns dataset, fraction, mode, flipped,
                                   bounded_relative_score_drop [, model, seed]). Use --model HYDRA if the file holds several models.
  (B) default                      RE-RUN the headline experiment for --n-seeds independent HYDRA fits (kernel seeds) per dataset. With
                                   --compare-tf32 each seed is run twice, TF32 off and on, to show whether the conclusion depends on it.

What is computed (dataset = unit of analysis, as in the paper; seeds are averaged within a dataset first)
  * flip rate and bounded score drop for top / random / bottom masking, per fraction, with 95% bootstrap CIs over datasets
  * the family of 12 one-sided paired tests (3 fractions x 2 metrics x {top>random, top>bottom}): Wilcoxon p, Holm-adjusted p,
    Cohen's d_z, rank-biserial r, probability of superiority, Hodges-Lehmann shift, and the 95% CI of the mean difference
  * (B only) seed variability: SD across seeds of the headline gap, and the share of variance that is between-seed
  * (B + --compare-tf32) the TF32 on-minus-off difference in the headline gap, with CI

OUTPUT  outputs/review_response/03_stats/  per_seed_dataset.csv (B), stats_headline.csv, stats_family.csv, stats_family.tex, tf32_effect.csv, report.md

Usage:  python scripts/review_response/03_stats_and_seeds.py --from-csv outputs/saliency/masking/hydra_samples.csv --model HYDRA
        python scripts/review_response/03_stats_and_seeds.py --quick --n-seeds 3
        python scripts/review_response/03_stats_and_seeds.py --n-seeds 5 --compare-tf32          # 38-dataset subset
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, configure_numerics, effect_sizes, fit_hydra, fmt_p, get_device, holm,  # noqa: E402
                     latex_table, out_dir, resolve_datasets, resolve_path, save_text, wilcoxon_p)

METRICS = {"flip": "flip_rate", "drop": "bounded_drop"}


def run_seed(ds, seed, tf32, args, device):
    from classes.fast_eval import FastScorer, evaluate_masking_fast
    from classes.fast_projection import explain_batch
    configure_numerics(tf32)
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, seed, device)
    sample_df, _ = evaluate_masking_fast(model, xte, yte, importance_fn=lambda X: explain_batch(model, X), fractions=tuple(args.fractions),
                                         random_repeats=args.random_repeats, seed=seed, max_samples=args.max_samples_per_dataset, scorer=FastScorer(model))
    if sample_df.empty:
        return pd.DataFrame()
    g = sample_df.groupby(["fraction", "mode"]).agg(flip_rate=("flipped", "mean"), bounded_drop=("bounded_relative_score_drop", "mean"), n=("sample_idx", "nunique")).reset_index()
    g.insert(0, "tf32", tf32); g.insert(0, "seed", seed); g.insert(0, "dataset", ds)
    return g


def from_csv(paths, model_name):
    frames = []
    for p in paths:
        d = pd.read_csv(resolve_path(p))
        if model_name and "model" in d.columns:
            d = d[d.model == model_name]
        if "seed" not in d.columns:
            d["seed"] = 0
        d["tf32"] = np.nan
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    g = d.groupby(["dataset", "seed", "tf32", "fraction", "mode"], dropna=False).agg(flip_rate=("flipped", "mean"), bounded_drop=("bounded_relative_score_drop", "mean"),
                                                                                   n=("sample_idx", "nunique")).reset_index()
    return g


def dataset_level(df):
    ''' average seeds within dataset -> one number per (dataset, fraction, mode) '''
    return df.groupby(["dataset", "fraction", "mode"], as_index=False)[["flip_rate", "bounded_drop"]].mean()


def family(dl, n_boot):
    rows = []
    for frac in sorted(dl.fraction.unique()):
        sub = dl[dl.fraction == frac]
        for mkey, col in METRICS.items():
            piv = sub.pivot(index="dataset", columns="mode", values=col)
            for base in ("random", "bottom"):
                d = (piv["top"] - piv[base]).dropna().values
                es = effect_sizes(d); mean, lo, hi = bootstrap_ci(d, n_boot=n_boot)
                rows.append({"fraction": frac, "metric": mkey, "comparison": f"top > {base}", "n_datasets": len(d), "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                             "wilcoxon_p": wilcoxon_p(d, "greater"), "cohens_dz": es["cohens_dz"], "rank_biserial": es["rank_biserial"],
                             "prob_superiority": es["prob_superiority"], "hodges_lehmann": es["hodges_lehmann"], "datasets_top_greater": int((d > 0).sum())})
    f = pd.DataFrame(rows); f["p_holm"] = holm(f.wilcoxon_p.values)
    return f


def headline(dl, n_boot):
    rows = []
    for frac in sorted(dl.fraction.unique()):
        for mkey, col in METRICS.items():
            piv = dl[dl.fraction == frac].pivot(index="dataset", columns="mode", values=col)
            for mode in ("top", "random", "bottom"):
                m, lo, hi = bootstrap_ci(piv[mode].values, n_boot=n_boot)
                rows.append({"fraction": frac, "metric": mkey, "mode": mode, "mean": m, "ci_lo": lo, "ci_hi": hi, "n_datasets": int(piv[mode].notna().sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/03_stats")
    ap.add_argument("--from-csv", nargs="*", default=None)
    ap.add_argument("--model", default=None, help="Filter the 'model' column when using --from-csv (e.g. HYDRA).")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--compare-tf32", action="store_true")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if args.quick:
        args.max_samples_per_dataset = 10; args.random_repeats = 3
    od = out_dir(args)

    if args.from_csv:
        banner(f"03 statistics from existing CSV(s): {args.from_csv}")
        per = from_csv(args.from_csv, args.model)
        per.to_csv(od / "per_seed_dataset.csv", index=False)
    else:
        device = get_device(args); datasets = resolve_datasets(args)
        settings = [args.tf32] if not args.compare_tf32 else [False, True]
        banner(f"03 multi-seed run | {len(datasets)} datasets x {args.n_seeds} seeds x TF32 {settings} | device {device}")
        frames = []
        for i, ds in enumerate(datasets, 1):
            for tf in settings:
                for k in range(args.n_seeds):
                    seed = args.seed + k
                    f = od / "cache" / f"{ds}_seed{seed}_tf32{int(tf)}.csv"
                    if f.exists() and not args.force:
                        frames.append(pd.read_csv(f)); continue
                    print(f"[{i}/{len(datasets)}] {ds} seed {seed} TF32 {'on' if tf else 'off'}", flush=True)
                    try:
                        g = run_seed(ds, seed, tf, args, device)
                    except Exception as e:
                        print(f"   !! failed: {type(e).__name__}: {e}"); continue
                    if len(g):
                        f.parent.mkdir(exist_ok=True); g.to_csv(f, index=False); frames.append(g)
        per = pd.concat(frames, ignore_index=True)
        per["tf32"] = per["tf32"].astype(float); per.to_csv(od / "per_seed_dataset.csv", index=False)

    lines = ["# Statistics report", ""]
    tf_values = [v for v in per.tf32.dropna().unique()] if per.tf32.notna().any() else [None]
    for tf in tf_values:
        sub = per if tf is None else per[per.tf32 == tf]
        label = "from file" if tf is None else f"TF32 {'on' if tf else 'off'}"
        dl = dataset_level(sub); fam = family(dl, args.n_boot); head = headline(dl, args.n_boot)
        suffix = "" if tf is None or len(tf_values) == 1 else f"_tf32{int(tf)}"
        fam.to_csv(od / f"stats_family{suffix}.csv", index=False); head.to_csv(od / f"stats_headline{suffix}.csv", index=False)
        banner(f"RESULTS ({label}; {dl.dataset.nunique()} datasets; 95% bootstrap CIs over datasets)")
        h10 = head[(head.fraction.round(2) == 0.10) & (head.metric == "flip")]
        print("Flip rate at 10% masking: " + " | ".join(f"{r['mode']} {100 * r['mean']:.1f}% [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]" for _, r in h10.iterrows()))
        print(fam[["fraction", "metric", "comparison", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm", "cohens_dz", "rank_biserial", "prob_superiority"]].round(4).to_string(index=False))
        lines += [f"## {label}", f"* Flip rate at 10% masking: " + ", ".join(f"{r['mode']} {100 * r['mean']:.1f}% [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]" for _, r in h10.iterrows()),
                  f"* {int((fam.p_holm < 0.05).sum())} of {len(fam)} family tests significant after Holm correction (alpha 0.05).", ""]
        t = fam.copy(); t["Gap [95% CI]"] = [f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in zip(t.mean_diff, t.ci_lo, t.ci_hi)]
        t["p (Holm)"] = [fmt_p(p) for p in t.p_holm]; t["d_z"] = t.cohens_dz; t["P(sup)"] = t.prob_superiority
        t["Setting"] = [f"{int(100 * f)}\\%, {m}" for f, m in zip(t.fraction, t.metric)]
        t = t[["Setting", "comparison", "Gap [95% CI]", "p (Holm)", "d_z", "P(sup)"]].rename(columns={"comparison": "Test"})
        save_text(od / f"stats_family{suffix}.tex", latex_table(t, f"Paired tests across datasets ({label}); Holm-adjusted p-values over the 12-test family; d$_z$ is Cohen's paired effect size and P(sup) the share of datasets with a positive gap.",
                                                              f"tab:stats_family{suffix}", col_format="llccc c".replace(" ", ""), float_fmt="{:.2f}"))

    if per.seed.nunique() > 1:
        g = per[per.fraction.round(2) == 0.10]
        has_tf = bool(g.tf32.notna().any())
        piv = g.pivot_table(index=["dataset", "seed"] + (["tf32"] if has_tf else []), columns="mode", values="flip_rate").reset_index()
        piv["gap"] = piv["top"] - piv["random"]
        grp = ["tf32"] if has_tf else []
        by_seed = piv.groupby(grp + ["seed"])["gap"].mean()
        within = piv.groupby(grp + ["dataset"])["gap"].var(ddof=1).mean()
        total = piv.groupby(grp)["gap"].var(ddof=1).mean() if grp else piv["gap"].var(ddof=1)
        print("\nHeadline flip-rate gap (top - random, 10%), mean over datasets, per seed:"); print(by_seed.round(4).to_string())
        sd = by_seed.groupby(level=0).std().mean() if grp else by_seed.std()
        print(f"SD across seeds of the headline gap: {sd:.4f}; between-seed share of the variance of per-dataset gaps: {100 * within / total:.0f}%")
        lines += [f"* Seed variability: SD across seeds of the headline gap {sd:.4f}; between-seed share of variance {100 * within / total:.0f}%."]
        if has_tf and per.tf32.nunique() > 1:
            w = piv.pivot_table(index=["dataset", "seed"], columns="tf32", values="gap")
            d = (w[1.0] - w[0.0]).dropna().values
            if len(d):
                m, lo, hi = bootstrap_ci(d, n_boot=args.n_boot)
                pd.DataFrame([{"mean_gap_on_minus_off": m, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": wilcoxon_p(d), "n_pairs": len(d)}]).to_csv(od / "tf32_effect.csv", index=False)
                print(f"\nTF32 on minus off, headline flip gap: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (p={fmt_p(wilcoxon_p(d))}, {len(d)} dataset-seed pairs)")
                lines += [f"* TF32 on minus off, headline flip gap: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]. If this interval contains 0 and both settings give the same significance pattern, the headline conclusion does not depend on TF32."]
    (od / "report.md").write_text("\n".join(lines) + "\n"); print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
