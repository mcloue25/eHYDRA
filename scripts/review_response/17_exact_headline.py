''' 17 -- Is eHYDRA-exact a safe headline? Exact (completeness-preserving) vs linear projection on the real archive.

Place at <repo>/scripts/review_response/17_exact_headline.py   (needs classes/design_space.py, classes/fast_eval.py).

For every dataset it fits HYDRA once and scores, on the same correctly classified test series and the same masking code:
    eHYDRA-lin     the paper's closed-form projection
    eHYDRA-exact   exact contribution, renormalised taps  (Spec(weight="contrib", edge="renorm"))
    unit weights   structure-only control
and reports paired differences  exact - lin  with bootstrap CIs, Wilcoxon and Holm over metrics:
    flip-rate gap and score-drop gap (top - random, 10% masking, global-mean fill), AUCS_top, AUCS_bottom, F1S, and COMPLETENESS
    (correlation across series between sum(map) and decision score - intercept; relative error).

This answers: "does making the exact form the headline cost anything on the paper's own faithfulness metrics?"

Usage:  python scripts/review_response/17_exact_headline.py --quick
        python scripts/review_response/17_exact_headline.py --all-datasets --output-dir outputs/review_response/17_exact_128
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, effect_sizes, fit_hydra, fmt_p, get_device, holm, latex_table, out_dir,   # noqa: E402
                     resolve_datasets, save_text, wilcoxon_p)
from classes.design_space import Spec, explain_specs                                                                                # noqa: E402

SPECS = {"lin": Spec(), "exact": Spec(weight="contrib", edge="renorm"), "unit": Spec(weight="unit")}
LABEL = {"lin": "eHYDRA (linear)", "exact": "eHYDRA-exact", "unit": "Unit weights"}


def run_dataset(ds, args, device):
    from classes.fast_eval import FastScorer, deletion_curves_fast, evaluate_masking_fast
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
    xte = np.asarray(xte, dtype=np.float32).reshape(len(xte), -1)
    scorer = FastScorer(model)
    preds = scorer.predict(xte)
    idx = np.where(preds == yte)[0][:args.max_samples_per_dataset]
    rows = []
    for key, sp in SPECS.items():
        fn = lambda X, sp=sp: explain_specs(model, X, [sp], seed=args.seed)[sp]
        sdf, _ = evaluate_masking_fast(model, xte, yte, importance_fn=fn, fractions=(args.fraction,), random_repeats=args.random_repeats,
                                       seed=args.seed, max_samples=args.max_samples_per_dataset, scorer=scorer)
        if sdf.empty:
            continue
        g = sdf.groupby("mode").agg(f=("flipped", "mean"), d=("bounded_relative_score_drop", "mean"))
        row = {"dataset": ds, "variant": key, "gap_flip": g.loc["top", "f"] - g.loc["random", "f"], "gap_drop": g.loc["top", "d"] - g.loc["random", "d"],
               "n": len(idx)}
        if len(idx):
            maps, ex = explain_specs(model, xte[idx], [sp], seed=args.seed, return_target=True)
            d = deletion_curves_fast(scorer, xte[idx], preds[idx], np.abs(maps[sp]))
            row.update(aucs_top=d.aucs_top.mean(), aucs_bottom=d.aucs_bottom.mean(), f1s=d.f1s.mean())
            tot, tg = ex["total"][sp], ex["target"]
            row["complete_corr"] = float(np.corrcoef(tot, tg)[0, 1]) if len(tot) > 2 and tot.std() > 0 and tg.std() > 0 else np.nan
            row["complete_relerr"] = float(np.median(np.abs(tot - tg) / (np.abs(tg) + 1e-6)))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/17_exact_headline")
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--random-repeats", type=int, default=5)
    args = ap.parse_args()
    device = get_device(args)
    out = out_dir(args)
    datasets = resolve_datasets(args)
    banner(f"17 eHYDRA-exact vs linear | {len(datasets)} datasets | device {device}")
    frames = []
    for i, ds in enumerate(datasets, 1):
        f = out / f"per_dataset_{ds}.csv"
        if f.exists() and not args.force:
            frames.append(pd.read_csv(f)); print(f"[{i}/{len(datasets)}] {ds}: cached"); continue
        try:
            df = run_dataset(ds, args, device)
        except Exception as e:                                                    # noqa: BLE001
            print(f"[{i}/{len(datasets)}] {ds}: skipped ({e})"); continue
        df.to_csv(f, index=False); frames.append(df); print(f"[{i}/{len(datasets)}] {ds}: done", flush=True)
    allv = pd.concat(frames, ignore_index=True)
    allv.to_csv(out / "all.csv", index=False)

    banner("RESULT  paired differences (variant - linear), mean over datasets, 95% bootstrap CI")
    metrics = ["gap_flip", "gap_drop", "aucs_top", "aucs_bottom", "f1s", "complete_corr"]
    wide = {m: allv.pivot_table(index="dataset", columns="variant", values=m) for m in metrics if m in allv}
    rows = []
    for key in ("exact", "unit"):
        for m, w in wide.items():
            if key not in w or "lin" not in w:
                continue
            d = (w[key] - w["lin"]).dropna().values
            mean_, lo, hi = bootstrap_ci(d)
            rows.append({"variant": LABEL[key], "metric": m, "lin_mean": float(w["lin"].mean()), "variant_mean": float(w[key].mean()), "diff": mean_, "ci_lo": lo,
                         "ci_hi": hi, "p": wilcoxon_p(d), "n": len(d), "dz": effect_sizes(d)["cohens_dz"]})
    res = pd.DataFrame(rows)
    ok = res["metric"] != "complete_corr"
    res.loc[ok, "p_holm"] = holm(res.loc[ok, "p"].values)
    res.to_csv(out / "exact_vs_lin.csv", index=False)
    with pd.option_context("display.width", 220):
        print(res.round(4).to_string(index=False))
    ex = allv[allv.variant == "exact"]
    print(f"\ncompleteness of eHYDRA-exact: mean corr {ex.complete_corr.mean():.4f}, median relative error {ex.complete_relerr.median():.2e}")
    lin = allv[allv.variant == "lin"]
    print(f"completeness of eHYDRA (linear): mean corr {lin.complete_corr.mean():.3f}")

    tex = res[res.variant == LABEL["exact"]][["metric", "lin_mean", "variant_mean", "diff", "ci_lo", "ci_hi", "p_holm"]].copy()
    save_text(out / "exact_vs_lin_table.tex", latex_table(tex, "eHYDRA-exact versus the linear projection on the archive (paired over datasets).", "tab:exact_vs_lin"))
    save_text(out / "report.md", "# eHYDRA-exact vs linear\n\n```\n" + res.round(4).to_string(index=False) + "\n```\n")
    print(f"\nall outputs in {out}")


if __name__ == "__main__":
    main()
