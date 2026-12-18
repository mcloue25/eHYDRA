''' 05_second_model_minirocket.py -- Point 5: does the eHYDRA idea generalise beyond HYDRA?

Model: MiniRocketLite (classes/minirocket_lite.py), a torch MiniRocket-style classifier. Its linear score splits EXACTLY over time positions, so the
same "copy each position's evidence to the 9 taps of its dilated receptive field" projection needs no approximation. For each dataset this script
  * fits the model and reports accuracy (optionally next to aeon's MiniRocketClassifier, --check-accuracy)
  * verifies exactness: sum over positions of evidence == decision score - intercept (relative error ~1e-7)
  * scores the saliency with the paper's masking protocol against random and amplitude baselines (same fitted model, same code)
  * optionally (--with-hydra) runs eHYDRA on the same datasets for a side-by-side

Wording for the paper: "a MiniRocket-style model" (not bit-identical to MiniRocket); say the projection is exact here but approximate for HYDRA.

OUTPUT  outputs/review_response/05_minirocket/  per_dataset.csv, summary.csv, minirocket_table.tex, report.md

Usage:  python scripts/review_response/05_second_model_minirocket.py --quick
        python scripts/review_response/05_second_model_minirocket.py --with-hydra --check-accuracy        # 38-dataset subset
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, fit_hydra, fmt_p, get_device, latex_table, out_dir, resolve_datasets, save_text,  # noqa: E402
                     wilcoxon_p)


def gap(sample_df):
    g = sample_df.groupby("mode").agg(f=("flipped", "mean"), d=("bounded_relative_score_drop", "mean"))
    return float(g.loc["top", "f"] - g.loc["random", "f"]), float(g.loc["top", "d"] - g.loc["random", "d"])


def run_dataset(ds, args, device):
    from classes.fast_eval import FastScorer, evaluate_masking_fast
    from classes.fast_projection import explain_batch
    from classes.minirocket_lite import MiniRocketLite, completeness_check
    from utils.data_utils import load_dataset
    xtr, ytr, xte, yte, _ = load_dataset(ds)
    mr = MiniRocketLite(num_features=args.num_features, seed=args.seed, device=device).fit(xtr, ytr)
    sc = mr.scorer(); acc = float((sc.predict(xte) == yte).mean())
    rng = np.random.default_rng(args.seed + 3)
    row = {"dataset": ds, "n_features": mr.F_total, "accuracy_minirocket_lite": acc, "completeness_rel_error": completeness_check(mr, xte[:min(20, len(xte))])}
    fns = {"eMiniRocket": lambda X: mr.explain_batch(X), "eMiniRocket_centred": lambda X: mr.explain_batch(X, center=True), "random": lambda X: rng.random(X.shape).astype(np.float32),
           "amplitude": lambda X: np.abs(X - X.mean(1, keepdims=True)).astype(np.float32)}
    for name, fn in fns.items():
        s, _ = evaluate_masking_fast(mr, xte, yte, importance_fn=fn, fractions=(args.fraction,), random_repeats=args.random_repeats, seed=args.seed,
                                     max_samples=args.max_samples_per_dataset, scorer=sc)
        if s.empty:
            continue
        row[f"gap_flip_{name}"], row[f"gap_drop_{name}"] = gap(s)
    if args.check_accuracy:
        from aeon.classification.convolution_based import MiniRocketClassifier
        row["accuracy_aeon_minirocket"] = float((MiniRocketClassifier(random_state=args.seed).fit(xtr[:, None, :], ytr).predict(xte[:, None, :]) == yte).mean())
    if args.with_hydra:
        model, (xtr2, ytr2, xte2, yte2) = fit_hydra(ds, args.seed, device)
        s, _ = evaluate_masking_fast(model, xte2, yte2, importance_fn=lambda X: explain_batch(model, X), fractions=(args.fraction,), random_repeats=args.random_repeats,
                                     seed=args.seed, max_samples=args.max_samples_per_dataset, scorer=FastScorer(model))
        if not s.empty:
            row["gap_flip_eHYDRA"], row["gap_drop_eHYDRA"] = gap(s)
        row["accuracy_hydra"] = float((FastScorer(model).predict(xte2) == yte2).mean())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/05_minirocket")
    ap.add_argument("--num-features", type=int, default=9996)
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--with-hydra", action="store_true")
    ap.add_argument("--check-accuracy", action="store_true", help="Also fit aeon's MiniRocketClassifier (needs numba; first call compiles for a minute).")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if args.quick:
        args.num_features = 2000; args.max_samples_per_dataset = 10; args.random_repeats = 3
    device = get_device(args); od = out_dir(args); datasets = resolve_datasets(args)
    banner(f"05 MiniRocket-style second model | {len(datasets)} datasets | {args.num_features} features | device {device}")
    rows = []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds} ...", flush=True)
        try:
            r = run_dataset(ds, args, device)
        except Exception as e:
            print(f"   !! {ds} failed: {type(e).__name__}: {e}"); continue
        rows.append(r); print(f"   accuracy {100 * r['accuracy_minirocket_lite']:.1f}% | completeness error {r['completeness_rel_error']:.1e} | flip gap eMiniRocket {r.get('gap_flip_eMiniRocket', float('nan')):+.3f}")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("nothing finished")
    df.to_csv(od / "per_dataset.csv", index=False)
    out = []
    for name in ("eMiniRocket", "eMiniRocket_centred", "amplitude", "random") + (("eHYDRA",) if args.with_hydra else ()):
        if f"gap_flip_{name}" not in df:
            continue
        r = {"Explainer": name}
        for metric, lab in (("flip", "Flip gap"), ("drop", "Score-drop gap")):
            m, lo, hi = bootstrap_ci(df[f"gap_{metric}_{name}"].dropna().values, n_boot=args.n_boot); r[lab] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        r["p (top>random)"] = fmt_p(wilcoxon_p(df[f"gap_flip_{name}"].dropna().values, "greater")); out.append(r)
    summ = pd.DataFrame(out); summ.to_csv(od / "summary.csv", index=False)
    banner("RESULTS (top minus random at %d%% masking; 95%% bootstrap CIs over %d datasets)" % (int(100 * args.fraction), len(df)))
    print(summ.to_string(index=False))
    print(f"\nExactness: max relative error of 'sum of per-position evidence == decision - intercept' over datasets: {df.completeness_rel_error.max():.1e}")
    print(f"Accuracy of MiniRocketLite: mean {100 * df.accuracy_minirocket_lite.mean():.1f}%" + (f" vs aeon MiniRocket {100 * df.accuracy_aeon_minirocket.mean():.1f}%" if "accuracy_aeon_minirocket" in df else ""))
    lines = ["# Second-model report", f"* {len(df)} datasets; exactness max rel. error {df.completeness_rel_error.max():.1e}.", "```", summ.to_string(index=False), "```",
             "Reading: if eMiniRocket's gap is clearly above random AND above amplitude, the projection idea generalises across the ROCKET family; say it in the paper as "
             "'the same projection is exact for a MiniRocket-style model (decomposition error ~1e-7) and its saliency passes the same masking test'."]
    (od / "report.md").write_text("\n".join(lines) + "\n")
    save_text(od / "minirocket_table.tex", latex_table(summ, "The projection applied to a MiniRocket-style model (exact decomposition), same masking protocol; top minus random.", "tab:minirocket", col_format="lccc"))
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
