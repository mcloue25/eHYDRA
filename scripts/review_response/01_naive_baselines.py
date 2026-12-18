''' 01_naive_baselines.py -- Point 1: "add naive and untrained baselines and a stronger sanity check"

QUESTION
    Permutation controls removed only 42-50% of eHYDRA's top-minus-random gap, so more than half survives a randomised classifier.
    Is that surviving part just input structure -- i.e. would a saliency map with NO learned weights, or one that ignores HYDRA entirely,
    be almost as "faithful" under your masking protocol?

EXPLAINERS (all scored on the SAME fitted HYDRA model with the SAME masking / deletion code as the paper, except where noted)
    ehydra            the paper's saliency
    unit_weights      eHYDRA's projection with every feature weight = 1: only WHERE HYDRA's kernels fire, no learned weights
    abs_weights       |w|/sigma: learned magnitudes, signs discarded
    random_weights    Gaussian weights with the same scale as the real ones (untrained-classifier control)
    permuted_weights  real weights shuffled over features (the paper's weight-permutation control)
    shuffled_labels   classifier refitted on shuffled labels (the paper's label-permutation control; scored on ITS OWN predictions)
    random            uniform random saliency
    amplitude         |x - mean(x)|                         (no model at all)
    roughness         smoothed |first difference|           (no model at all)
    local_variance    rolling variance                      (no model at all)

OUTPUT (in --output-dir, default outputs/review_response/01_baselines)
    per_dataset_<name>.csv   raw per-dataset results (re-runs skip finished datasets unless --force)
    baselines_summary.csv    one row per explainer: gaps with 95% bootstrap CIs, effect sizes vs eHYDRA, Holm-adjusted p-values
    baselines_table.tex      ready-to-paste LaTeX table
    baselines_gap.pdf/png    figure

Usage:   python scripts/review_response/01_naive_baselines.py --quick            # smoke test (4 datasets, ~1-3 min)
         python scripts/review_response/01_naive_baselines.py                    # 38-dataset subset (the paper's setting)
         python scripts/review_response/01_naive_baselines.py --all-datasets     # full archive (use a GPU)
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, cluster_map, effect_sizes, fit_hydra, fmt_p, get_device, holm,  # noqa: E402
                     latex_table, out_dir, paired_bootstrap_ratio, resolve_datasets, save_text, wilcoxon_p)

EXPLAINERS = ["ehydra", "unit_weights", "abs_weights", "random_weights", "permuted_weights", "shuffled_labels",
              "random", "amplitude", "roughness", "local_variance"]
LABELS = {"ehydra": "eHYDRA", "unit_weights": "Unit weights (structure only)", "abs_weights": "Sign-free weights",
          "random_weights": "Random weights", "permuted_weights": "Permuted weights", "shuffled_labels": "Shuffled labels",
          "random": "Random saliency", "amplitude": "Amplitude |x-mean|", "roughness": "Roughness |dx|", "local_variance": "Local variance"}


def make_importance_fns(model, seed, shuffled_model, X_train_for_shuffle=None):
    from classes.fast_projection import explain_batch
    rng = np.random.default_rng(seed + 7)

    def window(L):
        return max(3, L // 20)

    fns = {
        "ehydra": lambda X: explain_batch(model, X),
        "unit_weights": lambda X: explain_batch(model, X, mode="unit"),
        "abs_weights": lambda X: explain_batch(model, X, mode="abs"),
        "random_weights": lambda X: explain_batch(model, X, mode="random", seed=seed),
        "permuted_weights": lambda X: explain_batch(model, X, mode="permuted", seed=seed),
        "random": lambda X: rng.random(X.shape).astype(np.float32),
        "amplitude": lambda X: np.abs(X - X.mean(1, keepdims=True)).astype(np.float32),
        "roughness": lambda X: uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=window(X.shape[1]), axis=1).astype(np.float32),
        "local_variance": lambda X: np.maximum(uniform_filter1d(X ** 2, size=window(X.shape[1]), axis=1)
                                               - uniform_filter1d(X, size=window(X.shape[1]), axis=1) ** 2, 0).astype(np.float32),
    }
    if shuffled_model is not None:
        fns["shuffled_labels"] = lambda X: explain_batch(shuffled_model, X)
    return fns


def run_dataset(ds, args, device):
    from classes.fast_eval import FastScorer, deletion_curves_fast, evaluate_masking_fast
    from classes.sanity_checks import refit_classifier_on_labels
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
    rng = np.random.default_rng(args.seed)
    shuffled = refit_classifier_on_labels(model, xtr, rng.permutation(np.asarray(ytr)))
    fns = make_importance_fns(model, args.seed, shuffled)
    rows, del_rows = [], []
    for name in EXPLAINERS:
        mdl = shuffled if name == "shuffled_labels" else model
        scorer = FastScorer(mdl)
        sample_df, _ = evaluate_masking_fast(mdl, xte, yte, importance_fn=fns[name], fractions=tuple(args.fractions),
                                             random_repeats=args.random_repeats, seed=args.seed, max_samples=args.max_samples_per_dataset, scorer=scorer)
        if sample_df.empty:
            continue
        g = sample_df.groupby(["fraction", "mode"]).agg(flip_rate=("flipped", "mean"), bounded_drop=("bounded_relative_score_drop", "mean"),
                                                        n=("sample_idx", "nunique")).reset_index()
        g.insert(0, "explainer", name); g.insert(0, "dataset", ds)
        rows.append(g)
        if not args.no_deletion:
            preds = scorer.predict(xte)
            idx = np.where(preds == yte)[0][:args.max_samples_per_dataset]
            if len(idx):
                imp = np.abs(fns[name](xte[idx]))
                d = deletion_curves_fast(scorer, xte[idx], preds[idx], imp)
                del_rows.append({"dataset": ds, "explainer": name, "aucs_top": d.aucs_top.mean(), "aucs_bottom": d.aucs_bottom.mean(),
                                 "f1s": d.f1s.mean(), "n": len(d)})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(del_rows)


def summarise(masks: pd.DataFrame, dele: pd.DataFrame, frac: float, clusters: dict, n_boot: int):
    wide = masks[masks.fraction == frac].pivot_table(index=["dataset", "explainer"], columns="mode", values=["flip_rate", "bounded_drop"]).reset_index()
    wide.columns = ["_".join([c for c in col if c]) for col in wide.columns]
    wide["gap_flip"] = wide["flip_rate_top"] - wide["flip_rate_random"]
    wide["gap_drop"] = wide["bounded_drop_top"] - wide["bounded_drop_random"]
    if not dele.empty:
        wide = wide.merge(dele[["dataset", "explainer", "aucs_top", "aucs_bottom", "f1s"]], on=["dataset", "explainer"], how="left")
    ref = wide[wide.explainer == "ehydra"].set_index("dataset")
    out = []
    names = [e for e in EXPLAINERS if e in set(wide.explainer)]
    p_vs = {"gap_flip": [], "gap_drop": []}
    for e in names:
        w = wide[wide.explainer == e].set_index("dataset")
        common = w.index.intersection(ref.index)
        row = {"explainer": LABELS[e], "key": e, "n_datasets": len(common)}
        for metric in ("gap_flip", "gap_drop") + (("aucs_top",) if "aucs_top" in wide else ()):
            v = w.loc[common, metric]; r = ref.loc[common, metric]
            m, lo, hi = bootstrap_ci(v.values, n_boot=n_boot)
            row[f"{metric}_mean"], row[f"{metric}_lo"], row[f"{metric}_hi"] = m, lo, hi
            row[f"{metric}_own_p"] = wilcoxon_p(v.values, "greater") if metric != "aucs_top" else np.nan   # does the explainer beat random at all?
            if e != "ehydra":
                d = (r - v).values                                                                       # eHYDRA minus baseline
                row[f"{metric}_p_vs_ehydra"] = wilcoxon_p(d)
                es = effect_sizes(d)
                row[f"{metric}_dz_vs_ehydra"], row[f"{metric}_prob_ehydra_better"] = es["cohens_dz"], es["prob_superiority"]
                # "share of eHYDRA's gap kept" is meaningless when eHYDRA's own gap is ~0 (few flips on easy datasets): report n/a instead of e.g. -260%
                ratio = paired_bootstrap_ratio(v.values, r.values, n_boot=n_boot) if abs(float(np.nanmean(r.values))) >= 0.02 else (np.nan, np.nan, np.nan)
                row[f"{metric}_retained"], row[f"{metric}_retained_lo"], row[f"{metric}_retained_hi"] = ratio
        out.append(row)
    df = pd.DataFrame(out)
    for metric in ("gap_flip", "gap_drop", "aucs_top"):
        col = f"{metric}_p_vs_ehydra"
        if col in df:
            mask = df.key != "ehydra"
            df.loc[mask, f"{metric}_p_holm"] = holm(df.loc[mask, col].values)
    return df, wide


def plot(summary: pd.DataFrame, path: Path, frac: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, metric, xl in zip(axes, ("gap_flip", "gap_drop"), ("Top$-$random flip-rate gap", "Top$-$random bounded score-drop gap")):
        s = summary.iloc[::-1]
        colours = ["#4C72B0" if k == "ehydra" else "#BFBFBF" for k in s.key]
        ax.barh(s.explainer, s[f"{metric}_mean"], color=colours, xerr=[s[f"{metric}_mean"] - s[f"{metric}_lo"], s[f"{metric}_hi"] - s[f"{metric}_mean"]],
                error_kw={"elinewidth": 1, "capsize": 2})
        ax.axvline(0, color="k", lw=0.6); ax.set_xlabel(xl)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(path.with_suffix(".pdf")); fig.savefig(path.with_suffix(".png"), dpi=200); plt.close(fig)
    print(f"  wrote {path.with_suffix('.pdf')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/01_baselines")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--primary-fraction", type=float, default=0.10)
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--no-deletion", action="store_true", help="Skip the deletion-curve (AUCS) part.")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if args.quick:
        args.max_samples_per_dataset = 10; args.random_repeats = 3
    device = get_device(args); od = out_dir(args); datasets = resolve_datasets(args); clusters = cluster_map(args)
    banner(f"01 naive baselines | {len(datasets)} datasets | device {device} | up to {args.max_samples_per_dataset} correct samples each")

    mask_frames, del_frames = [], []
    for i, ds in enumerate(datasets, 1):
        f_mask, f_del = od / f"per_dataset_{ds}_masking.csv", od / f"per_dataset_{ds}_deletion.csv"
        if f_mask.exists() and not args.force:
            print(f"[{i}/{len(datasets)}] {ds}: cached"); m = pd.read_csv(f_mask); d = pd.read_csv(f_del) if f_del.exists() else pd.DataFrame()
        else:
            print(f"[{i}/{len(datasets)}] {ds} ...", flush=True)
            try:
                m, d = run_dataset(ds, args, device)
            except Exception as e:                                                     # keep going: one bad dataset must not lose the run
                print(f"   !! {ds} failed: {type(e).__name__}: {e}"); continue
            m.to_csv(f_mask, index=False)
            if not d.empty:
                d.to_csv(f_del, index=False)
        mask_frames.append(m)
        if not d.empty:
            del_frames.append(d)
    if not mask_frames:
        sys.exit("no dataset finished")
    masks = pd.concat(mask_frames, ignore_index=True)
    dele = pd.concat(del_frames, ignore_index=True) if del_frames else pd.DataFrame()

    summary, wide = summarise(masks, dele, args.primary_fraction, clusters, args.n_boot)
    summary.to_csv(od / "baselines_summary.csv", index=False)
    wide.to_csv(od / "baselines_per_dataset_wide.csv", index=False)

    banner(f"RESULT at {int(args.primary_fraction * 100)}% masking ({summary.n_datasets.max()} datasets, 95% bootstrap CIs over datasets)")
    show = summary[["explainer", "gap_flip_mean", "gap_flip_lo", "gap_flip_hi", "gap_flip_retained", "gap_drop_mean", "gap_drop_retained"]
                   + (["aucs_top_mean"] if "aucs_top_mean" in summary else [])].copy()
    print(show.round(3).to_string(index=False))
    e = summary[summary.key == "ehydra"].iloc[0]
    print("\nHOW TO READ THIS")
    print(f"  eHYDRA top-minus-random flip gap = {e.gap_flip_mean:.3f}  [{e.gap_flip_lo:.3f}, {e.gap_flip_hi:.3f}].")
    for key in ("unit_weights", "amplitude", "random_weights", "permuted_weights"):
        r = summary[summary.key == key]
        if len(r):
            r = r.iloc[0]
            if not np.isfinite(r.gap_flip_retained):
                print(f"  {r.explainer:32s} n/a: eHYDRA's own flip gap is ~0 on these datasets, so 'share retained' is undefined (use more / harder datasets).")
                continue
            print(f"  {r.explainer:32s} keeps {100 * r.gap_flip_retained:5.0f}% of eHYDRA's flip gap "
                  f"(95% CI {100 * r.gap_flip_retained_lo:.0f}-{100 * r.gap_flip_retained_hi:.0f}%), eHYDRA better by dz={r.gap_flip_dz_vs_ehydra:.2f}, Holm p={fmt_p(r.get('gap_flip_p_holm'))}")
    print("  -> If 'unit weights' or 'amplitude' keep most of the gap, the surviving gap under permutation is input structure, and the paper should say so.")
    print("     If eHYDRA is clearly and significantly above all of them, the learned weights carry real signal beyond input structure.")

    tab = summary[["explainer", "gap_flip_mean", "gap_flip_lo", "gap_flip_hi", "gap_drop_mean", "gap_drop_lo", "gap_drop_hi", "gap_flip_retained"]].copy()
    tab["Flip gap [95% CI]"] = [f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in zip(tab.gap_flip_mean, tab.gap_flip_lo, tab.gap_flip_hi)]
    tab["Score-drop gap [95% CI]"] = [f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in zip(tab.gap_drop_mean, tab.gap_drop_lo, tab.gap_drop_hi)]
    tab["Share of eHYDRA flip gap"] = [("--" if k == "ehydra" else f"{100 * r:.0f}\\%") for k, r in zip(summary.key, tab.gap_flip_retained)]
    tab = tab.rename(columns={"explainer": "Explainer"})[["Explainer", "Flip gap [95% CI]", "Score-drop gap [95% CI]", "Share of eHYDRA flip gap"]]
    cap = (f"Naive and untrained baselines scored with the same masking protocol as eHYDRA at {int(args.primary_fraction * 100)}\\% masking "
           f"({int(summary.n_datasets.max())} datasets; 95\\% bootstrap CIs over datasets). Gaps are top minus random.")
    save_text(od / "baselines_table.tex", latex_table(tab, cap, "tab:naive_baselines", col_format="lccc"))
    plot(summary, od / "baselines_gap", args.primary_fraction)
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
