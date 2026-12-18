''' 08_f1s_diagnosis.py -- Point 7: why does eHYDRA rank 5th of 6 on F1S~, and why is AUCS~top NEGATIVE on datasets such as HandOutlines?

F1S~ = harmonic mean of AUCS~top and (1 - AUCS~bottom). It is low when (a) deleting the top-ranked timesteps does not hurt the predicted-class
score, or (b) deleting the BOTTOM-ranked timesteps hurts it. The paper ranks every method by |attribution|. For eHYDRA that mixes evidence that
SUPPORTS the predicted class with evidence that OPPOSES it, and it lets supporting and opposing contributions CANCEL inside one time step.

HYPOTHESES TESTED (all on the same fitted model and the paper's deletion curve)
  H1 sign mix        ranking by |S| puts strongly opposing regions at the top, so deleting them RAISES the score  -> negative AUCS~top.
                     Test: rank by the SIGNED evidence for the predicted class instead.
  H2 cancellation    a time step with large positive and large negative contributions has small |S| (looks unimportant) but deleting it
                     changes the score. Test: rank by GROSS importance (sum of |contributions|), and measure how often "bottom" steps are high-gross.
  H3 edge effects    taps that fall outside the series are dropped, so |S| is systematically different at the ends.
  H4 degenerate normaliser   AUCS~ divides by |score(x) - score(fully masked x)|; when that is ~0, clipped ratios are noise, not signal.

IMPORTANT FAIRNESS NOTE: if a different ranking rule helps eHYDRA, the same rule must be applied to TSHAP / Shapley / Feature Ablation (they were also
ranked by |attribution|) before changing any comparison in the paper. This script only tells you whether the weakness is a ranking artefact.

OUTPUT  outputs/review_response/08_f1s/  per_dataset.csv, summary.csv, diagnostics.csv, negative_datasets.csv, report.md, f1s_variants_table.tex

Usage:  python scripts/review_response/08_f1s_diagnosis.py --quick
        python scripts/review_response/08_f1s_diagnosis.py                       # 38-dataset subset
        python scripts/review_response/08_f1s_diagnosis.py --all-datasets        # needed to see HandOutlines / CBF / ECG200
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (add_common_args, banner, bootstrap_ci, cluster_map, effect_sizes, fit_hydra, fmt_p, get_device, holm, latex_table,  # noqa: E402
                     out_dir, resolve_datasets, save_text, wilcoxon_p)

VARIANTS = {"abs_net": "|S| (paper)", "signed_support": "Signed evidence for predicted class", "positive_part": "Positive part of signed evidence", "gross": "Gross |contribution|"}


def run_dataset(ds, args, device):
    from classes.fast_eval import FastScorer, deletion_curves_fast
    from classes.fast_projection import explain_batch
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
    sc = FastScorer(model)
    preds = sc.predict(xte)
    idx = np.where(preds == yte)[0][:args.max_samples_per_dataset]
    if len(idx) == 0:
        return [], {}
    X, pl = xte[idx], preds[idx]
    S = explain_batch(model, X); G = explain_batch(model, X, gross=True)
    binary = len(np.asarray(model.classifier.classes_)) == 2
    orient = np.where(pl == 1, 1.0, -1.0) if binary else np.ones(len(X))       # binary maps explain the class-1 direction; flip when class 0 was predicted
    Sor = S * orient[:, None]
    imps = {"abs_net": np.abs(S), "signed_support": Sor, "positive_part": np.maximum(Sor, 0), "gross": G}
    rows = []
    for name, imp in imps.items():
        d = deletion_curves_fast(sc, X, pl, imp)
        rows.append({"dataset": ds, "variant": name, "aucs_top": d.aucs_top.mean(), "aucs_bottom": d.aucs_bottom.mean(), "f1s": d.f1s.mean(),
                     "frac_series_negative_aucs_top": float((d.aucs_top < 0).mean()), "n": len(d)})
        if name == "abs_net":
            denom_ratio = d.denom / (np.abs(d.score_before) + 1e-8)
            degenerate = float((denom_ratio < 0.05).mean())
    # diagnostics
    L = X.shape[1]; edge = max(1, int(0.05 * L))
    net_over_gross = float(np.mean(np.abs(S).sum(1) / (G.sum(1) + 1e-12)))
    rho = float(np.nanmean([spearmanr(np.abs(S[i]), G[i]).correlation for i in range(len(X))])) if L > 3 else np.nan
    cancel = []
    for i in range(len(X)):
        k = max(1, int(0.1 * L)); bottom = np.argsort(np.abs(S[i]))[:k]
        cancel.append(float((G[i][bottom] > np.median(G[i])).mean()))
    interior = slice(edge, L - edge)
    ratio_edge_net = float(np.mean([(np.abs(S[i][:edge]).mean() + np.abs(S[i][-edge:]).mean()) / 2 / (np.abs(S[i][interior]).mean() + 1e-12) for i in range(len(X))]))
    ratio_edge_gross = float(np.mean([(G[i][:edge].mean() + G[i][-edge:].mean()) / 2 / (G[i][interior].mean() + 1e-12) for i in range(len(X))]))
    diag = {"dataset": ds, "length": L, "n": len(X), "net_over_gross": net_over_gross, "spearman_abs_vs_gross": rho,
            "bottom_steps_with_above_median_gross": float(np.mean(cancel)), "edge_to_interior_net": ratio_edge_net, "edge_to_interior_gross": ratio_edge_gross,
            "degenerate_denominator_frac": degenerate}
    return rows, diag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/08_f1s")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if args.quick:
        args.max_samples_per_dataset = 10
    device = get_device(args); od = out_dir(args); datasets = resolve_datasets(args); clusters = cluster_map(args)
    banner(f"08 F1S~ diagnosis | {len(datasets)} datasets | device {device}")
    rows, diags = [], []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds} ...", flush=True)
        try:
            r, d = run_dataset(ds, args, device)
        except Exception as e:
            print(f"   !! {ds} failed: {type(e).__name__}: {e}"); continue
        rows += r
        if d:
            diags.append(d)
    df = pd.DataFrame(rows); dg = pd.DataFrame(diags)
    if df.empty:
        sys.exit("nothing finished")
    df["cluster"] = df.dataset.map(clusters); df.to_csv(od / "per_dataset.csv", index=False); dg.to_csv(od / "diagnostics.csv", index=False)

    base = df[df.variant == "abs_net"].set_index("dataset")
    out, pvals = [], []
    for v in VARIANTS:
        w = df[df.variant == v].set_index("dataset"); common = w.index.intersection(base.index)
        row = {"variant": VARIANTS[v], "key": v, "n_datasets": len(common)}
        for m in ("aucs_top", "aucs_bottom", "f1s"):
            mean, lo, hi = bootstrap_ci(w.loc[common, m].values, n_boot=args.n_boot)
            row[f"{m}"], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        row["datasets_with_negative_aucs_top"] = int((w.loc[common, "aucs_top"] < 0).sum())
        if v != "abs_net":
            d = (w.loc[common, "f1s"] - base.loc[common, "f1s"]).values
            row["f1s_gain_vs_paper"] = float(np.mean(d)); row["f1s_gain_lo"], row["f1s_gain_hi"] = bootstrap_ci(d, n_boot=args.n_boot)[1:]
            row["f1s_p"] = wilcoxon_p(d); row["f1s_dz"] = effect_sizes(d)["cohens_dz"]
            row["aucs_top_gain_vs_paper"] = float(np.mean((w.loc[common, "aucs_top"] - base.loc[common, "aucs_top"]).values))
        out.append(row)
    sm = pd.DataFrame(out)
    mask = sm.key != "abs_net"; sm.loc[mask, "f1s_p_holm"] = holm(sm.loc[mask, "f1s_p"].values)
    sm.to_csv(od / "summary.csv", index=False)
    neg = base[base.aucs_top < 0][["aucs_top", "aucs_bottom", "f1s"]].sort_values("aucs_top"); neg.to_csv(od / "negative_datasets.csv")

    banner("RESULT: deletion-curve scores under different rankings (means over datasets, 95% bootstrap CI)")
    show = sm[["variant", "aucs_top", "aucs_bottom", "f1s", "f1s_lo", "f1s_hi", "datasets_with_negative_aucs_top", "f1s_gain_vs_paper", "f1s_p_holm"]].copy()
    print(show.round(3).to_string(index=False))
    banner("DIAGNOSTICS (means over datasets)")
    print(dg[["net_over_gross", "spearman_abs_vs_gross", "bottom_steps_with_above_median_gross", "edge_to_interior_net", "edge_to_interior_gross", "degenerate_denominator_frac"]].mean().round(3).to_string())
    print(f"\nDatasets with NEGATIVE AUCS~top under the paper's |S| ranking: {len(neg)} of {len(base)}")
    if len(neg):
        print(neg.round(3).head(12).to_string())

    p = sm[sm.key == "abs_net"].iloc[0]; s_ = sm[sm.key == "signed_support"].iloc[0]; g_ = sm[sm.key == "gross"].iloc[0]
    lines = ["# F1S~ diagnosis", "",
             f"* Paper ranking |S|: AUCS~top {p.aucs_top:.3f}, AUCS~bottom {p.aucs_bottom:.3f}, F1S~ {p.f1s:.3f}; {int(p.datasets_with_negative_aucs_top)} datasets have negative AUCS~top.",
             f"* H1 (sign mix): signed ranking gives F1S~ {s_.f1s:.3f} (gain {s_.f1s_gain_vs_paper:+.3f}, 95% CI [{s_.f1s_gain_lo:+.3f}, {s_.f1s_gain_hi:+.3f}], Holm p {fmt_p(s_.get('f1s_p_holm'))}); "
             f"negative-AUCS~top datasets: {int(s_.datasets_with_negative_aucs_top)}.",
             f"* H2 (cancellation): gross ranking gives F1S~ {g_.f1s:.3f} (gain {g_.f1s_gain_vs_paper:+.3f}); on average the net map is {100 * dg.net_over_gross.mean():.0f}% of the gross map, and "
             f"{100 * dg.bottom_steps_with_above_median_gross.mean():.0f}% of the 'bottom 10%' steps by |S| have above-median gross importance (near 0% if |S| and gross importance agreed; near 50% means the net map says nothing about gross importance, i.e. heavy cancellation).",
             f"* H3 (edges): edge/interior ratio of |S| is {dg.edge_to_interior_net.mean():.2f} (gross: {dg.edge_to_interior_gross.mean():.2f}); 1.0 would mean no edge effect.",
             f"* H4 (degenerate normaliser): {100 * dg.degenerate_denominator_frac.mean():.1f}% of series have |score(x) - score(fully masked)| below 5% of |score(x)|.",
             "", "How to read it: a clear F1S~ gain for the signed or gross ranking means the weakness is partly a ranking artefact, not a failure of the projection. "
             "Before changing the paper, re-rank TSHAP / Shapley / Feature Ablation with the SAME rule (edit np.abs in classes/captum_comparison.py) and re-run the comparison."]
    (od / "report.md").write_text("\n".join(lines) + "\n"); print("\n" + "\n".join(lines))
    t = sm[["variant", "aucs_top", "aucs_bottom", "f1s", "datasets_with_negative_aucs_top"]].copy(); t.columns = ["Ranking rule", "AUCS~top", "AUCS~bottom", "F1S~", "Datasets with AUCS~top<0"]
    save_text(od / "f1s_variants_table.tex", latex_table(t, "eHYDRA deletion-curve scores under different importance rankings (mean over datasets).", "tab:f1s_rankings", col_format="lcccc"))
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
