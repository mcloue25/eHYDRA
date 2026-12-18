''' 11_mrsqm_test.py -- backs (or refutes) the abstract's "eHYDRA is clearly more faithful than MrSQM". No GPU, seconds to run.

Reads the per-sample deletion CSV of a comparison run that contains BOTH eHYDRA ("hydra"/"ehydra") and MrSQM, averages samples within each dataset
(the unit of analysis in the paper), and tests the paired per-dataset differences: eHYDRA - MrSQM for aucs_top (higher = more faithful), aucs_bottom
and f1s. Reports mean difference with a dataset-bootstrap CI, Wilcoxon p, Cohen's d_z, rank-biserial r, probability of superiority, Hodges-Lehmann shift,
a Holm correction over the metrics, the same per cluster, and a paste-ready LaTeX sentence.

Usage (from the repo root):
    python scripts/review_response/11_mrsqm_test.py \\
        --deletion-csv outputs/saliency/captum_comparison_tshap_full128 \\
        --output-dir outputs/review_response/11_mrsqm_test
If MrSQM is in the other run, point --deletion-csv at that one (or pass both; the first run holding both methods is used).
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (bootstrap_ci, cluster_csv_path, effect_sizes, fmt_p, holm, out_dir, resolve_path, save_text,  # noqa: E402
                     wilcoxon_p)

EH = {"hydra", "ehydra"}
CL = {0: "High-freq", 1: "Smooth", 2: "Short/rough", 3: "Spiky"}
METRICS = [("aucs_top", "AUCS~top (higher = better)"), ("aucs_bottom", "AUCS~bottom"), ("f1s", "F1S~")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deletion-csv", nargs="+", required=True)
    ap.add_argument("--cluster-csv", default="outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv")
    ap.add_argument("--output-dir", default="outputs/review_response/11_mrsqm_test")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    od = out_dir(args)
    df = None
    for p_ in args.deletion_csv:
        q = resolve_path(p_)
        q = q / "captum_deletion_samples.csv" if q.is_dir() else q
        f = pd.read_csv(q)
        if "mrsqm" in set(f["method"]) and EH & set(f["method"]):
            df, src = f, q
            break
    if df is None:
        sys.exit("No given file contains both eHYDRA and MrSQM rows. Methods found: " +
                 "; ".join(f"{p_}" for p_ in args.deletion_csv))
    print(f"using {src}")
    df["m"] = np.where(df["method"].isin(EH), "ehydra", df["method"])
    df = df[df["m"].isin(["ehydra", "mrsqm"])]
    metrics = [(c, n) for c, n in METRICS if c in df.columns]
    per = df.groupby(["dataset", "m"])[[c for c, _ in metrics]].mean().unstack("m")
    cc = cluster_csv_path(args)
    cl = pd.read_csv(cc)[["dataset", "cluster"]].drop_duplicates().set_index("dataset")["cluster"] if cc else None
    lines = ["# eHYDRA vs MrSQM, paired over datasets", "", f"source: `{src}`", ""]
    rows = []
    for c, name in metrics:
        d = (per[(c, "ehydra")] - per[(c, "mrsqm")]).dropna()
        mean, lo, hi = bootstrap_ci(d.values, n_boot=args.n_boot)
        es = effect_sizes(d.values)
        rows.append(dict(metric=c, n_datasets=len(d), ehydra_mean=per[(c, "ehydra")].loc[d.index].mean(), mrsqm_mean=per[(c, "mrsqm")].loc[d.index].mean(),
                         mean_diff=mean, ci_lo=lo, ci_hi=hi, p=wilcoxon_p(d.values), n_ehydra_better=int((d > 0).sum()), n_mrsqm_better=int((d < 0).sum()), **{k: v for k, v in es.items() if k != "n"}))
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"].values)
    pd.set_option("display.width", 220)
    lines += ["## Per metric (difference = eHYDRA - MrSQM)", "```", res.round(4).to_string(index=False), "```", ""]
    if cl is not None:
        crow = []
        for c, _ in metrics:
            d = (per[(c, "ehydra")] - per[(c, "mrsqm")]).dropna()
            for k, g in d.groupby(cl.reindex(d.index)):
                m_, lo, hi = bootstrap_ci(g.values, n_boot=args.n_boot)
                crow.append(dict(metric=c, cluster=CL.get(int(k), k), n=len(g), mean_diff=m_, ci_lo=lo, ci_hi=hi, p=wilcoxon_p(g.values)))
        cres = pd.DataFrame(crow)
        lines += ["## Per cluster", "```", cres.round(4).to_string(index=False), "```", ""]
        cres.to_csv(od / "mrsqm_per_cluster.csv", index=False)
    res.to_csv(od / "mrsqm_paired_tests.csv", index=False)
    r = res[res.metric == "aucs_top"].iloc[0]
    claim = "SUPPORTED" if (r.ci_lo > 0 and r.p_holm < 0.05) else "NOT SUPPORTED: soften the abstract"
    def tp(x):
        f = fmt_p(x)
        return "<10^{-4}$" if f == "<1e-4" else f"={f}$"
    tex = (f"On AUCS\\~{{}}$_\\text{{top}}$, eHYDRA exceeds MrSQM on {r.n_ehydra_better} of {int(r.n_datasets)} datasets "
           f"(mean difference ${r.mean_diff:.3f}$, 95\\% bootstrap CI $[{r.ci_lo:.3f}, {r.ci_hi:.3f}]$; Wilcoxon $p{tp(r.p)}, "
           f"Holm-adjusted $p{tp(r.p_holm)}; "
           f" Cohen's $d_z={r.cohens_dz:.2f}$).")
    lines += [f"## Verdict on 'clearly more faithful than MrSQM' (AUCS~top): {claim}", "", "## Paste-ready sentence", "```latex", tex, "```"]
    text = "\n".join(lines)
    print(text)
    save_text(od / "mrsqm_report.md", text)
    print(f"\nall outputs in {od}")


if __name__ == "__main__":
    main()
