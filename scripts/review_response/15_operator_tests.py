''' 15_operator_tests.py -- paired tests on the output of 13_verify_baselines.py (perturbation_operator_gaps.csv). No GPU, seconds to run.

For each perturbation operator and each of gap_flip / gap_drop (top-minus-random at 10% masking), compares eHYDRA with every other explainer over datasets:
mean difference (eHYDRA - other) with a dataset-bootstrap CI, Wilcoxon p, Holm-adjusted over the other explainers, Cohen's d_z.
Positive difference = eHYDRA ahead.

Usage:
    python scripts/review_response/15_operator_tests.py --gaps-csv outputs/review_response/13_verify/perturbation_operator_gaps.csv \\
        --output-dir outputs/review_response/15_operator_tests
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import bootstrap_ci, effect_sizes, fmt_p, holm, out_dir, resolve_path, save_text, wilcoxon_p  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaps-csv", required=True)
    ap.add_argument("--output-dir", default="outputs/review_response/15_operator_tests")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    od = out_dir(args)
    G = pd.read_csv(resolve_path(args.gaps_csv))
    rows = []
    for metric in ("gap_flip", "gap_drop"):
        for op, g in G.groupby("op"):
            w = g.pivot(index="dataset", columns="explainer", values=metric)
            for e in [c for c in w.columns if c != "ehydra"]:
                d = (w["ehydra"] - w[e]).dropna()
                m, lo, hi = bootstrap_ci(d.values, n_boot=args.n_boot)
                rows.append(dict(metric=metric, op=op, other=e, n=len(d), diff=m, lo=lo, hi=hi, p=wilcoxon_p(d.values), dz=effect_sizes(d.values)["cohens_dz"]))
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for (metric, op), idx in R.groupby(["metric", "op"]).groups.items():
        R.loc[idx, "p_holm"] = holm(R.loc[idx, "p"].values)
    R["verdict"] = np.where((R.lo > 0) & (R.p_holm < 0.05), "eHYDRA ahead", np.where((R.hi < 0) & (R.p_holm < 0.05), "eHYDRA behind", "no difference"))
    pd.set_option("display.width", 220)
    text = []
    for metric in ("gap_flip", "gap_drop"):
        t = R[R.metric == metric].pivot(index="other", columns="op", values="verdict")
        d = R[R.metric == metric].pivot(index="other", columns="op", values="diff").round(3)
        print(f"\n{metric}: verdict (Holm, alpha 0.05)\n{t.to_string()}\n\nmean difference eHYDRA - other\n{d.to_string()}")
        text += [f"## {metric}", "```", t.to_string(), "", d.to_string(), "```", ""]
    R.to_csv(od / "operator_tests.csv", index=False)
    save_text(od / "operator_tests.md", "\n".join(text))
    print(f"\nall outputs in {od}")


if __name__ == "__main__":
    main()
