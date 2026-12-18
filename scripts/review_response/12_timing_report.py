''' 12_timing_report.py -- what the explanation-time claims actually rest on. No GPU, seconds to run.

The paper's competitor timings (TSHAP 590/620/840 ms, Shapley 970 ms) and the 3-5x speed-up come from `explain_time_s` in the comparison run's
captum_timing_samples.csv, i.e. they are only comparable with eHYDRA's 0.185 s if both were measured on the SAME machine with the SAME eHYDRA code.
This script prints, per method, the median / IQR / n of those timings, the speed-ups relative to eHYDRA as logged in the run, and the speed-ups you
would quote against the optimised eHYDRA (pass its per-series time from 10_explain_speed.py with --ehydra-fast-ms).

Usage:
    python scripts/review_response/12_timing_report.py \\
        --timing-csv outputs/saliency/captum_comparison_tshap_full128 outputs/saliency/captum_comparison_full128 \\
        --ehydra-fast-ms 21 \\
        --output-dir outputs/review_response/12_timing
Then check the machine/date of those runs: if they were not run on this PC (RTX 3070, 16 cores) say so in the paper or re-run the comparison.
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import out_dir, resolve_path, save_text  # noqa: E402

NAME = {"hydra": "eHYDRA", "ehydra": "eHYDRA", "shapley_sampling": "Shapley", "mrsqm": "MrSQM", "tshap_zero": "TSHAP (zero)",
        "tshap_centroid": "TSHAP (centroid)", "tshap_train": "TSHAP (train)", "feature_ablation": "Feature Ablation"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing-csv", nargs="+", required=True, help="run directories or captum_timing_samples.csv files")
    ap.add_argument("--ehydra-fast-ms", type=float, default=None, help="optimised eHYDRA ms per series (from 10_explain_speed.py)")
    ap.add_argument("--output-dir", default="outputs/review_response/12_timing")
    args = ap.parse_args()
    od = out_dir(args)
    rows = []
    for p_ in args.timing_csv:
        q = resolve_path(p_)
        q = q / "captum_timing_samples.csv" if q.is_dir() else q
        f = pd.read_csv(q)
        col = "explain_time_s"
        mcol = "method" if "method" in f.columns else [c for c in f.columns if "method" in c][0]
        for m, g in f.groupby(mcol):
            t = g[col].dropna().values * 1000
            rows.append(dict(run=q.parent.name, method=NAME.get(m, m), n=len(t), median_ms=np.median(t), q25_ms=np.quantile(t, .25), q75_ms=np.quantile(t, .75),
                             n_datasets=g["dataset"].nunique() if "dataset" in g else np.nan))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.round(1).to_string(index=False))
    out = ["# Explanation-time report", "", "```", res.round(1).to_string(index=False), "```", ""]
    eh = res[res.method == "eHYDRA"]
    if len(eh):
        base = float(eh.median_ms.median())
        comp = res[res.method.isin(["Shapley", "TSHAP (zero)", "TSHAP (centroid)", "TSHAP (train)", "Feature Ablation"])].copy()
        comp["x_slower_than_logged_ehydra"] = comp.median_ms / base
        out += [f"Logged eHYDRA median: {base:.0f} ms", "```", comp[["run", "method", "median_ms", "x_slower_than_logged_ehydra"]].round(2).to_string(index=False), "```", ""]
        if args.ehydra_fast_ms:
            comp["x_slower_than_optimised_ehydra"] = comp.median_ms / args.ehydra_fast_ms
            out += [f"Against optimised eHYDRA ({args.ehydra_fast_ms:.1f} ms/series):", "```",
                    comp[["run", "method", "median_ms", "x_slower_than_optimised_ehydra"]].round(1).to_string(index=False), "```", ""]
    out += ["Interpretation: the 3-5x claim holds only if these runs were timed on one machine. Optimised speed-ups are an upper bound for batched use; "
           "single-series latency is the fair comparison for TSHAP/Shapley, which explain one series at a time."]
    text = "\n".join(out)
    save_text(od / "timing_report.md", text)
    res.to_csv(od / "timing_by_method.csv", index=False)
    print(f"\nall outputs in {od}")


if __name__ == "__main__":
    main()
