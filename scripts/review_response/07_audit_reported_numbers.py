''' 07_audit_reported_numbers.py -- Point 6: reconcile the numbers that disagree in the paper, from the raw per-sample files. No GPU, seconds to run.

KNOWN INCONSISTENCIES THIS RESOLVES
  1. TSHAP's overall means (0.366 / 0.407 / 0.423) do not match the size-weighted means of its cluster rows (0.382 / 0.436 / 0.463), while eHYDRA,
     Shapley and MrSQM do. Suspect: the repo aggregates differently in two places --
        overall  (CaptumComparison.deletion_curve_summary):   mean over DATASETS of per-dataset sample means
        clusters (CaptumComparison.cluster_level_analysis):    mean over SAMPLES inside the cluster
     which only agree if every dataset contributes the same number of samples for every method. Different sample counts per method (failures,
     timeouts, fewer correctly classified samples) break that. This script recomputes both ways, per method, and shows which one reproduces each
     number printed in the paper.
  2. eHYDRA 0.358 (Table 10) vs 0.357 (Table 13) vs 0.3762 (Feature Ablation tables): 0.3762 is the mean over the 126 datasets Feature Ablation ran on.
     With --fa-hindsight the script confirms that and prints what CBF and ECG200 (the two missing datasets) must average for the 128-dataset mean to hold.
  3. Coverage: which datasets / how many samples each method actually has.

INPUT   captum_deletion_samples.csv (columns: dataset, method, aucs_top, aucs_bottom, f1s [, sample_idx]) from each captum/TSHAP comparison run.
        Pass several runs with --deletion-csv A.csv B.csv; rows are concatenated (method names are kept).
OUTPUT  outputs/review_response/07_audit/  audit_report.md, audit_per_method.csv, audit_cluster.csv, audit_coverage.csv

Usage (one command per run directory; a directory is accepted and captum_deletion_samples.csv is read from it):
        python scripts/review_response/07_audit_reported_numbers.py \\
            --deletion-csv outputs/saliency/captum_comparison_tshap_full128 \\
            --output-dir outputs/review_response/07_audit_tshap_full128 \\
            --fa-hindsight "$(find outputs -name fa_hindsight_selection.csv | head -1)"
        python scripts/review_response/07_audit_reported_numbers.py \\
            --deletion-csv outputs/saliency/captum_comparison_full128 \\
            --output-dir outputs/review_response/07_audit_full128
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import cluster_csv_path, out_dir, resolve_path, save_text  # noqa: E402

NAME = {"hydra": "eHYDRA", "ehydra": "eHYDRA", "shapley_sampling": "Shapley", "mrsqm": "MrSQM", "tshap_zero": "TSHAP (zero)", "tshap_centroid": "TSHAP (centroid)",
        "tshap_train": "TSHAP (train)", "feature_ablation": "Feature Ablation", "windowshap": "WindowSHAP"}
CL = {0: "High-freq", 1: "Smooth", 2: "Short/rough", 3: "Spiky"}
PAPER_OVERALL = {"eHYDRA": [0.358, 0.357], "Shapley": [0.370, 0.369], "MrSQM": [0.246], "TSHAP (zero)": [0.366], "TSHAP (centroid)": [0.407], "TSHAP (train)": [0.423]}
PAPER_CLUSTER = {"eHYDRA": [0.285, 0.258, 0.390, 0.428], "Shapley": [0.197, 0.335, 0.421, 0.384], "MrSQM": [0.146, 0.242, 0.249, 0.268],
                 "TSHAP (zero)": [0.209, 0.341, 0.380, 0.407], "TSHAP (centroid)": [0.242, 0.390, 0.420, 0.442], "TSHAP (train)": [0.217, 0.396, 0.457, 0.456]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deletion-csv", nargs="+", required=True)
    ap.add_argument("--cluster-csv", default="outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv")
    ap.add_argument("--fa-hindsight", default=None, help="fa_hindsight_selection.csv (columns dataset, hydra_aucs_top).")
    ap.add_argument("--output-dir", default="outputs/review_response/07_audit")
    ap.add_argument("--tol", type=float, default=0.0015, help="A recomputed value 'reproduces' a paper value if within this tolerance.")
    args = ap.parse_args()
    od = out_dir(args)
    paths = []
    for p_ in args.deletion_csv:
        q = resolve_path(p_)
        paths.append(q / "captum_deletion_samples.csv" if q.is_dir() else q)
    frames = [pd.read_csv(q) for q in paths]
    if len(frames) > 1:
        seen = {}
        for q, f in zip(paths, frames):
            for m in f["method"].unique():
                seen.setdefault(m, []).append(q.parent.name)
        dup = {m: v for m, v in seen.items() if len(v) > 1}
        if dup:
            sys.exit("These methods occur in more than one file, so their rows would be double-counted:\n  " + "\n  ".join(f"{m}: {v}" for m, v in dup.items())
                     + "\nAudit each run directory separately (one command per run, different --output-dir).")
    df = pd.concat(frames, ignore_index=True)
    df["method_name"] = df["method"].map(NAME).fillna(df["method"])
    cc = cluster_csv_path(args)
    if cc is None:
        sys.exit("cluster CSV not found; pass --cluster-csv")
    cl = pd.read_csv(cc)[["dataset", "cluster"]].drop_duplicates()
    df = df.merge(cl, on="dataset", how="left")
    lines = ["# Audit of reported numbers", ""]

    # ---- coverage
    cov = df.groupby("method_name").agg(n_datasets=("dataset", "nunique"), n_samples=("aucs_top", "count")).reset_index()
    per_ds = df.groupby(["method_name", "dataset"]).size().rename("n").reset_index()
    spread = per_ds.groupby("method_name").n.agg(min_samples_per_dataset="min", median_samples_per_dataset="median", max_samples_per_dataset="max").reset_index()
    cov = cov.merge(spread, on="method_name"); cov.to_csv(od / "audit_coverage.csv", index=False)
    all_ds = set(df.dataset.unique())
    missing = {m: sorted(all_ds - set(g.dataset)) for m, g in df.groupby("method_name")}
    print("COVERAGE\n" + cov.to_string(index=False))
    lines += ["## Coverage", "```", cov.to_string(index=False), "```", ""]
    for m, miss in missing.items():
        if miss:
            lines.append(f"* {m} has no rows for {len(miss)} dataset(s): {', '.join(miss[:12])}{' ...' if len(miss) > 12 else ''}")
    uneven = [m for m, g in per_ds.groupby("method_name") if g.n.nunique() > 1]
    lines += ["", f"* Methods whose datasets do NOT all have the same number of samples: {', '.join(uneven) if uneven else 'none'} "
                  "(the overall and cluster aggregations in the repo only agree when this is empty)."]

    # ---- aggregations
    rows, crows = [], []
    for m, g in df.groupby("method_name"):
        dsm = g.groupby("dataset").aucs_top.mean()
        a_ds_mean = dsm.mean()                                           # repo overall: mean of dataset means
        b_sample = g.aucs_top.mean()                                     # sample-weighted overall
        gc = g.dropna(subset=["cluster"])
        cl_sample = gc.groupby("cluster").aucs_top.mean()                # repo cluster table: mean over samples in cluster
        cl_ds = gc.groupby(["cluster", "dataset"]).aucs_top.mean().groupby("cluster").mean()   # mean of dataset means in cluster
        n_ds = gc.groupby("cluster").dataset.nunique()
        c_weighted_sample = float((cl_sample * n_ds).sum() / n_ds.sum()) if len(n_ds) else np.nan
        d_weighted_ds = float((cl_ds * n_ds).sum() / n_ds.sum()) if len(n_ds) else np.nan
        rows.append({"method": m, "n_datasets": len(dsm), "overall_mean_of_dataset_means": a_ds_mean, "overall_sample_weighted": b_sample,
                     "size_weighted_cluster_means_sample_avg": c_weighted_sample, "size_weighted_cluster_means_dataset_avg": d_weighted_ds})
        for c in sorted(cl_sample.index):
            crows.append({"method": m, "cluster": CL.get(int(c), c), "n_datasets": int(n_ds[c]), "mean_over_samples": cl_sample[c], "mean_of_dataset_means": cl_ds[c]})
    agg = pd.DataFrame(rows); ca = pd.DataFrame(crows)
    agg.to_csv(od / "audit_per_method.csv", index=False); ca.to_csv(od / "audit_cluster.csv", index=False)
    print("\nOVERALL MEANS UNDER EACH AGGREGATION\n" + agg.round(4).to_string(index=False))

    lines += ["", "## Which aggregation reproduces the paper's overall numbers?", "",
              "| method | paper | mean of dataset means | sample-weighted | verdict |", "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        paper = PAPER_OVERALL.get(r.method)
        if not paper:
            continue
        ok_a = any(abs(r.overall_mean_of_dataset_means - p) <= args.tol for p in paper); ok_b = any(abs(r.overall_sample_weighted - p) <= args.tol for p in paper)
        verdict = "dataset-mean reproduces" if ok_a else ("sample-weighted reproduces" if ok_b else "NEITHER reproduces: different run or coverage")
        lines.append(f"| {r.method} | {'/'.join(f'{p:.3f}' for p in paper)} | {r.overall_mean_of_dataset_means:.4f} | {r.overall_sample_weighted:.4f} | {verdict} |")
    lines += ["", "## Cluster rows: which aggregation reproduces the paper's table?", "", "| method | cluster | paper | over samples | mean of dataset means | verdict |", "|---|---|---|---|---|---|"]
    order = ["High-freq", "Smooth", "Short/rough", "Spiky"]
    for m, vals in PAPER_CLUSTER.items():
        for cname, pv in zip(order, vals):
            r = ca[(ca.method == m) & (ca.cluster == cname)]
            if r.empty:
                continue
            r = r.iloc[0]
            ok_s, ok_d = abs(r.mean_over_samples - pv) <= args.tol, abs(r.mean_of_dataset_means - pv) <= args.tol
            lines.append(f"| {m} | {cname} | {pv:.3f} | {r.mean_over_samples:.4f} | {r.mean_of_dataset_means:.4f} | {'samples' if ok_s else ('dataset means' if ok_d else 'NEITHER')} |")

    # ---- the specific mismatch
    lines += ["", "## The TSHAP overall-vs-cluster mismatch", ""]
    for m in ("TSHAP (zero)", "TSHAP (centroid)", "TSHAP (train)", "eHYDRA", "Shapley"):
        r = agg[agg.method == m]
        if len(r):
            r = r.iloc[0]
            lines.append(f"* {m}: overall (dataset means) {r.overall_mean_of_dataset_means:.4f} vs size-weighted cluster means {r.size_weighted_cluster_means_sample_avg:.4f} "
                         f"(gap {r.overall_mean_of_dataset_means - r.size_weighted_cluster_means_sample_avg:+.4f}); datasets {int(r.n_datasets)}")
    lines += ["", "If the gap is ~0 for every method here, the two numbers in the paper came from DIFFERENT runs: re-generate both tables from one run. "
                  "If the gap appears only for methods with uneven sample counts, the repo's two aggregations disagree: use ONE aggregation for both tables (the dataset-mean one, the paper's unit of analysis)."]

    # ---- lowest datasets
    e = df[df.method_name == "eHYDRA"].groupby("dataset").aucs_top.mean().sort_values()
    lines += ["", "## Lowest eHYDRA AUCS~top datasets", e.head(8).round(3).to_string()]
    print("\nLowest eHYDRA AUCS~top datasets:\n" + e.head(8).round(3).to_string())

    # ---- FA 126 vs 128
    if args.fa_hindsight:
        h = pd.read_csv(resolve_path(args.fa_hindsight)); m126 = h.hydra_aucs_top.mean()
        e128 = df[df.method_name == "eHYDRA"].groupby("dataset").aucs_top.mean()
        lines += ["", "## Feature Ablation reference (126 vs 128 datasets)", f"* mean of hydra_aucs_top over the {len(h)} Feature Ablation datasets: {m126:.4f}"]
        extra = sorted(set(e128.index) - set(h.dataset))
        lines.append(f"* eHYDRA over all {len(e128)} datasets in the deletion file: {e128.mean():.4f}; datasets without Feature Ablation results: {', '.join(extra) or 'none'}")
        if extra:
            lines.append("* their eHYDRA AUCS~top: " + ", ".join(f"{d} {e128[d]:+.3f}" for d in extra))
    text = "\n".join(lines) + "\n"
    save_text(od / "audit_report.md", text)
    print(f"\nRead {od / 'audit_report.md'}")


if __name__ == "__main__":
    main()
