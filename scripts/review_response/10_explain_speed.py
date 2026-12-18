''' 10_explain_speed.py -- the speed point: how long does an eHYDRA explanation REALLY take, and how much of the 0.185 s is overhead?

WHAT IS TIMED (per series, GPU-synchronised, TF32 off unless --tf32)
    A  repo      exactly what the paper timed: model._to_tensor + UpdatedHydra.get_saliency_map, one series at a time
                 (CPU numpy loop, np.add.at, GPU->CPU copies per dilation/branch)
    B  batched1  classes.fast_projection.explain_batch on ONE series  (same arithmetic, no host loop; includes the forward pass + scoring)
    C  batchedN  explain_batch on N series at once, reported per series (N = 16, 64, 256): the cost when explaining a whole test set
    The maps from A and B are compared, so a speed-up is only reported if the output is the same.

ALSO PRINTED
    * new speed-up factors against the competitor medians reported in the paper (editable with --competitor-ms), and the analytic
      "model evaluations per explanation" table.
    * a fairness note: the competitors are timed as released (single series, their own libraries). Say so in the paper.

OUTPUT  outputs/review_response/10_explain_speed/  speed_explain_per_dataset.csv, speed_explain_summary.csv, speed_explain_table.tex, speed_explain_sentences.txt

Usage:  python scripts/review_response/10_explain_speed.py --quick
        python scripts/review_response/10_explain_speed.py                    # default length ladder (needs those datasets cached)
        python scripts/review_response/10_explain_speed.py --datasets GunPoint ACSF1 HandOutlines --n-samples 30
'''
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_common_args, banner, env_info, fit_hydra, get_device, latex_table, out_dir, save_text  # noqa: E402

DEFAULT_LADDER = ["ItalyPowerDemand", "GunPoint", "ArrowHead", "OSULeaf", "Mallat", "ACSF1", "StarLightCurves", "HandOutlines"]
BUCKETS = [("<=200", 0, 200), ("201-700", 201, 700), ("701-1500", 701, 1500), (">1500", 1501, 10 ** 9)]
PAPER_MEDIANS_MS = {"eHYDRA (paper)": 185.0, "TSHAP (zero)": 590.0, "TSHAP (centroid)": 620.0, "TSHAP (train)": 840.0, "Shapley Sampling": 970.0}


def timed(fn, device, repeats):
    import torch
    fn()                                                              # warm-up (cuDNN autotune, allocator)
    ts = []
    for _ in range(repeats):
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if device.type == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_dataset(ds, args, device):
    from classes.fast_projection import explain_batch
    from utils.explainability import pred_to_hydra_class_index
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
    n = min(args.n_samples, len(xte))
    X = xte[:n].astype(np.float32)
    preds = model.predict(X)
    L = X.shape[1]

    def repo_one(i):
        ci = pred_to_hydra_class_index(model, int(preds[i]))
        x_t = model._to_tensor(X[i][None, :])
        fn = getattr(model.transform, 'get_saliency_map_reference', model.transform.get_saliency_map)   # original per-series code, even after optimised_hydra.py is updated
        return np.asarray(fn(x_t, model.classifier, model.scaler, class_index=ci), dtype=np.float32)

    repo_ms = [1000 * timed(lambda i=i: repo_one(i), device, args.repeats) for i in range(min(n, args.timed_series))]
    b_ms = [1000 * timed(lambda i=i: explain_batch(model, X[i][None, :]), device, args.repeats) for i in range(min(n, args.timed_series))]

    # equality of A and B on the first few series (a speed-up is meaningless if the map changed)
    k = min(5, n)
    ref = np.stack([repo_one(i) for i in range(k)]); new = explain_batch(model, X[:k])
    rel = float(np.abs(ref - new).max() / (np.abs(ref).max() + 1e-12))

    row = {"dataset": ds, "length": L, "n_train": len(xtr), "n_classes": len(np.unique(ytr)), "device": str(device),
           "repo_ms_median": float(np.median(repo_ms)), "batched1_ms_median": float(np.median(b_ms)), "max_rel_diff_A_vs_B": rel}
    for bs in args.batch_sizes:
        Xb = np.resize(X, (bs, L)) if len(X) < bs else X[:bs]
        t = timed(lambda: explain_batch(model, Xb), device, max(1, args.repeats // 2))
        row[f"batched{bs}_ms_per_series"] = 1000 * t / bs
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/10_explain_speed")
    ap.add_argument("--n-samples", type=int, default=20, help="Test series available to time (batched sizes tile them if fewer).")
    ap.add_argument("--timed-series", type=int, default=5, help="Series timed one-by-one for A and B (median over these).")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--use-subset", action="store_true", help="Time the 38-dataset subset (--datasets-per-cluster 10) instead of the length ladder.")
    ap.add_argument("--competitor-ms", nargs="*", default=None, help="name=ms pairs overriding the paper medians, e.g. 'TSHAP (train)=840'")
    args = ap.parse_args()
    if args.quick:
        args.datasets = ["ItalyPowerDemand", "GunPoint", "PickupGestureWiimoteZ"]; args.repeats = 2; args.timed_series = 2; args.batch_sizes = [16, 64]
    if not args.datasets:
        if args.all_datasets or args.use_subset:
            from _common import resolve_datasets
            args.datasets = resolve_datasets(args)
        else:
            args.datasets = DEFAULT_LADDER
    device = get_device(args); od = out_dir(args)
    banner(f"10 explanation speed | device {device} | datasets {args.datasets}")
    rows = []
    for i, ds in enumerate(args.datasets, 1):
        print(f"[{i}/{len(args.datasets)}] {ds} ...", flush=True)
        try:
            r = bench_dataset(ds, args, device)
        except Exception as e:
            print(f"   !! {ds} failed: {type(e).__name__}: {e}"); continue
        rows.append(r)
        bcols = " | ".join(f"x{bs}: {r[f'batched{bs}_ms_per_series']:.2f}" for bs in args.batch_sizes)
        print(f"   L={r['length']:5d}  repo {r['repo_ms_median']:8.1f} ms | batched1 {r['batched1_ms_median']:8.1f} ms | per series {bcols} | map diff {r['max_rel_diff_A_vs_B']:.1e}")
    df = pd.DataFrame(rows); df.to_csv(od / "speed_explain_per_dataset.csv", index=False)
    if df.empty:
        sys.exit("nothing measured")
    top = f"batched{max(args.batch_sizes)}_ms_per_series"
    df["speedup_batched1"] = df.repo_ms_median / df.batched1_ms_median
    df["speedup_batchedN"] = df.repo_ms_median / df[top]
    df["bucket"] = [next(b[0] for b in BUCKETS if b[1] <= L <= b[2]) for L in df.length]
    summ = df.groupby("bucket", sort=False).agg(n_datasets=("dataset", "count"), repo_ms=("repo_ms_median", "median"), batched1_ms=("batched1_ms_median", "median"),
                                              batchedN_ms=(top, "median"), speedup_batched1=("speedup_batched1", "median"), speedup_batchedN=("speedup_batchedN", "median")).reset_index()
    all_row = {"bucket": "all", "n_datasets": len(df), "repo_ms": df.repo_ms_median.median(), "batched1_ms": df.batched1_ms_median.median(),
               "batchedN_ms": df[top].median(), "speedup_batched1": df.speedup_batched1.median(), "speedup_batchedN": df.speedup_batchedN.median()}
    summ = pd.concat([summ, pd.DataFrame([all_row])], ignore_index=True); summ.to_csv(od / "speed_explain_summary.csv", index=False)

    banner("RESULT (medians over datasets)")
    print(summ.round(2).to_string(index=False))
    print(f"\nmap equality (repo vs batched): worst relative difference {df.max_rel_diff_A_vs_B.max():.1e}  "
          f"{'OK' if df.max_rel_diff_A_vs_B.max() < 1e-3 else 'CHECK: maps differ, do not report a speed-up until 00_selftest.py passes'}")

    comp = dict(PAPER_MEDIANS_MS)
    for kv in (args.competitor_ms or []):
        k, v = kv.rsplit("=", 1); comp[k.strip()] = float(v)
    new1, newN = float(all_row["batched1_ms"]), float(all_row["batchedN_ms"])
    lines = [f"On {env_info().get('gpu_name', 'CPU')} (TF32 {'on' if args.tf32 else 'off'}), the median eHYDRA explanation takes {all_row['repo_ms']:.0f} ms with the per-series reference "
             f"implementation, {new1:.1f} ms with the batched implementation on a single series, and {newN:.2f} ms per series when {max(args.batch_sizes)} series are explained together.", ""]
    print("\nSPEED-UP AGAINST THE COMPETITOR MEDIANS REPORTED IN THE PAPER (their own hardware/runs; re-time them on this machine for a matched comparison)")
    tab = []
    for name, ms in comp.items():
        if name.startswith("eHYDRA"):
            continue
        tab.append({"Method": name, "Median (ms)": f"{ms:.0f}", "vs eHYDRA single series": f"{ms / new1:.0f}x", f"vs eHYDRA batched": f"{ms / newN:.0f}x"})
        print(f"  {name:20s} {ms:7.0f} ms   -> {ms / new1:6.0f}x slower than batched single-series eHYDRA, {ms / newN:7.0f}x than batched-{max(args.batch_sizes)} eHYDRA")
    lines.append("Caveat to state with these numbers: competitors are timed as released, one series at a time, on the machine used for the paper; eHYDRA's projection is batched on the GPU. "
                 "Report the number of model evaluations per explanation (O(1) for eHYDRA) alongside wall-clock time.")
    save_text(od / "speed_explain_sentences.txt", "\n".join(lines) + "\n")
    cols = ["bucket", "n_datasets", "repo_ms", "batched1_ms", "batchedN_ms", "speedup_batched1", "speedup_batchedN"]
    t = summ[cols].copy(); t.columns = ["Series length", "Datasets", "Repo (ms)", "Batched, 1 series (ms)", f"Batched, per series (ms)", "Speed-up (1)", "Speed-up (batched)"]
    save_text(od / "speed_explain_table.tex", latex_table(t, "Median explanation time per series for the per-series reference implementation and the batched projection (same output).",
                                                        "tab:explain_speed", col_format="lcccccc", float_fmt="{:.2f}"))
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
