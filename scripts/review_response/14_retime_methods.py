''' 14_retime_methods.py -- one-process, same-machine, same-code timing of every explainer. Settles which timing numbers are real.

WHY
    The paper says TSHAP costs 590/620/840 ms (eHYDRA "3.2-4.5x faster"). The run that produced the faithfulness numbers logged TSHAP at
    27/25/248 ms (captum_timing_samples.csv, same machine as the eHYDRA 221 ms timing in that file). Both cannot be right. This script times all
    methods back to back in one process, with the exact functions run_captum_comparison.py uses, so the ratio cannot depend on hardware,
    library versions or run order.

METHOD
    For each dataset: fit HYDRA once, build the explainers once, then for N correctly classified test series time each method with
    time.perf_counter (CUDA synchronised). One untimed warm-up series per method. The method order is shuffled per series so no method
    always runs first (TSHAP/tsCaptum may cache). Reports median ms per method, cold (first timed call) vs warm, and the eHYDRA speed-ups.
    eHYDRA is timed two ways: `explain` as in the paper's pipeline, and the batched projection (classes.fast_projection) for one series.

Usage:  python scripts/review_response/14_retime_methods.py --datasets GunPoint Coffee ItalyPowerDemand ACSF1 Beef --n-series 10 \\
            --output-dir outputs/review_response/14_retime
        (add --tshap-train for the train-background condition; add --tf32 to mimic the original runs)
'''
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_common_args, banner, fit_hydra, get_device, out_dir, resolve_datasets, save_text  # noqa: E402


def sync(device):
    import torch
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/14_retime")
    ap.add_argument("--n-series", type=int, default=10)
    ap.add_argument("--tshap-train", action="store_true", help="Also time tshap_train (20 training series as background).")
    ap.add_argument("--n-segments", type=int, default=20)
    ap.add_argument("--tshap-train-max-length", type=int, default=1000,
                    help="Skip tshap_train on series longer than this: it took ~54 s per series on ACSF1 (L=1460).")
    args = ap.parse_args()
    if not (args.datasets or args.all_datasets or args.quick):
        args.datasets = ["GunPoint", "Coffee", "ItalyPowerDemand", "Beef", "ACSF1"]
    device = get_device(args)
    od = out_dir(args)
    from classes.captum_comparison import (HydraTsCaptumAdapter, explain_one_sample_tscaptum, explain_one_sample_tshap, import_tshap_explainer,
                                           make_tscaptum_explainer, tshap_backgrounds, tshap_window_stride)
    from classes.fast_projection import explain_batch
    rows = []
    for ds in resolve_datasets(args):
        model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
        L = xtr.shape[-1]
        adapter = HydraTsCaptumAdapter(model)
        methods = {}
        methods["eHYDRA (model.explain, as in the paper)"] = lambda x, p: model.explain(x)
        methods["eHYDRA (batched projection, 1 series)"] = lambda x, p: explain_batch(model, x[None, :])
        if hasattr(model.transform, "get_saliency_map_reference"):          # present once optimised_hydra.py is the updated version
            from utils.explainability import pred_to_hydra_class_index

            def _orig_loop(x, p, _m=model):
                xt = _m._to_tensor(x[None, :])
                return _m.transform.get_saliency_map_reference(xt, _m.classifier, _m.scaler, class_index=pred_to_hydra_class_index(_m, p))
            methods["eHYDRA (original per-series loop)"] = _orig_loop
        for nm in ("shapley_sampling", "feature_ablation"):
            try:
                ex = make_tscaptum_explainer(nm, adapter)
                methods[nm] = (lambda ex_: (lambda x, p: explain_one_sample_tscaptum(ex_, x, p, args.n_segments)))(ex)
            except Exception as e:
                print(f"  [skip {nm}] {e}")
        try:
            T = import_tshap_explainer()
            wl, st = tshap_window_stride(L, 0.10, 5)
            te = T(window_length=wl, stride=st, interpolation=True, roi=False)
            for nm, bl in tshap_backgrounds(xtr, args.tshap_train and L <= args.tshap_train_max_length, 20, args.seed).items():
                methods[nm] = (lambda bl_: (lambda x, p: explain_one_sample_tshap(te, adapter, x, p, bl_)))(bl)
        except Exception as e:
            print(f"  [skip TSHAP] {e}")
        preds = model.predict(xte)
        idx = np.where(preds == yte)[0][:args.n_series + 1]
        if len(idx) < 2:
            continue
        order = list(methods)
        for j, i in enumerate(idx):
            x = np.asarray(xte[i], dtype=np.float32); p = int(preds[i])
            random.Random(j).shuffle(order)
            for nm in order:
                sync(device); t0 = time.perf_counter()
                methods[nm](x, p)
                sync(device); dt = time.perf_counter() - t0
                rows.append(dict(dataset=ds, length=L, method=nm, series=j, warmup=(j == 0), ms=dt * 1000))
        print(f"  {ds} (L={L}) done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "retime_raw.csv", index=False)
    warm = df[~df.warmup]
    per_ds = warm.groupby(["method", "dataset"]).ms.median().reset_index()
    summ = per_ds.groupby("method").ms.median().rename("median_ms_over_datasets").to_frame()
    summ["cold_first_call_ms"] = df[df.warmup].groupby("method").ms.median()
    base_key = "eHYDRA (original per-series loop)" if "eHYDRA (original per-series loop)" in summ.index else "eHYDRA (model.explain, as in the paper)"
    base = summ.loc[base_key, "median_ms_over_datasets"]
    fast = summ.loc["eHYDRA (batched projection, 1 series)", "median_ms_over_datasets"]
    summ["x_vs_original_loop"] = summ.median_ms_over_datasets / base
    summ["x_vs_batched_ehydra"] = summ.median_ms_over_datasets / fast
    banner("MEDIAN EXPLANATION TIME PER SERIES (ms), warm calls, median over datasets")
    print(summ.round(2).to_string())
    wide = per_ds.pivot(index="dataset", columns="method", values="ms").round(1)
    print("\nPER DATASET (ms):\n" + wide.to_string())
    print("\nREAD: compare the TSHAP / Shapley rows with the paper (590/620/840/970 ms) and with captum_timing_samples.csv (25/27/248/983 ms).")
    save_text(od / "retime_report.md", "# Same-process timing\n\n```\n" + summ.round(2).to_string() + "\n```\n\nPer dataset (ms)\n```\n" + wide.to_string() + "\n```\n")
    print(f"\nall outputs in {od}")


if __name__ == "__main__":
    main()
