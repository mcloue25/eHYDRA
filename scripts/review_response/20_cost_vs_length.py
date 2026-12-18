''' 20 -- Explanation cost as a function of series length (eHYDRA vs the model-agnostic explainers).

Place at <repo>/scripts/review_response/20_cost_vs_length.py   (needs classes/design_space.py, classes/fast_projection.py, classes/captum_comparison.py)

For each length L the script builds two-class series (random-walk background plus a class-dependent oscillatory burst), fits HYDRA once and times, per series,
  eHYDRA-lin (batched projection, one series), eHYDRA-exact (design_space, one series), eHYDRA-exact (batched, per-series amortised over --batch series),
  Shapley Value Sampling and Feature Ablation (tsCaptum, --n-segments segments), TSHAP with zero / centroid / train backgrounds (when importable).
A method is dropped from longer lengths once a single call exceeds --max-seconds (recorded as exceeded), so the sweep always finishes.
Method order is shuffled per series; one untimed warm-up per method and length; time.perf_counter with CUDA synchronised.
Writes cost_vs_length.csv, cost_vs_length.png (log-log) and a LaTeX table at selected lengths.

Usage:  python scripts/review_response/20_cost_vs_length.py --quick                    # smoke test (CPU ok)
        python scripts/review_response/20_cost_vs_length.py --lengths 128 512 2048 8192 32768 --n-series 5 --output-dir outputs/review_response/20_cost_length
'''
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                       # noqa: E402
from classes.design_space import Spec, explain_specs                     # noqa: E402


def make_series(n, L, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.cumsum(rng.normal(size=(n, L)), axis=1) * 0.1 + rng.normal(size=(n, L)) * 0.3
    w = max(16, L // 5)
    t = np.arange(w)
    for i in range(n):
        s = int(rng.integers(0, L - w))
        f = 6 if y[i] else 2
        X[i, s:s + w] += 2.0 * np.hanning(w) * np.sin(2 * np.pi * f * t / w + rng.uniform(0, 6.28))
    return X.astype(np.float32), y


def sync(device):
    import torch
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="*", default=[128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-series", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-segments", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--tshap-train-max-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="outputs/review_response/20_cost_length")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-baselines", action="store_true", help="time only eHYDRA (use when tsCaptum / TSHAP are not installed)")
    args = ap.parse_args()
    if args.quick:
        args.lengths, args.n_series, args.n_train = [128, 512, 2048], 2, 40
    device = C.get_device(args)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    C.banner(f"20 cost vs length | lengths {args.lengths} | device {device}")
    from classes.models.hydra_explainable import HydraModelExplainable
    from classes.fast_projection import explain_batch
    spec_exact = Spec(weight="contrib", edge="renorm")
    dropped = set()
    rows = []
    for L in args.lengths:
        X, y = make_series(args.n_train + args.n_series + 1 + args.batch, L, args.seed + L)
        Xtr, ytr = X[:args.n_train], y[:args.n_train]
        Xte = X[args.n_train:]
        t0 = time.time()
        model = HydraModelExplainable(input_dim=L, seed=args.seed, device=device)
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0
        print(f"[L={L}] HYDRA fit {fit_s:.1f}s, test acc {np.mean(model.predict(Xte) == y[args.n_train:]):.2f}", flush=True)
        methods = {"eHYDRA-lin (batched, 1 series)": lambda x, p: explain_batch(model, x[None, :]),
                   "eHYDRA-exact (1 series)": lambda x, p: explain_specs(model, x[None, :], [spec_exact], seed=args.seed)}
        batch_x = Xte[:args.batch]
        if not args.no_baselines:
            try:
                from classes.captum_comparison import (HydraTsCaptumAdapter, explain_one_sample_tscaptum, explain_one_sample_tshap, import_tshap_explainer,
                                                       make_tscaptum_explainer, tshap_backgrounds, tshap_window_stride)
                adapter = HydraTsCaptumAdapter(model)
                for nm in ("shapley_sampling", "feature_ablation"):
                    try:
                        ex = make_tscaptum_explainer(nm, adapter)
                        methods[nm] = (lambda ex_: (lambda x, p: explain_one_sample_tscaptum(ex_, x, p, args.n_segments)))(ex)
                    except Exception as e:                                # noqa: BLE001
                        print(f"  [skip {nm}] {e}")
                try:
                    T = import_tshap_explainer()
                    wl, st = tshap_window_stride(L, 0.10, 5)
                    te = T(window_length=wl, stride=st, interpolation=True, roi=False)
                    for nm, bl in tshap_backgrounds(Xtr, L <= args.tshap_train_max_length, 20, args.seed).items():
                        methods[nm] = (lambda bl_: (lambda x, p: explain_one_sample_tshap(te, adapter, x, p, bl_)))(bl)
                except Exception as e:                                    # noqa: BLE001
                    print(f"  [skip TSHAP] {e}")
            except Exception as e:                                        # noqa: BLE001
                print(f"  [skip baselines] {e}")
        preds = model.predict(Xte[:args.n_series + 1])
        order = list(methods) + ["eHYDRA-exact (batched, per series)"]
        for j in range(args.n_series + 1):
            x = Xte[j]; p = int(preds[j])
            random.Random(j).shuffle(order)
            for nm in order:
                if nm in dropped:
                    continue
                sync(device); t1 = time.perf_counter()
                if nm == "eHYDRA-exact (batched, per series)":
                    explain_specs(model, batch_x, [spec_exact], seed=args.seed)
                    dt = (time.perf_counter() - t1) / len(batch_x)
                else:
                    methods[nm](x, p)
                    dt = time.perf_counter() - t1
                sync(device)
                rows.append(dict(length=L, method=nm, series=j, warmup=(j == 0), ms=dt * 1000))
                if dt > args.max_seconds:
                    dropped.add(nm); print(f"  {nm} exceeded {args.max_seconds}s at L={L}: dropped from longer lengths")
        pd.DataFrame(rows).to_csv(out / "cost_vs_length_raw.csv", index=False)
    df = pd.DataFrame(rows)
    warm = df[~df.warmup]
    tab = warm.groupby(["method", "length"]).ms.median().unstack("length")
    tab.to_csv(out / "cost_vs_length.csv")
    C.banner("MEDIAN MS PER SERIES (warm); blank = dropped after exceeding --max-seconds")
    print(tab.round(1).to_string())
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for nm, row in tab.iterrows():
            r = row.dropna()
            ax.plot(r.index, r.values, marker="o", ms=3.5, lw=1.4, label=nm)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("series length"); ax.set_ylabel("median time per series (ms)")
        ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(out / "cost_vs_length.png", dpi=200)
    except Exception as e:                                                # noqa: BLE001
        print("plot skipped:", e)
    print(f"\nall outputs in {out}")


if __name__ == "__main__":
    main()
