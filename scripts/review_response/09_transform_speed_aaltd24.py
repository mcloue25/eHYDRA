''' 09_transform_speed_aaltd24.py -- your supervisor's AALTD24 question, answered with data.

    "AALTD24 transform + aeon:SparseScaler + aeon:RidgeCV seems to be a fast and accurate combination."

THREE THINGS ARE MEASURED
  1. FEATURE EQUALITY. With the same seed, do the original HYDRA, your repo's UpdatedHydra and AALTD24's HydraGPU produce the same features?
     (HydraGPU should equal sqrt(clamp(UpdatedHydra, 0)): same convolutions, same max/min counting; only the final sqrt and the batching differ.)
  2. TRANSFORM SPEED. UpdatedHydra with its built-in batch policy, min(256, 3600 // length) (tuned for Apple silicon), against fixed batch sizes
     and against AALTD24's HydraGPU.batch (default 256). On a CUDA GPU the policy can mean very small batches for long series.
  3. PIPELINES (accuracy + time per stage), each fitted on the train split and scored on the test split:
       P1  UpdatedHydra raw counts -> SparseScaler -> RidgeClassifierCV(logspace(-3,3,10))        <- what eHYDRA already does
       P2  AALTD24 HydraGPU (sqrt inside) -> squared back -> SparseScaler -> RidgeClassifierCV      <- the recommended combination, done correctly
       P2b AALTD24 HydraGPU output fed straight into SparseScaler (a second sqrt)                   <- the naive way to combine them
       P3  AALTD24 HydraGPU -> plain mean/std scaler -> RidgeClassifierCV(logspace(-6,6,21))        <- an approximation of AALTD24's own scaler/ridge
       P4  aeon HydraClassifier (CPU, --with-aeon)
     Note: P3 only approximates AALTD24's ridge (theirs is a torch ridge with a validation split); treat it as "what a plain scaler loses".

The AALTD24 file (angus924/aaltd2024, code/hydra_gpu.py) is read from --aaltd-dir (default third_party/aaltd2024) and downloaded if missing.

OUTPUT  outputs/review_response/09_transform_speed/  features_equal.csv, transform_speed.csv, pipelines.csv, pipelines_summary.csv, verdict.txt

Usage:  python scripts/review_response/09_transform_speed_aaltd24.py --quick
        python scripts/review_response/09_transform_speed_aaltd24.py                       # default length ladder
        python scripts/review_response/09_transform_speed_aaltd24.py --with-aeon --with-original-cpu
'''
import argparse
import importlib.util
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROJECT_ROOT, add_common_args, banner, get_device, out_dir, resolve_path  # noqa: E402

DEFAULT_LADDER = ["ItalyPowerDemand", "GunPoint", "ArrowHead", "OSULeaf", "ACSF1", "Mallat"]   # StarLightCurves / HandOutlines excluded: too big for the un-batched aeon path
AALTD_URL = "https://raw.githubusercontent.com/angus924/aaltd2024/main/code/hydra_gpu.py"


def load_aaltd(directory: Path):
    f = directory / "hydra_gpu.py"
    if not f.exists():
        directory.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {AALTD_URL}")
        try:
            urllib.request.urlretrieve(AALTD_URL, f)
        except Exception as e:
            sys.exit(f"Could not download AALTD24's hydra_gpu.py ({e}).\nClone https://github.com/angus924/aaltd2024 and pass --aaltd-dir <clone>/code")
    spec = importlib.util.spec_from_file_location("aaltd_hydra_gpu", f)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.HydraGPU


def sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, device, repeats):
    fn(); ts = []                                                     # warm-up, then median
    for _ in range(repeats):
        sync(device); t0 = time.perf_counter(); out = fn(); sync(device); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def main():
    import torch
    from sklearn.linear_model import RidgeClassifierCV
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/09_transform_speed")
    ap.add_argument("--aaltd-dir", default="third_party/aaltd2024")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--with-aeon", action="store_true", help="Also run aeon's HydraClassifier (CPU, n_jobs=1).")
    ap.add_argument("--with-original-cpu", action="store_true", help="Also time the original Hydra (it only runs on CPU).")
    ap.add_argument("--dry-run", action="store_true", help="Print the planned batch sizes and estimated memory per dataset, then exit WITHOUT running any model.")
    ap.add_argument("--max-conv-elements", type=float, default=4.0e7, help="Cap on one convolution output (floats). 4e7 = 160 MB; batch sizes are reduced to respect it.")
    ap.add_argument("--aeon-max-gb", type=float, default=1.5, help="Skip aeon on a dataset if its un-batched conv output would exceed this many GB of RAM (aeon does not batch).")
    args = ap.parse_args()
    if args.quick:
        args.datasets = ["ItalyPowerDemand", "GunPoint", "PickupGestureWiimoteZ"]; args.repeats = 2
    if not args.datasets:
        args.datasets = DEFAULT_LADDER
    device = get_device(args); od = out_dir(args)
    HydraGPU = load_aaltd(resolve_path(args.aaltd_dir))
    from classes.models.hydra_original import Hydra, SparseScaler
    from classes.models.optimised_hydra import UpdatedHydra
    from utils.data_utils import load_dataset
    banner(f"09 AALTD24 vs repo transform | device {device} | datasets {args.datasets}")

    eq_rows, sp_rows, pl_rows = [], [], []
    for ds in args.datasets:
        try:
            xtr, ytr, xte, yte, _ = load_dataset(ds)
        except Exception as e:
            print(f"!! {ds}: {e}"); continue
        L = xtr.shape[1]
        _probe = UpdatedHydra(L, seed=args.seed); hk = _probe.h * _probe.k
        cap = lambda bs: int(max(1, min(bs, args.max_conv_elements // (hk * L))))
        aeon_gb = max(len(xtr), len(xte)) * hk * L * 4 / 1e9
        if args.dry_run:
            print(f"{ds:20s} L={L:5d} train {len(xtr):5d} test {len(xte):5d} | one conv output per batch: bs64 {cap(64) * hk * L * 4 / 1e6:6.0f} MB (bs {cap(64)}), "
                  f"bs256 {cap(256) * hk * L * 4 / 1e6:6.0f} MB (bs {cap(256)}), bs1024 {cap(1024) * hk * L * 4 / 1e6:6.0f} MB (bs {cap(1024)}) | "
                  f"aeon un-batched conv output ~{aeon_gb:5.2f} GB -> {'WOULD SKIP' if aeon_gb > args.aeon_max_gb else 'runs'} with --with-aeon")
            continue
        Xtr = torch.from_numpy(xtr.astype(np.float32)).unsqueeze(1).to(device); Xte = torch.from_numpy(xte.astype(np.float32)).unsqueeze(1).to(device)
        Xall = torch.cat([Xtr, Xte]); n_all = len(Xall)
        upd = UpdatedHydra(L, seed=args.seed).to(device).eval(); aal = HydraGPU(L, seed=args.seed).to(device).eval()
        policy_bs = max(1, min(256, 3600 // L))
        print(f"\n{ds}: L={L}, train {len(xtr)}, test {len(xte)}; UpdatedHydra default batch size = {policy_bs}; fixed batch sizes capped at {cap(1024)} (one conv output <= {args.max_conv_elements * 4 / 1e6:.0f} MB)")
        if device.type == "cuda": torch.cuda.empty_cache()

        # 1 feature equality
        with torch.no_grad():
            z_u = upd.batch(Xall, cap(256)); z_a = aal.batch(Xall, cap(256))
        diff = (z_a - z_u.clamp(0).sqrt()).abs().max().item()
        row = {"dataset": ds, "length": L, "n_features": z_u.shape[1], "max_abs_diff_aaltd_vs_sqrt_updated": diff}
        if args.with_original_cpu:
            orig = Hydra(L, seed=args.seed).eval()
            with torch.no_grad():
                row["max_abs_diff_original_vs_updated"] = (orig.batch(Xall.cpu(), cap(256)) - z_u.cpu()).abs().max().item()
        eq_rows.append(row)
        print(f"  features: max |AALTD24 - sqrt(clamp(UpdatedHydra))| = {diff:.2e}")

        # 2 transform speed
        with torch.no_grad():
            variants = {"UpdatedHydra default policy": lambda: upd.batch(Xall), "UpdatedHydra bs=64": lambda: upd.batch(Xall, cap(64)),
                        "UpdatedHydra bs=256": lambda: upd.batch(Xall, cap(256)), "UpdatedHydra bs=1024": lambda: upd.batch(Xall, cap(1024)),
                        "AALTD24 HydraGPU bs=256": lambda: aal.batch(Xall, cap(256)), "AALTD24 HydraGPU bs=1024": lambda: aal.batch(Xall, cap(1024))}
            for name, fn in variants.items():
                try:
                    t, _ = timed(fn, device, args.repeats)
                except RuntimeError as e:                               # e.g. out of memory at large batch
                    print(f"   {name}: {str(e).splitlines()[0][:70]}"); t = np.nan
                    if device.type == "cuda": torch.cuda.empty_cache()
                sp_rows.append({"dataset": ds, "length": L, "n_series": n_all, "variant": name, "seconds": t})
            if args.with_original_cpu:
                orig = Hydra(L, seed=args.seed).eval(); t, _ = timed(lambda: orig.batch(Xall.cpu(), cap(256)), torch.device("cpu"), 1)
                sp_rows.append({"dataset": ds, "length": L, "n_series": n_all, "variant": "Original Hydra (CPU)", "seconds": t})
        sub = pd.DataFrame([r for r in sp_rows if r["dataset"] == ds])
        print("  transform seconds: " + " | ".join(f"{r.variant.replace('UpdatedHydra', 'Upd').replace('AALTD24 HydraGPU', 'AALTD')}: {r.seconds:.3f}" for r in sub.itertuples()))

        # 3 pipelines
        def run_pipeline(name, make_train_test, scaler_kind, alphas):
            t = {}
            t["transform_s"], (ztr, zte) = timed(lambda: make_train_test(), device, 1)
            sc = SparseScaler() if scaler_kind == "sparse" else None
            t0 = time.perf_counter()
            if scaler_kind == "sparse":
                str_ = sc.fit_transform(ztr); ste = sc.transform(zte)
            else:                                                      # plain standardiser as in AALTD24's ridge.py Scaler
                mu, sd = ztr.mean(0), ztr.std(0); eps = float(np.finfo(np.float32).eps * 10)
                str_, ste = (ztr - mu) / (sd + eps), (zte - mu) / (sd + eps)
            sync(device); t["scale_s"] = time.perf_counter() - t0
            a, b = str_.cpu().numpy(), ste.cpu().numpy()
            t0 = time.perf_counter(); clf = RidgeClassifierCV(alphas=alphas).fit(a, ytr); t["ridge_fit_s"] = time.perf_counter() - t0
            t0 = time.perf_counter(); pred = clf.predict(b); t["predict_ridge_s"] = time.perf_counter() - t0
            return {"dataset": ds, "pipeline": name, "accuracy": float((pred == yte).mean()), **t}, pred

        def feats(model, square=False, bs=None):
            def f():
                with torch.no_grad():
                    a, b = model.batch(Xtr, bs or cap(256)), model.batch(Xte, bs or cap(256))
                return (a ** 2, b ** 2) if square else (a, b)
            return f
        a13, a1e3 = np.logspace(-3, 3, 10), np.logspace(-6, 6, 21)
        r1, p1 = run_pipeline("P1 UpdatedHydra + SparseScaler + Ridge  (eHYDRA now)", lambda: (upd.batch(Xtr), upd.batch(Xte)), "sparse", a13)
        r2, p2 = run_pipeline("P2 AALTD24 (squared back) + SparseScaler + Ridge", feats(aal, square=True), "sparse", a13)
        r2b, p2b = run_pipeline("P2b AALTD24 straight into SparseScaler (double sqrt)", feats(aal), "sparse", a13)
        r3, p3 = run_pipeline("P3 AALTD24 + plain scaler + Ridge(1e-6..1e6)", feats(aal), "plain", a1e3)
        for r, p in ((r1, p1), (r2, p2), (r2b, p2b), (r3, p3)):
            r["same_predictions_as_P1"] = float((p == p1).mean()); r["length"] = L; pl_rows.append(r)
        if args.with_aeon and aeon_gb > args.aeon_max_gb:
            print(f"  aeon SKIPPED: its un-batched transform would need ~{aeon_gb:.1f} GB of RAM here (limit {args.aeon_max_gb} GB; raise --aeon-max-gb only if you have the memory)")
        elif args.with_aeon:
            from aeon.classification.convolution_based import HydraClassifier
            t0 = time.perf_counter(); clf = HydraClassifier(random_state=args.seed, n_jobs=1).fit(xtr[:, None, :], ytr); tf = time.perf_counter() - t0
            t0 = time.perf_counter(); pr = clf.predict(xte[:, None, :]); tp = time.perf_counter() - t0
            pl_rows.append({"dataset": ds, "pipeline": "P4 aeon HydraClassifier (CPU)", "accuracy": float((pr == yte).mean()), "transform_s": np.nan, "scale_s": np.nan,
                            "ridge_fit_s": tf, "predict_ridge_s": tp, "same_predictions_as_P1": float((pr == p1).mean()), "length": L})
        print("  accuracy: " + " | ".join(f"{r['pipeline'].split()[0]} {100 * r['accuracy']:.1f}% (same as P1: {100 * r['same_predictions_as_P1']:.0f}%)"
                                            for r in pl_rows if r["dataset"] == ds))

    if args.dry_run:
        print("\n(dry run: nothing was executed)"); return
    pd.DataFrame(eq_rows).to_csv(od / "features_equal.csv", index=False)
    sp = pd.DataFrame(sp_rows); sp.to_csv(od / "transform_speed.csv", index=False)
    pl = pd.DataFrame(pl_rows); pl.to_csv(od / "pipelines.csv", index=False)
    summ = pl.groupby("pipeline").agg(mean_accuracy=("accuracy", "mean"), mean_same_as_P1=("same_predictions_as_P1", "mean"), n=("dataset", "count"),
                                      median_ridge_fit_s=("ridge_fit_s", "median")).reset_index()
    summ.to_csv(od / "pipelines_summary.csv", index=False)

    banner("RESULTS")
    print("Feature equality (max |AALTD24 - sqrt(clamp(UpdatedHydra))| over all train+test series):")
    print(pd.DataFrame(eq_rows)[["dataset", "length", "max_abs_diff_aaltd_vs_sqrt_updated"]].to_string(index=False))
    piv = sp.pivot_table(index="variant", columns="dataset", values="seconds").reindex(list(variants.keys()))
    print("\nTransform seconds for all train+test series (lower is better):"); print(piv.round(3).to_string())
    print("\nPipelines (means over datasets):"); print(summ.round(4).to_string(index=False))

    ok_feat = all(r["max_abs_diff_aaltd_vs_sqrt_updated"] < 1e-3 for r in eq_rows)
    p2s = summ[summ.pipeline.str.startswith("P2 ")].iloc[0]; p1s = summ[summ.pipeline.str.startswith("P1 ")].iloc[0]
    verdict = [f"1. Features: AALTD24's HydraGPU {'equals' if ok_feat else 'does NOT equal'} sqrt(clamp(UpdatedHydra)) to within float error on every dataset tried.",
               f"2. The recommended combination (P2) gives accuracy {100 * p2s.mean_accuracy:.2f}% vs {100 * p1s.mean_accuracy:.2f}% for your current pipeline (P1), "
               f"with identical predictions on {100 * p2s.mean_same_as_P1:.1f}% of test series on average.",
               "3. So 'AALTD24 transform + SparseScaler + RidgeCV' is, numerically, the pipeline eHYDRA already uses. It can only change SPEED, through batching: compare the "
               "'default policy' row against the fixed-batch rows above on your GPU.",
               "4. The explanation step (np.add.at loop) is separate from the transform; see 10_explain_speed.py for that."]
    (od / "verdict.txt").write_text("\n".join(verdict) + "\n"); print("\nVERDICT\n" + "\n".join("  " + v for v in verdict)); print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
