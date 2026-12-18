''' 06_reproducibility_report.py -- Point 6: hardware / software details and the TF32 finding, ready to paste into the paper.

  * environment.json            GPU model, driver, CUDA / cuDNN, PyTorch / aeon / scikit-learn versions, CPU, RAM, TF32 flags, git commit
  * tf32_accuracy.csv           test accuracy of the SAME eHYDRA model recipe on CPU, on the GPU with TF32 OFF and on the GPU with TF32 ON
                                (TF32 ON is PyTorch's default for cuDNN convolutions, and is what your original runs used: no repo file sets the flag)
  * parity (--parity)           eHYDRA's HYDRA vs aeon's HydraClassifier on CPU: accuracy and share of identical predictions
  * repro_statements.tex        a hardware/software paragraph and a TF32 sentence built from the measured numbers

Usage:  python scripts/review_response/06_reproducibility_report.py --quick
        python scripts/review_response/06_reproducibility_report.py --datasets ACSF1 OliveOil Beef Lightning2 Herring EthanolLevel GunPoint --parity
'''
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_common_args, banner, configure_numerics, env_info, fit_hydra, out_dir, resolve_datasets, save_text  # noqa: E402

DEFAULT = ["ACSF1", "OliveOil", "Beef", "Lightning2", "Herring", "EthanolLevel", "GunPoint", "ItalyPowerDemand"]   # the small / sensitive datasets from the earlier TF32 finding


def accuracy(ds, device, tf32, seed):
    import torch
    configure_numerics(tf32)
    model, (xtr, ytr, xte, yte) = fit_hydra(ds, seed, torch.device(device))
    return float((model.predict(xte) == yte).mean()), model, (xtr, ytr, xte, yte)


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/06_repro")
    ap.add_argument("--parity", action="store_true", help="Compare with aeon's HydraClassifier (CPU).")
    args = ap.parse_args()
    if args.quick:
        args.datasets = ["GunPoint", "ItalyPowerDemand"]
    datasets = args.datasets or DEFAULT
    od = out_dir(args)
    banner("06 reproducibility report")
    info = env_info(); (od / "environment.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info, indent=2))
    has_gpu = torch.cuda.is_available()
    rows = []
    for ds in datasets:
        print(f"\n{ds}", flush=True)
        try:
            r = {"dataset": ds}
            r["acc_cpu"], mc, data = accuracy(ds, "cpu", False, args.seed)
            if has_gpu:
                r["acc_gpu_tf32_off"], _, _ = accuracy(ds, "cuda", False, args.seed)
                r["acc_gpu_tf32_on"], _, _ = accuracy(ds, "cuda", True, args.seed)
            if args.parity:
                from aeon.classification.convolution_based import HydraClassifier
                xtr, ytr, xte, yte = data
                clf = HydraClassifier(random_state=args.seed, n_jobs=1).fit(xtr[:, None, :], ytr); pa = clf.predict(xte[:, None, :])
                r["acc_aeon"] = float((pa == yte).mean()); r["same_predictions_cpu_vs_aeon"] = float((mc.predict(xte) == pa).mean())
            rows.append(r); print("  " + " | ".join(f"{k} {v:.4f}" for k, v in r.items() if k != "dataset"))
        except Exception as e:
            print(f"  !! failed: {type(e).__name__}: {e}")
    df = pd.DataFrame(rows); df.to_csv(od / "tf32_accuracy.csv", index=False)
    banner("RESULT")
    statements = []
    hw = (f"All experiments ran on {info.get('gpu_name', 'CPU only')}" + (f" ({info.get('gpu_memory_gb')} GB, driver {info.get('nvidia_driver', 'n/a')}, CUDA {info.get('cuda_build')}, cuDNN {info.get('cudnn_version')})" if has_gpu else "")
          + f", {info.get('cpu_model', 'CPU')} ({info.get('cpu_logical_cores', '?')} threads, {info.get('ram_gb', '?')} GB RAM), Python {info.get('python')}, PyTorch {info.get('torch_version')}, "
            f"aeon {info.get('aeon_version')}, scikit-learn {info.get('sklearn_version')}, NumPy {info.get('numpy_version')}.")
    statements.append(hw)
    if has_gpu and not df.empty and "acc_gpu_tf32_on" in df:
        d_on = (df.acc_gpu_tf32_on - df.acc_cpu).abs(); d_off = (df.acc_gpu_tf32_off - df.acc_cpu).abs()
        print(df.round(4).to_string(index=False))
        print(f"\n|GPU - CPU| accuracy: TF32 ON mean {100 * d_on.mean():.2f} pp, max {100 * d_on.max():.2f} pp ({int((d_on > 0).sum())}/{len(df)} datasets differ); "
              f"TF32 OFF mean {100 * d_off.mean():.2f} pp, max {100 * d_off.max():.2f} pp ({int((d_off > 0).sum())}/{len(df)} differ)")
        statements.append(f"On the GPU, PyTorch's default TF32 convolutions made HYDRA's test accuracy differ from the CPU result by up to {100 * d_on.max():.1f} percentage points "
                          f"({int((d_on > 0).sum())} of {len(df)} datasets tested); with TF32 disabled the difference was at most {100 * d_off.max():.2f} pp. "
                          "Predictions on the GPU with TF32 also depended on batch size. We report results with TF32 [disabled / enabled: EDIT to match the run you report].")
    else:
        print(df.round(4).to_string(index=False)); print("\n(no GPU in this environment: run on the GPU machine to measure the TF32 effect)")
    if args.parity and "acc_aeon" in df:
        print(f"\nParity with aeon HydraClassifier (CPU): mean accuracy eHYDRA-model {100 * df.acc_cpu.mean():.2f}% vs aeon {100 * df.acc_aeon.mean():.2f}%, identical predictions on {100 * df.same_predictions_cpu_vs_aeon.mean():.1f}% of test series")
        statements.append(f"On CPU, the HYDRA used here (original transform, SparseScaler, RidgeClassifierCV with alphas $10^{{-3}}$--$10^{3}$) matches aeon's HydraClassifier: "
                          f"mean accuracy {100 * df.acc_cpu.mean():.2f}\\% against {100 * df.acc_aeon.mean():.2f}\\%, with identical predictions on {100 * df.same_predictions_cpu_vs_aeon.mean():.1f}\\% of test series.")
    save_text(od / "repro_statements.tex", "\n\n".join(statements) + "\n")
    print(f"\nAll outputs in {od}")


if __name__ == "__main__":
    main()
