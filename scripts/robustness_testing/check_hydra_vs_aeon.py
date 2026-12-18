#!/usr/bin/env python3
"""
Georgiana's question as a test: is the HYDRA that eHYDRA explains as accurate as aeon's HYDRA, and at what series
length does the GPU stop paying off?

For every dataset (and seed) this trains, on the same train/test split,
  * aeon's HydraClassifier           HydraTransformer -> _SparseScaler -> RidgeClassifierCV(logspace(-3, 3, 10))   [reference]
  * eHYDRA's HydraModelExplainable   original HYDRA transform -> SparseScaler -> RidgeClassifierCV(logspace(-3, 3, 10)),
                                     once per requested device
and records test accuracy, fit time and predict time.

Outputs (default outputs/robustness/hydra_vs_aeon/):
  results.csv             one row per (dataset, implementation, device, seed); appended as it runs, so an interrupted run resumes
  run_info.json           hardware / software / settings of every run (GPU model, torch + aeon versions, threads, TF32) - cite it in the paper
  parity_by_dataset.csv   both accuracies per dataset and the difference in percentage points
  timing_by_length.csv    CPU vs GPU speed-up per series-length bin
  hydra_vs_aeon.png       accuracy scatter and speed-up vs series length

Examples (from the repository root):
  python3 scripts/robustness_testing/check_hydra_vs_aeon.py                                   # 10 datasets (short and long), seed 42
  python3 scripts/robustness_testing/check_hydra_vs_aeon.py --datasets all --seeds 0 1 2      # the full archive, 3 seeds
  python3 scripts/robustness_testing/check_hydra_vs_aeon.py --datasets GunPoint Rock --devices cpu cuda
  python3 scripts/robustness_testing/check_hydra_vs_aeon.py --summarise-only                  # re-read results.csv, no models needed

Things worth knowing
  * Same seed => same kernels. aeon's HydraTransformer and the original Hydra both call torch.manual_seed(seed) and then draw the
    kernels with the same torch.randn call, so on the same device the two pipelines are expected to give IDENTICAL predictions.
    A difference of exactly 0 is the expected result, not a bug.
  * aeon's transform processes the whole array in one pass (no batching): peak memory is about n_series x 256 x length x 4 bytes
    (8,236 x 1,024 StarLightCurves test series = ~8.6 GB). This script therefore predicts with aeon in chunks (--aeon-predict-gb);
    predictions are unchanged because every series is transformed independently.
  * aeon's fit calls torch.set_num_threads(n_jobs) globally. This script sets the thread count explicitly before every CPU job,
    so CPU timings use --n-jobs threads (default: all cores) for BOTH aeon and eHYDRA.
  * The run is supervised: if the OS kills the worker (typically out of memory) the job is recorded as "killed", the worker is
    restarted, and the run carries on. Use --no-supervise to run in a single process (e.g. for debugging).
  * Resume never repeats a job that was already attempted, successful or not; add --retry-failed to retry the failures.
  * --latency-optimisation off runs the original Hydra forward pass, which builds CPU tensors, so it only works with --devices cpu.
  * Datasets with missing values / variable length are skipped (and counted), since neither HYDRA handles NaNs.
  * To test whether CPU/GPU accuracy gaps come from reduced-precision (TF32) GPU convolutions, rerun the affected datasets into a
    NEW --out-dir with --tf32 off and compare.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUT = PROJECT_ROOT / "outputs" / "robustness" / "hydra_vs_aeon"
# short and long series on both sides of the ~700 switch point Georgiana found
QUICK = ["GunPoint", "Coffee", "Beef", "ArrowHead", "Lightning7", "Mallat", "Haptics", "InlineSkate", "HouseTwenty", "Rock"]
COLUMNS = ["dataset", "series_length", "n_train", "n_test", "n_classes", "impl", "device", "seed", "threads", "accuracy", "fit_s", "predict_s", "status"]
LENGTH_BINS = [0, 200, 700, 1500, np.inf]
CURRENT_JOB = "_current_job.json"


# ----------------------------------------------------------------------------------------------- data
def get_loader():
    """The paper's own loader if the repo imports cleanly, otherwise an exact local copy of it."""
    try:
        from utils.data_utils import load_dataset
        return load_dataset, "repo loader (utils.data_utils.load_dataset)"
    except Exception as exc:
        from aeon.datasets import load_classification
        from sklearn.preprocessing import LabelEncoder

        def load_dataset(name):
            x_train, y_train = load_classification(name, split="train")
            x_test, y_test = load_classification(name, split="test")
            x_train, x_test = np.asarray(x_train), np.asarray(x_test)
            if x_train.ndim == 3 and x_train.shape[1] == 1:
                x_train, x_test = x_train[:, 0, :], x_test[:, 0, :]
            if x_train.ndim != 2:
                raise ValueError(f"multivariate dataset, shape {x_train.shape}")
            le = LabelEncoder().fit(np.concatenate([y_train, y_test]))
            return x_train, le.transform(y_train), x_test, le.transform(y_test), le

        return load_dataset, f"local copy of the repo loader (repo import failed: {type(exc).__name__})"


def resolve_datasets(args):
    """Names requested on the command line, or None if the user did not ask for any."""
    if args.dataset_file:
        names = [ln.strip() for ln in Path(args.dataset_file).read_text().splitlines() if ln.strip()]
    elif args.datasets is None:
        return None
    elif args.datasets == ["quick"]:
        names = list(QUICK)
    elif args.datasets == ["all"]:
        names = sorted(pd.read_csv(PROJECT_ROOT / "data" / "summary.csv")["dataset"].dropna().unique())   # same list as main.py
    else:
        names = list(args.datasets)
    if args.limit:
        names = names[: args.limit]
    return names


# ----------------------------------------------------------------------------------------------- models and timing
def detect_devices():
    import torch
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def effective_threads(n_jobs):
    return (os.cpu_count() or 1) if n_jobs == -1 else max(1, int(n_jobs))


def _sync(device):
    """Make GPU timings honest: wait for queued work before reading the clock."""
    try:
        import torch
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
    except Exception:
        pass


def make_ehydra(series_length, device, seed, latency_optimisation):
    import torch
    from classes.models.hydra_explainable import HydraModelExplainable
    return HydraModelExplainable(input_dim=series_length, device=torch.device(device), seed=seed,
                                 use_latency_optimisation=latency_optimisation)


def make_aeon(seed, n_jobs):
    from aeon.classification.convolution_based import HydraClassifier
    return HydraClassifier(random_state=seed, n_jobs=n_jobs)


def aeon_chunk_size(series_length, budget_gb):
    """aeon transforms the whole array at once: ~ n_series * 256 * length * 4 bytes for the conv output (defaults k=8, g=64)."""
    return max(1, int(budget_gb * 1e9 // (1024 * series_length)))


def fit_predict(model, x_train, y_train, x_test, y_test, device="cpu", predict_chunk=None):
    _sync(device)
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    _sync(device)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if predict_chunk and predict_chunk < len(x_test):
        pred = np.concatenate([np.asarray(model.predict(x_test[i:i + predict_chunk])) for i in range(0, len(x_test), predict_chunk)])
    else:
        pred = np.asarray(model.predict(x_test))
    _sync(device)
    predict_s = time.perf_counter() - t0
    return float((pred == np.asarray(y_test)).mean()), fit_s, predict_s


def warm_up(device, latency_optimisation):
    """One small throwaway fit per device, so CUDA/MPS start-up cost is not charged to the first dataset."""
    rng = np.random.RandomState(0)
    x, y = rng.randn(24, 96).astype(np.float32), np.arange(24) % 2
    model = make_ehydra(96, device, 0, latency_optimisation)
    model.fit(x, y)
    model.predict(x)
    _sync(device)


# ----------------------------------------------------------------------------------------------- bookkeeping
def read_results(csv_path):
    return pd.read_csv(csv_path, on_bad_lines="skip") if csv_path.exists() else pd.DataFrame(columns=COLUMNS)


def load_done(csv_path, retry_failed):
    """Jobs not to repeat, and datasets that were skipped / failed as a whole."""
    df = read_results(csv_path)
    if df.empty:
        return set(), set()
    if retry_failed:
        df = df[df.status == "ok"]
    jobs = {(r.dataset, r.impl, r.device, int(r.seed)) for r in df.itertuples() if r.impl != "-"}
    whole = {r.dataset for r in df.itertuples() if r.impl == "-"}
    return jobs, whole


def drop_failed(csv_path):
    """--retry-failed: forget earlier failures once, at the start of the session. After that the normal resume rules apply, so a job
    that is killed again during this session is recorded and not retried in a loop."""
    df = read_results(csv_path)
    if df.empty:
        return 0
    keep = df[df.status == "ok"]
    keep.to_csv(csv_path, index=False, columns=[c for c in COLUMNS if c in keep.columns] + [c for c in keep.columns if c not in COLUMNS])
    return len(df) - len(keep)


def append_row(csv_path, row):
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in COLUMNS})


def set_current(out_dir, **job):
    (out_dir / CURRENT_JOB).write_text(json.dumps(job))


def clear_current(out_dir):
    try:
        (out_dir / CURRENT_JOB).unlink()
    except FileNotFoundError:
        pass


def write_run_info(args, out_dir, devices, session):
    """Hardware, software and settings, once per session. Cite the GPU model and library versions in the paper."""
    path = out_dir / "run_info.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    if any(e.get("session") == session for e in entries):
        return
    info = {"session": session, "timestamp": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "cpu_threads_used": effective_threads(args.n_jobs),
            "devices": devices, "seeds": args.seeds, "latency_optimisation": args.latency_optimisation, "tf32": args.tf32,
            "aeon_predict_gb": args.aeon_predict_gb}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        info["cuda_matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception as exc:
        info["torch"] = f"unavailable ({type(exc).__name__})"
    try:
        import aeon
        info["aeon"] = getattr(aeon, "__version__", "unknown")
    except Exception:
        info["aeon"] = "unavailable"
    entries.append(info)
    path.write_text(json.dumps(entries, indent=2))


# ----------------------------------------------------------------------------------------------- the run (one worker process)
def run(args, out_dir, names):
    csv_path = out_dir / "results.csv"
    done, whole_done = load_done(csv_path, args.retry_failed)
    loader, loader_note = get_loader()
    devices = args.devices or detect_devices()
    latency = args.latency_optimisation == "on"
    threads = effective_threads(args.n_jobs)
    if args.tf32 == "off":
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    write_run_info(args, out_dir, devices, args._session or "manual")
    print(f"datasets: {len(names)} | seeds: {args.seeds} | eHYDRA devices: {devices} | CPU threads: {threads} | TF32: {args.tf32} | loader: {loader_note}")
    if not latency and any(d != "cpu" for d in devices):
        print("note: --latency-optimisation off is CPU-only (original Hydra forward builds CPU tensors); other devices will be skipped")
    if done and not args.retry_failed:
        n_old = len(read_results(csv_path).query("status != 'ok'"))
        if n_old:
            print(f"note: {n_old} earlier jobs were attempted but did not succeed; they are not repeated (add --retry-failed to retry)")
    for d in devices:
        if latency or d == "cpu":
            warm_up(d, latency)

    for i, name in enumerate(names, 1):
        if name in whole_done:
            continue
        print(f"\n[{i}/{len(names)}] {name}")
        set_current(out_dir, dataset=name, impl="-", device="-", seed=-1)
        try:
            x_train, y_train, x_test, y_test, _ = loader(name)
        except Exception as exc:
            print(f"   load failed: {type(exc).__name__}: {str(exc)[:100]}")
            append_row(csv_path, dict(dataset=name, impl="-", device="-", seed=-1, status=f"load_failed: {type(exc).__name__}"))
            clear_current(out_dir)
            continue
        meta = dict(dataset=name, series_length=x_train.shape[-1], n_train=len(x_train), n_test=len(x_test), n_classes=len(np.unique(y_train)))
        if not (np.isfinite(x_train).all() and np.isfinite(x_test).all()):
            print("   skipped: missing values / variable length")
            append_row(csv_path, dict(meta, impl="-", device="-", seed=-1, status="skipped: non-finite values"))
            clear_current(out_dir)
            continue
        chunk = aeon_chunk_size(meta["series_length"], args.aeon_predict_gb)
        if chunk < len(x_test):
            print(f"   (aeon predicts in chunks of {chunk} of {len(x_test)} test series: it transforms each call in one un-batched pass)")

        for seed in args.seeds:
            jobs = []
            if not args.skip_aeon:
                jobs.append(("aeon", "cpu", lambda s=seed: make_aeon(s, args.n_jobs), chunk))
            for d in devices:
                if not latency and d != "cpu":
                    if (name, "ehydra", d, seed) not in done:
                        append_row(csv_path, dict(meta, impl="ehydra", device=d, seed=seed, status="skipped: original forward is CPU-only"))
                    continue
                jobs.append(("ehydra", d, lambda s=seed, dev=d: make_ehydra(meta["series_length"], dev, s, latency), None))
            for impl, dev, factory, predict_chunk in jobs:
                if (name, impl, dev, seed) in done:
                    continue
                set_current(out_dir, dataset=name, impl=impl, device=dev, seed=seed)
                row_threads = threads if dev == "cpu" else ""
                try:
                    if dev == "cpu":
                        import torch
                        torch.set_num_threads(threads)      # aeon's fit sets this globally; make it explicit for every CPU job
                    acc, fit_s, pred_s = fit_predict(factory(), x_train, y_train, x_test, y_test, dev, predict_chunk)
                    row = dict(meta, impl=impl, device=dev, seed=seed, threads=row_threads, accuracy=round(acc, 6), fit_s=round(fit_s, 4),
                               predict_s=round(pred_s, 4), status="ok")
                    print(f"   seed {seed:<4} {impl:7s} {dev:5s} acc {acc:.4f}  fit {fit_s:7.2f}s  predict {pred_s:6.2f}s")
                except Exception as exc:
                    traceback.print_exc(limit=1)
                    row = dict(meta, impl=impl, device=dev, seed=seed, threads=row_threads, status=f"error: {type(exc).__name__}: {str(exc)[:80]}")
                append_row(csv_path, row)
                gc.collect()
        clear_current(out_dir)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ----------------------------------------------------------------------------------------------- supervisor
def supervise(args, out_dir):
    """Run the worker; if the OS kills it (out of memory), record the job that was running and restart the worker."""
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    cmd = [sys.executable, str(Path(__file__).resolve())] + [a for a in sys.argv[1:] if a not in ("--fresh", "--retry-failed")] + ["--_worker", "--_session", session]
    csv_path = out_dir / "results.csv"
    if args.fresh:
        for f in (csv_path, out_dir / "run_info.json"):
            if f.exists():
                f.unlink()
    clear_current(out_dir)
    if args.retry_failed:
        print(f"--retry-failed: {drop_failed(csv_path)} earlier failed / skipped / killed rows dropped; those jobs will run again")
    for attempt in range(args.max_restarts + 1):
        proc = subprocess.Popen(cmd)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            raise
        if rc == 0:
            return
        cur_path = out_dir / CURRENT_JOB
        sig = f" (signal {signal.Signals(-rc).name})" if rc < 0 and -rc in set(int(s) for s in signal.Signals) else ""
        if not cur_path.exists():
            print(f"\n>>> worker exited with code {rc}{sig} and no job was in progress; stopping (see the messages above)")
            sys.exit(rc or 1)
        cur = json.loads(cur_path.read_text())
        clear_current(out_dir)
        status = f"killed: worker exit {rc}{sig}; most likely out of memory"
        if cur["impl"] == "-":
            append_row(csv_path, dict(dataset=cur["dataset"], impl="-", device="-", seed=-1, status=status + " while loading"))
        else:
            append_row(csv_path, dict(dataset=cur["dataset"], impl=cur["impl"], device=cur["device"], seed=cur["seed"], status=status))
            done, _ = load_done(csv_path, False)
            for s in args.seeds:   # the same job on the other seeds would die the same way: do not repeat it
                if (cur["dataset"], cur["impl"], cur["device"], s) not in done:
                    append_row(csv_path, dict(dataset=cur["dataset"], impl=cur["impl"], device=cur["device"], seed=s,
                                              status="skipped: the same job was killed on an earlier seed"))
        print(f"\n>>> worker died during {cur['dataset']} / {cur['impl']} / {cur['device']} / seed {cur['seed']}{sig}; recorded as killed; "
              f"restarting ({attempt + 1}/{args.max_restarts})\n")
    print(f"\n>>> gave up after {args.max_restarts} restarts; re-run the same command to continue")
    sys.exit(1)


# ----------------------------------------------------------------------------------------------- the summary
def _bin_table(speed, out_dir=None):
    speed = speed.copy()
    speed["length_bin"] = pd.cut(speed.series_length, LENGTH_BINS, right=True)
    return speed.groupby(["gpu", "length_bin"], observed=True).agg(n=("speedup", "size"), median_speedup=("speedup", "median"),
                                                                     min=("speedup", "min"), max=("speedup", "max")).round(2)


def _tf32_setting(folder):
    path = Path(folder) / "run_info.json"
    if not path.exists():
        return "unknown"
    try:
        return json.loads(path.read_text())[-1].get("tf32", "unknown")
    except Exception:
        return "unknown"


def compare_gpu_gaps(out_dir, other_dir, gpu_gap, meta):
    """Same datasets and seeds, GPU accuracy from another folder (e.g. TF32 default) vs this folder: did the CPU-vs-GPU gaps change?"""
    other = read_results(Path(other_dir) / "results.csv")
    other = other[(other.status == "ok") & (other.impl == "ehydra")]
    if other.empty or gpu_gap is None or "cpu" not in gpu_gap.columns:
        print("\n(--compare-with: needs eHYDRA cpu and GPU rows in this folder and eHYDRA rows in the other folder)")
        return
    for g in [c for c in gpu_gap.columns if c != "cpu"]:
        theirs = other[other.device == g].groupby(["dataset", "seed"]).accuracy.mean().rename("gpu_other")
        theirs_cpu = other[other.device == "cpu"].groupby(["dataset", "seed"]).accuracy.mean().rename("cpu_other")
        j = gpu_gap[["cpu", g]].join(theirs, how="inner").join(theirs_cpu, how="left").dropna(subset=["gpu_other"])
        if j.empty:
            print(f"\n(--compare-with: no (dataset, seed) pairs in common for {g})")
            continue
        this_gap = 100 * (j[g] - j.cpu).abs()
        other_gap = 100 * (j.gpu_other - j.cpu).abs()
        print(f"\n=== {g}: CPU-vs-GPU accuracy gaps, this folder (TF32: {_tf32_setting(out_dir)}) vs {other_dir} (TF32: {_tf32_setting(other_dir)}) | {len(j)} runs in common ===")
        print(f"  other folder : {int((other_gap > 0).sum())} of {len(j)} runs differ from CPU, {int((other_gap >= 2).sum())} by 2pp or more, max {other_gap.max():.2f}pp, mean {other_gap.mean():.2f}pp")
        print(f"  this folder  : {int((this_gap > 0).sum())} of {len(j)} runs differ from CPU, {int((this_gap >= 2).sum())} by 2pp or more, max {this_gap.max():.2f}pp, mean {this_gap.mean():.2f}pp")
        if theirs_cpu.notna().any() and j.cpu_other.notna().any():
            same = (j.cpu_other.dropna() - j.cpu[j.cpu_other.notna()]).abs() < 1e-9
            print(f"  sanity: CPU accuracy is identical across the two folders on {int(same.sum())} of {len(same)} runs (it should be)")
        tab = j.assign(gap_other_pp=other_gap, gap_this_pp=this_gap).reset_index().merge(meta.reset_index()[["dataset", "n_test"]], on="dataset")
        tab = tab.sort_values("gap_other_pp", ascending=False).head(8)
        print("   " + tab[["dataset", "seed", "n_test", "cpu", "gpu_other", g, "gap_other_pp", "gap_this_pp"]].rename(columns={g: "gpu_this"}).round(3).to_string(index=False).replace("\n", "\n   "))


def summarise(out_dir, ref_device, tol_mean_pp, tol_worst_pp, make_plot, only_datasets=None, compare_with=None):
    csv_path = out_dir / "results.csv"
    if not csv_path.exists():
        print(f"no results at {csv_path}")
        return
    df = read_results(csv_path)
    if only_datasets is not None:
        df = df[df.dataset.isin(only_datasets)]
    ok = df[df.status == "ok"].copy()
    bad = df[df.status != "ok"]

    info_path = out_dir / "run_info.json"
    if info_path.exists():
        last = json.loads(info_path.read_text())[-1]
        print(f"run info: torch {last.get('torch', '?')} | aeon {last.get('aeon', '?')} | GPU {last.get('cuda_device', 'none')} | "
              f"{last.get('cpu_count', '?')} CPU cores, {last.get('cpu_threads_used', '?')} threads used | TF32 convs: "
              f"{last.get('tf32', '?')} | {last.get('platform', '')}")
    if len(bad):
        print(f"\nnot run / failed ({len(bad)} rows):")
        for status, g in bad.groupby("status"):
            names = sorted(g.dataset.unique())
            print(f"  {status}: {len(g)} rows | {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}")
    if ok.empty:
        print("no successful runs to summarise")
        return
    if "threads" in ok.columns and ok[ok.device == "cpu"].threads.nunique() > 1:
        print("\nWARNING: results.csv mixes different CPU thread counts; CPU timings are not comparable. Use a separate --out-dir per setting.")
    meta = ok.groupby("dataset")[["series_length", "n_train", "n_test", "n_classes"]].first()

    # ---------------- accuracy parity
    aeon_runs = ok[ok.impl == "aeon"].groupby("dataset").accuracy.agg(["mean", "var", "count"])
    ehy = ok[ok.impl == "ehydra"]
    parity = None
    if len(aeon_runs) and len(ehy):
        devs = sorted(ehy.device.unique())
        ref = ref_device if ref_device in devs else devs[0]
        e_runs = ehy[ehy.device == ref].groupby("dataset").accuracy.agg(["mean", "var", "count"])
        parity = pd.concat([aeon_runs.add_prefix("aeon_"), e_runs.add_prefix("ehydra_")], axis=1).dropna(subset=["aeon_mean", "ehydra_mean"]).join(meta)
        parity["aeon_acc"], parity["ehydra_acc"] = parity.aeon_mean, parity.ehydra_mean
        parity["diff_pp"] = 100 * (parity.ehydra_acc - parity.aeon_acc)
        parity["se_pp"] = 100 * np.sqrt(parity.aeon_var / parity.aeon_count + parity.ehydra_var / parity.ehydra_count)
        parity["flagged"] = (parity.diff_pp <= -tol_worst_pp) & (parity.diff_pp + 2 * parity.se_pp < 0)
        out_cols = ["series_length", "n_train", "n_classes", "aeon_acc", "ehydra_acc", "diff_pp", "se_pp", "flagged"]
        parity.sort_values("diff_pp")[out_cols].to_csv(out_dir / "parity_by_dataset.csv", float_format="%.5f")
        n_seeds = int(ehy[ehy.device == ref].groupby("dataset").seed.nunique().median())
        print(f"\n=== ACCURACY: eHYDRA's HYDRA ({ref}) vs aeon HydraClassifier  | {len(parity)} datasets, median {n_seeds} seed(s) each ===")
        show = parity.sort_values("diff_pp")[out_cols].copy()
        show["flagged"] = np.where(show.flagged, "<--", "")
        print((show if len(show) <= 24 else pd.concat([show.head(8), show.tail(8)])).round(3).to_string())
        if len(show) > 24:
            print(f"   ... {len(show) - 16} more rows in parity_by_dataset.csv")
        d = parity.diff_pp
        n = len(d)
        print(f"\n  mean accuracy      aeon {100 * parity.aeon_acc.mean():.2f}%   eHYDRA {100 * parity.ehydra_acc.mean():.2f}%")
        print(f"  difference (eHYDRA - aeon), percentage points: mean {d.mean():+.2f}  median {d.median():+.2f}  min {d.min():+.2f}  max {d.max():+.2f}")
        print(f"  datasets where eHYDRA is lower by > 2pp: {(d < -2).sum()}   higher by > 2pp: {(d > 2).sum()}   "
              f"flagged (>= {tol_worst_pp:g}pp below AND beyond seed noise): {int(parity.flagged.sum())}")
        if np.allclose(d, 0, atol=1e-9):
            print("  every difference is exactly zero: identical predictions on every dataset and seed. This is the expected outcome - aeon's\n"
                  "  HydraTransformer and the original Hydra draw their kernels with the same torch.manual_seed + torch.randn calls, so the same\n"
                  "  seed gives the same kernels, features, scaler and ridge fit (the se_pp column is seed-to-seed variation common to both).")
        try:
            from scipy.stats import t as student_t, wilcoxon
            have_scipy = True
        except Exception as exc:
            have_scipy = False
            print(f"  (scipy unavailable: {type(exc).__name__}: {str(exc)[:60]} - Wilcoxon test skipped, interval uses 1.96)")
        tcrit = float(student_t.ppf(0.975, n - 1)) if have_scipy and n > 1 else 1.96
        if have_scipy and n >= 6 and (d != 0).any():
            try:
                print(f"  Wilcoxon signed-rank (paired, two-sided): p = {wilcoxon(d).pvalue:.3f}")
            except Exception as exc:
                print(f"  (Wilcoxon skipped: {type(exc).__name__}: {str(exc)[:60]})")
        if n > 2:
            half = tcrit * d.std(ddof=1) / np.sqrt(n)
            lo, hi = d.mean() - half, d.mean() + half
            print(f"  95% confidence interval for the mean difference: [{lo:+.2f}, {hi:+.2f}] pp")
            if hi < 0 and d.mean() < -tol_mean_pp:
                verdict = f"CHECK - eHYDRA's HYDRA is lower than aeon's (the whole 95% interval is below zero, mean {d.mean():+.2f}pp)"
            elif lo > -tol_mean_pp:
                verdict = f"PARITY OK - a mean gap larger than {tol_mean_pp:g}pp is ruled out"
            else:
                verdict = (f"INCONCLUSIVE - the interval includes both parity and a gap larger than {tol_mean_pp:g}pp; "
                           "run more datasets and/or seeds")
            print(f"\n  verdict: {verdict}")
        if n_seeds < 3:
            print("  caution: fewer than 3 seeds per dataset - per-dataset flags need seed noise, and single-seed gaps of several pp are normal on small test sets.")
        if parity.flagged.any():
            print("  flagged datasets:", ", ".join(parity.index[parity.flagged]))
            print("  (flags are leads to inspect, not proof: seed noise estimated from a few seeds is itself noisy, and many datasets are tested at once)")
    else:
        print("\n(no aeon rows here, so the aeon-vs-eHYDRA accuracy comparison is skipped)")

    # ---------------- accuracy across eHYDRA devices (does not need aeon)
    gpu_gap = None
    if len(ehy) and ehy.device.nunique() > 1:
        devs_all = sorted(ehy.device.unique())
        by_dev = ehy.pivot_table(index=["dataset", "seed"], columns="device", values="accuracy").dropna()
        gap = 100 * (by_dev.max(axis=1) - by_dev.min(axis=1))
        gpu_gap = by_dev
        print(f"\n=== ACCURACY ACROSS eHYDRA DEVICES {devs_all} (same seed, same kernels; only the device differs) ===")
        print(f"  {len(by_dev)} runs: {int((gap > 0).sum())} differ at all, {int((gap >= 2).sum())} by 2pp or more; max |difference| = {gap.max():.2f}pp")
        if gap.max() > 0:
            worst = gap.sort_values(ascending=False).head(8).reset_index(name="gap_pp").merge(meta.reset_index()[["dataset", "n_test", "series_length"]], on="dataset")
            worst["= test series"] = (worst.gap_pp * worst.n_test / 100).round(1)
            worst = worst.merge(by_dev.reset_index(), on=["dataset", "seed"])
            print("   " + worst.round(3).to_string(index=False).replace("\n", "\n   "))
            print("  (a gap of one or two test series on a small test set is what a float-level near-tie flipping a max/min winner would cause;\n"
                  "   to test TF32 rerun the affected datasets into a new --out-dir with --tf32 off, then use --compare-with on the original folder)")
        else:
            print("  the devices agree exactly on every run.")

    if compare_with:
        compare_gpu_gaps(out_dir, compare_with, gpu_gap, meta)

    # ---------------- speed
    speed = None
    piv = ehy.assign(total_s=ehy.fit_s + ehy.predict_s).pivot_table(index=["dataset", "seed"], columns="device", values="total_s") if len(ehy) else None
    if piv is not None and "cpu" in piv.columns and len(piv.columns) > 1:
        gpus = [c for c in piv.columns if c != "cpu"]
        rows = []
        for g in gpus:
            s = (piv["cpu"] / piv[g]).dropna().rename("speedup").reset_index().merge(meta.reset_index()[["dataset", "series_length"]], on="dataset")
            s["gpu"] = g
            rows.append(s)
        speed = pd.concat(rows)
        table = _bin_table(speed)
        table.to_csv(out_dir / "timing_by_length.csv")
        thr = sorted({int(float(x)) for x in ok[ok.device == "cpu"].threads.dropna().unique() if str(x) != ""}) if "threads" in ok.columns else []
        print(f"\n=== SPEED: eHYDRA CPU time / eHYDRA GPU time for fit + predict (above 1 = GPU faster; CPU threads: {thr or 'unknown'}) ===")
        print(table.to_string())
        for g in gpus:
            sg = speed[speed.gpu == g]
            above, below = sg[sg.speedup >= 1].series_length, sg[sg.speedup < 1].series_length
            print(f"  {g}: GPU faster on {len(above)} runs (series length up to {above.max() if len(above) else '-'}), "
                  f"CPU faster on {len(below)} runs (from length {below.min() if len(below) else '-'})")
    else:
        print("\n(speed comparison needs eHYDRA rows for cpu and at least one GPU device)")

    # aeon's CPU HYDRA vs eHYDRA: the comparison Georgiana's observation is really about
    if len(aeon_runs) and len(ehy):
        t = ok.assign(total_s=ok.fit_s + ok.predict_s)
        a_t = t[t.impl == "aeon"].pivot_table(index=["dataset", "seed"], values="total_s", aggfunc="mean")["total_s"]
        gp = [dv for dv in sorted(ehy.device.unique()) if dv != "cpu"]
        rows = []
        for g in gp:
            e_t = t[(t.impl == "ehydra") & (t.device == g)].pivot_table(index=["dataset", "seed"], values="total_s", aggfunc="mean")["total_s"]
            r = (a_t / e_t).dropna().rename("speedup").reset_index().merge(meta.reset_index()[["dataset", "series_length"]], on="dataset")
            r["gpu"] = g
            rows.append(r)
        if rows:
            ag = pd.concat(rows)
            print("\n=== SPEED: aeon HydraClassifier (CPU) time / eHYDRA GPU time (above 1 = the GPU pipeline is faster) ===")
            print(_bin_table(ag).to_string())
        e_cpu = t[(t.impl == "ehydra") & (t.device == "cpu")].groupby("dataset").total_s.median()
        a_med = t[t.impl == "aeon"].groupby("dataset").total_s.median()
        ratio = (a_med / e_cpu).dropna()
        if len(ratio):
            print(f"\n  aeon time / eHYDRA-cpu time (fit + predict): median {ratio.median():.2f}x over {len(ratio)} datasets (above 1 = eHYDRA faster)")

    if make_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            panels = int(parity is not None) + int(speed is not None)
            if panels:
                fig, axes = plt.subplots(1, panels, figsize=(4.6 * panels, 4.0), squeeze=False)
                k = 0
                if parity is not None:
                    ax = axes[0, k]; k += 1
                    ax.scatter(100 * parity.aeon_acc, 100 * parity.ehydra_acc, s=22, color="#4C72B0", zorder=3)
                    lo = 100 * min(parity.aeon_acc.min(), parity.ehydra_acc.min()) - 2
                    ax.plot([lo, 100], [lo, 100], color="#888888", linewidth=0.8, zorder=1)
                    ax.set_xlabel("aeon HydraClassifier accuracy (%)"); ax.set_ylabel("eHYDRA's HYDRA accuracy (%)")
                    ax.set_title("Accuracy per dataset", fontsize=10)
                if speed is not None:
                    ax = axes[0, k]
                    for g, sg in speed.groupby("gpu"):
                        ax.scatter(sg.series_length, sg.speedup, s=22, label=g, zorder=3)
                    ax.axhline(1, color="#888888", linewidth=0.8, zorder=1); ax.axvline(700, color="#C44E52", linewidth=0.8, linestyle="--", zorder=1)
                    ax.set_xscale("log"); ax.set_yscale("log")
                    ax.set_xlabel("series length"); ax.set_ylabel("eHYDRA CPU time / GPU time")
                    ax.set_title("GPU speed-up (above 1 = GPU faster)", fontsize=10); ax.legend(frameon=False)
                for ax in axes.ravel():
                    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                fig.tight_layout()
                fig.savefig(out_dir / "hydra_vs_aeon.png", dpi=200)
                print(f"\nfigure: {out_dir / 'hydra_vs_aeon.png'}")
        except Exception as exc:
            print(f"(plot skipped: {type(exc).__name__}: {exc})")
    print(f"\nfiles in {out_dir}: results.csv, run_info.json" + (", parity_by_dataset.csv" if parity is not None else "") + (", timing_by_length.csv" if speed is not None else ""))


# ----------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=None, help='dataset names, "quick" (10 short and long datasets, the default for a run) or "all" (data/summary.csv)')
    p.add_argument("--dataset-file", help="text file with one dataset name per line (overrides --datasets)")
    p.add_argument("--limit", type=int, help="only the first N datasets")
    p.add_argument("--seeds", nargs="+", type=int, default=[42], help="use at least 3 (e.g. 0 1 2) for conclusions")
    p.add_argument("--devices", nargs="+", help="eHYDRA devices, e.g. cpu cuda (default: cpu plus whatever GPU is available)")
    p.add_argument("--latency-optimisation", choices=["on", "off"], default="on", help="eHYDRA's UpdatedHydra batching (the paper's default is on)")
    p.add_argument("--n-jobs", type=int, default=-1, help="CPU threads for BOTH aeon and eHYDRA's CPU runs (-1 = all cores, 1 = single thread)")
    p.add_argument("--aeon-predict-gb", type=float, default=1.5, help="memory budget for one aeon predict call; larger test sets are predicted in chunks")
    p.add_argument("--tf32", choices=["default", "off"], default="default", help="off disables TF32 GPU convolutions/matmuls (to test CPU-vs-GPU accuracy gaps)")
    p.add_argument("--skip-aeon", action="store_true", help="skip the aeon reference (speed test only)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--fresh", action="store_true", help="delete an existing results.csv instead of resuming")
    p.add_argument("--retry-failed", action="store_true", help="retry jobs that earlier failed or were killed (default: only never-attempted jobs run)")
    p.add_argument("--no-supervise", action="store_true", help="run in a single process (no automatic restart after the OS kills the worker)")
    p.add_argument("--max-restarts", type=int, default=40)
    p.add_argument("--summarise-only", action="store_true", help="skip running; summarise the existing results.csv")
    p.add_argument("--all-results", action="store_true", help="summarise everything in results.csv, not just the datasets requested now")
    p.add_argument("--ref-device", default="cpu", help="eHYDRA device used for the accuracy comparison")
    p.add_argument("--tol-mean-pp", type=float, default=1.0, help="verdict: the mean gap (percentage points) that counts as a real difference")
    p.add_argument("--tol-worst-pp", type=float, default=5.0, help="a dataset is flagged if it is at least this many points below aeon AND beyond two standard errors of seed noise")
    p.add_argument("--compare-with", help="another results folder (e.g. a TF32-default run): shows how its CPU-vs-GPU accuracy gaps compare with this folder's")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_session", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requested = resolve_datasets(args)
    if not args.summarise_only:
        names = requested if requested is not None else list(QUICK)
        if args._worker or args.no_supervise:
            if args.fresh and not args._worker:
                for f in (out_dir / "results.csv", out_dir / "run_info.json"):
                    if f.exists():
                        f.unlink()
            if args.retry_failed and not args._worker:
                print(f"--retry-failed: {drop_failed(out_dir / 'results.csv')} earlier failed / skipped / killed rows dropped; those jobs will run again")
            run(args, out_dir, names)
        else:
            supervise(args, out_dir)
        if args._worker:
            return
        scope = None if args.all_results else names
    else:
        scope = None if (args.all_results or requested is None) else requested
    summarise(out_dir, args.ref_device, args.tol_mean_pp, args.tol_worst_pp, not args.no_plot, scope, args.compare_with)


if __name__ == "__main__":
    main()