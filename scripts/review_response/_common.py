''' Shared helpers for scripts/review_response/*.py

Put this folder at <repo>/scripts/review_response/ and classes/fast_projection.py, classes/fast_eval.py, classes/minirocket_lite.py
at <repo>/classes/. Run every script from the repo root, e.g.   python scripts/review_response/00_selftest.py
'''
from __future__ import annotations

import argparse
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# One bundled-with-aeon dataset per morphology cluster: lets every script smoke-test in about a minute without the full archive.
QUICK_DATASETS = ["GunPoint", "ItalyPowerDemand", "PickupGestureWiimoteZ", "ACSF1"]
CLUSTER_NAME = {0: "High-freq", 1: "Smooth", 2: "Short/rough", 3: "Spiky"}
CLUSTER_CSV_FALLBACK = "scripts/synthetic_dataset_generation/ucr_dataset_clusters_k4_with_types.csv"


# --------------------------------------------------------------------------------------------------------------- CLI helpers
def add_common_args(p: argparse.ArgumentParser, default_out: str, max_samples=20):
    g = p.add_argument_group("dataset selection and run control")
    g.add_argument("--datasets", nargs="*", default=None, help="Explicit dataset names (overrides everything below).")
    g.add_argument("--datasets-per-cluster", type=int, default=10, help="N closest-to-centroid datasets per cluster; 10 -> the 38-dataset subset.")
    g.add_argument("--all-datasets", action="store_true", help="Every dataset in --cluster-csv (the 128-dataset archive).")
    g.add_argument("--quick", action="store_true", help="Smoke test: 4 small datasets, one per cluster, fewer samples.")
    g.add_argument("--closest-csv", default="outputs/clustering/csv/closest_20_datasets_per_cluster.csv")
    g.add_argument("--cluster-csv", default="outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv")
    g.add_argument("--output-dir", default=default_out)
    g.add_argument("--device", default=None, help="cuda | cpu | mps (default: cuda if available).")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--max-samples-per-dataset", type=int, default=max_samples)
    g.add_argument("--force", action="store_true", help="Recompute datasets whose result file already exists.")
    g.add_argument("--tf32", action="store_true", help="Allow TF32 convolutions on CUDA (default OFF here; see 00_selftest.py numerics diagnostic).")
    return p


def resolve_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def cluster_csv_path(args) -> Path | None:
    for cand in (resolve_path(args.cluster_csv), PROJECT_ROOT / CLUSTER_CSV_FALLBACK):
        if cand.exists():
            return cand
    return None


def resolve_datasets(args) -> list[str]:
    if args.datasets:
        return list(args.datasets)
    if args.quick:
        return list(QUICK_DATASETS)
    if args.all_datasets:
        cc = cluster_csv_path(args)
        if cc is None:
            sys.exit(f"--all-datasets needs the cluster CSV ({args.cluster_csv}); not found.")
        return pd.read_csv(cc)["dataset"].dropna().unique().tolist()
    from utils.cli import select_datasets_from_closest
    closest = resolve_path(args.closest_csv)
    if not closest.exists():
        sys.exit(f"{closest} not found. Pass --datasets, --all-datasets or --quick, or generate the closest-to-centroid CSV first.")
    return select_datasets_from_closest(closest, datasets_per_cluster=args.datasets_per_cluster)


def cluster_map(args) -> dict[str, int]:
    cc = cluster_csv_path(args)
    if cc is None:
        return {}
    df = pd.read_csv(cc)
    return dict(zip(df["dataset"], df["cluster"].astype(int)))


def configure_numerics(tf32: bool = False):
    ''' TF32 is on by default for cuDNN convolutions on Ampere GPUs (e.g. RTX 3070) and makes HYDRA's conv outputs differ at ~1e-3
        relative, depending on batch size. HYDRA's features are built from argmax/argmin winners and sums, so those tiny differences flip
        winners and change features and predictions. All review-response scripts therefore default to full float32 (TF32 off); pass
        --tf32 to reproduce the default behaviour of your original runs.
    '''
    import torch
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)


_NUMERICS_ANNOUNCED = False


def get_device(args):
    import torch
    global _NUMERICS_ANNOUNCED
    name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    configure_numerics(getattr(args, "tf32", False))
    if not _NUMERICS_ANNOUNCED:
        print(f"[numerics] device={name} | TF32 {'ON (--tf32)' if getattr(args, 'tf32', False) else 'OFF (default for these scripts)'}", flush=True)
        _NUMERICS_ANNOUNCED = True
    return torch.device(name)


def out_dir(args) -> Path:
    d = resolve_path(args.output_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------- model / data
def fit_hydra(dataset: str, seed: int, device):
    ''' Same recipe as the paper: UpdatedHydra transform + SparseScaler + RidgeClassifierCV(logspace(-3, 3, 10)). '''
    from classes.models.hydra_explainable import HydraModelExplainable
    from utils.data_utils import load_dataset
    xtr, ytr, xte, yte, le = load_dataset(dataset)
    model = HydraModelExplainable(input_dim=xtr.shape[-1], seed=seed, device=device)
    model.fit(xtr, ytr)
    return model, (xtr, ytr, xte, yte)


def banner(msg: str):
    print("\n" + "=" * 100 + f"\n{msg}\n" + "=" * 100, flush=True)


# ------------------------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(values, stat=np.mean, n_boot=10000, alpha=0.05, seed=0):
    ''' Percentile bootstrap CI of stat(values), resampling DATASETS (the unit of analysis in the paper). '''
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.apply_along_axis(stat, 1, v[idx]) if stat is not np.mean else v[idx].mean(1)
    return float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_bootstrap_ratio(num, den, n_boot=10000, alpha=0.05, seed=0):
    ''' CI for mean(num)/mean(den) with paired resampling of datasets (e.g. share of eHYDRA's gap that a baseline retains). '''
    a = np.asarray(num, float); b = np.asarray(den, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    if len(a) == 0 or b.mean() == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a[idx].mean(1) / b[idx].mean(1)
    return float(a.mean() / b.mean()), float(np.nanquantile(r, alpha / 2)), float(np.nanquantile(r, 1 - alpha / 2))


def effect_sizes(diff):
    ''' Paired effect sizes for per-dataset differences: Cohen's d_z, rank-biserial r, probability of superiority, Hodges-Lehmann shift. '''
    from scipy.stats import rankdata
    d = np.asarray(diff, float); d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return {"n": n, "cohens_dz": np.nan, "rank_biserial": np.nan, "prob_superiority": np.nan, "hodges_lehmann": np.nan}
    nz = d[d != 0]
    if len(nz):
        ranks = rankdata(np.abs(nz))
        w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        rb = float((w_pos - w_neg) / (w_pos + w_neg))
    else:
        rb = 0.0
    walsh = [(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)]
    return {"n": n, "cohens_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan, "rank_biserial": rb,
            "prob_superiority": float(((d > 0).sum() + 0.5 * (d == 0).sum()) / n), "hodges_lehmann": float(np.median(walsh))}


def wilcoxon_p(diff, alternative="two-sided"):
    from scipy.stats import wilcoxon
    d = np.asarray(diff, float); d = d[~np.isnan(d)]; d = d[d != 0]
    if len(d) < 1:
        return np.nan
    return float(wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)


def holm(pvals):
    ''' Holm-Bonferroni adjusted p-values (family-wise error control); NaNs pass through. '''
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pv[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "<1e-4" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


# ----------------------------------------------------------------------------------------------------------------- LaTeX
def latex_table(df: pd.DataFrame, caption: str, label: str, col_format: str | None = None, float_fmt="{:.3f}", small=True) -> str:
    cols = list(df.columns)
    cf = col_format or ("l" + "c" * (len(cols) - 1))
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else float_fmt.format(v)
        import re as _re
        return _re.sub(r"(?<!\\)%", r"\\%", str(v).replace("_", r"\_"))
    lines = [r"\begin{table}[t]", r"    \centering"] + ([r"    \small"] if small else [])
    lines += [f"    \\caption{{{caption}}}", f"    \\label{{{label}}}", f"    \\begin{{tabular}}{{{cf}}}", r"        \toprule",
              "        " + " & ".join(str(c).replace("_", r"\_") for c in cols) + r" \\", r"        \midrule"]
    for _, r in df.iterrows():
        lines.append("        " + " & ".join(cell(r[c]) for c in cols) + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"  wrote {path}")


# ------------------------------------------------------------------------------------------------------------ environment
def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor()}
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip(); break
        info["cpu_logical_cores"] = sum(1 for l in open("/proc/cpuinfo") if l.startswith("processor"))
        info["ram_gb"] = round(int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 1e6, 1)
    except Exception:
        pass
    for mod in ("numpy", "scipy", "pandas", "sklearn", "torch", "aeon", "matplotlib"):
        try:
            info[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_build"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        info["tf32_matmul_allowed"] = bool(torch.backends.cuda.matmul.allow_tf32)
        info["tf32_cudnn_allowed"] = bool(torch.backends.cudnn.allow_tf32)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name; info["gpu_memory_gb"] = round(props.total_memory / 1e9, 1)
            info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
            try:
                info["nvidia_driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=10).splitlines()[0].strip()
            except Exception:
                pass
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True, timeout=10, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    return info


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
