''' 16 -- Systematic search over eHYDRA's design choices, with guards against fooling ourselves.

Place at <repo>/scripts/review_response/16_design_space.py  (needs classes/design_space.py, classes/fast_projection.py, classes/fast_eval.py).
Run from the repo root.

WHAT IT DOES
    Every hand-made choice in the projection is an axis (see classes/design_space.py): feature weight (w/sigma, w, exact
    contribution, gradient...), max-feature unit (activation, sqrt, count, zero mask), min-feature unit, receptive-field spreading
    (uniform, |kernel|-weighted, exact tap products, centre tap), edge handling, branch, dilation scaling, class (pred / margin),
    gross vs signed, smoothing. It searches this space and reports whether anything beats the paper's choice.

THE GUARDS (what stops this being hindsight selection -- the flaw the paper itself criticises in Feature Ablation)
    G1  DEV / HELD-OUT SPLIT. Variants are chosen ONLY on development data: synthetic datasets from dev seeds, real datasets
        ranked 1..N per cluster. Every claim is reported on held-out data the search never saw: NEW synthetic seeds (new
        generated data AND new HYDRA fits) and real datasets ranked N+1..2N per cluster.
    G2  DISCRIMINATING PRIMARY METRIC. Selection uses agreement with the synthetic ground truth (signed cosine, confusion-matrix
        F1, top-10% IoU), the only evidence here that can tell two maps apart. Masking faithfulness is a SANITY CHECK ("does not
        break"), never the objective: script 13/15 showed amplitude baselines match eHYDRA under it.
    G3  COMPLETENESS as a second objective: how well the map reproduces the model's own decision score (corr and relative error
        of sum(map) vs score - intercept). A variant can win on ground truth and still be unfaithful to the model; both are shown.
    G4  CONTROLS: unit weights, random weights, permuted weights are scored with the same pipeline (the floor).
    G5  MODEL GATE: units whose HYDRA test accuracy is below the repo's gate are dropped (a saliency map of a bad model says
        nothing about the ground truth).
    G6  UNCERTAINTY: unit of analysis = (cluster, data seed); paired differences vs the paper's choice, bootstrap CI over units,
        Wilcoxon, Holm across the shortlist. We also report dev gain vs held-out gain (winner's curse) and the dev/held-out rank
        correlation: if dev ranking does not predict held-out ranking, the search found noise.

STAGES   oat -> factorial -> heldout -> real -> report      (each writes a CSV and is resumable; --force recomputes)
    oat        paper + every single-axis change + controls, on DEV synthetic seeds
    factorial  full grid over the best two levels of every axis that helped in `oat` (capped by --max-factorial), on DEV seeds
    heldout    shortlist (paper, top-K on dev, exact-contribution reference, controls) on HELD-OUT synthetic seeds
    real       shortlist on real DEV and HELD-OUT datasets: completeness, masking sanity (3 operators), cost
    report     tables + design_space_report.md + design_space_table.tex

COMMANDS
    python scripts/review_response/16_design_space.py --stage all --quick                       # ~5-10 min smoke test
    python scripts/review_response/16_design_space.py --stage all                               # the real run
    python scripts/review_response/16_design_space.py --stage report                            # re-make the report only
'''
from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                      # noqa: E402  (also puts the repo root on sys.path)

ROOT = C.PROJECT_ROOT
SYNTH_DIR = ROOT / "scripts" / "synthetic_dataset_generation"
ANALYSIS_DIR = ROOT / "scripts" / "analysis"
sys.path.insert(0, str(SYNTH_DIR))
sys.path.insert(0, str(ANALYSIS_DIR))

from classes.design_space import AXES, CONTROL_WEIGHTS, Spec, explain_specs, full_grid, one_at_a_time, spec_from_name   # noqa: E402

GATE = {"high_frequency": 0.90, "short_rough": 0.90, "smooth": 0.90, "spiky": 0.80}
GATE_OVERRIDE = None          # set by --gate: one accuracy threshold for every cluster (0 keeps every unit)


def gate_for(cluster):
    return GATE[cluster] if GATE_OVERRIDE is None else GATE_OVERRIDE
CLUSTERS = ["high_frequency", "short_rough", "smooth", "spiky"]
GT_COLS = ["cosine_similarity", "confmat_f1", "topk5_iou", "topk10_iou", "topk20_iou", "topk10_precision", "mag_cos", "topk10_iou_signed"]


# ======================================================================================================== ground-truth bank
class Bank:
    ''' Generates synthetic data with the repo's generators (same split recipe as generate_datasets.generate_one_cluster) and fits
        HYDRA once per (cluster, seed). Nothing is written to disk. '''
    def __init__(self, device, n_samples, test_fraction=0.3):
        self.device, self.n, self.tf = device, n_samples, test_fraction
        self.cache = {}

    def get(self, cluster, seed):
        key = (cluster, seed)
        if key in self.cache:
            return self.cache[key]
        from generate_datasets import build_generator
        from classes.models.hydra_explainable import HydraModelExplainable
        gen, _ = build_generator(cluster)
        X, y, A = gen.generate_data_and_attribs(self.n, seed=seed)
        n_test = int(round(self.n * self.tf))
        perm = np.random.RandomState(seed + 1000).permutation(self.n)
        te, tr = perm[:n_test], perm[n_test:]
        Xtr, Xte = X[tr][:, 0, :], X[te][:, 0, :]
        model = HydraModelExplainable(input_dim=Xtr.shape[1], seed=seed, device=self.device)
        model.fit(Xtr, y[tr])
        acc = float(np.mean(model.predict(Xte) == y[te]))
        out = {"model": model, "X": Xte.astype(np.float32), "Phi": A[te][:, 0, :], "y": y[te], "acc": acc}
        self.cache[key] = out
        return out


def gt_metrics_one(S, Phi):
    ''' Per-sample metrics of map S against ground truth Phi (repo definitions + magnitude cosine + signed-rank top-10%). '''
    from saliency_ground_truth_metrics import evaluate_one_sample, topk_overlap
    r = evaluate_one_sample(S, Phi, topk_fractions=(0.05, 0.10, 0.20), magnitude_tol=0.05)
    r["mag_cos"] = C_cos(np.abs(S), np.abs(Phi))
    # ranking by the SIGNED value (largest positive first) instead of |S|: topk_overlap ranks by |.|, so pass the positive part
    r["topk10_iou_signed"] = topk_overlap(np.maximum(S, 0.0) + 1e-12 * S, Phi, 0.10)["iou"]
    return r


def C_cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-12 else np.nan


def eval_gt(bank, specs, clusters, seeds, n_eval, tag, log):
    ''' Rows: one per (spec, cluster, seed) with the sample-mean of every metric. '''
    rows = []
    for ck in clusters:
        for sd in seeds:
            t0 = time.time()
            b = bank.get(ck, sd)
            gate_ok = b["acc"] >= gate_for(ck)
            n = min(n_eval, len(b["X"])) if n_eval else len(b["X"])
            maps = explain_specs(b["model"], b["X"][:n], specs, seed=sd)
            for sp in specs:
                S = maps[sp]
                per = [gt_metrics_one(S[i].astype(np.float64), b["Phi"][i].astype(np.float64)) for i in range(n)]
                df = pd.DataFrame(per)
                row = {"spec": sp.name(), "cluster": ck, "seed": sd, "acc": b["acc"], "gate_ok": gate_ok, "n": n, "split": tag}
                for c in GT_COLS:
                    row[c] = float(np.nanmean(df[c])) if c in df and df[c].notna().any() else np.nan
                # undefined F1 (no overlap at all) counts as 0 in the composite, not as a missing value
                f1 = df["confmat_f1"].fillna(0.0)
                row["composite_signed"] = float(np.mean([np.nanmean(df["cosine_similarity"]), f1.mean(), np.nanmean(df["topk10_iou"])]))
                row["composite_magnitude"] = float(np.mean([np.nanmean(df["mag_cos"]), np.nanmean(df["topk10_iou"]), np.nanmean(df["topk5_iou"])]))
                rows.append(row)
            log(f"  [{tag}] {ck:15s} seed {sd}: acc {b['acc']:.2f}{'' if gate_ok else '  (BELOW GATE -> dropped)'}  {len(specs)} specs  {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


def unit_table(df, objective):
    ''' spec x unit(cluster,seed) matrix of the objective, gate-failing units removed. '''
    d = df[[a >= gate_for(c) for a, c in zip(df["acc"], df["cluster"])]]      # the gate is applied here, from the stored accuracy
    return d.pivot_table(index="spec", columns=["cluster", "seed"], values=objective)


def summarise_vs_paper(df, objective, specs=None):
    ''' Paired differences to the paper's choice over (cluster, seed) units: mean, bootstrap CI, Wilcoxon, Holm. '''
    M = unit_table(df, objective)
    if "paper" not in M.index:
        raise RuntimeError("paper spec missing")
    base = M.loc["paper"]
    names = list(M.index) if specs is None else [s for s in specs if s in M.index]
    rows = []
    for nm in names:
        diff = (M.loc[nm] - base).dropna().values
        mean_, lo, hi = C.bootstrap_ci(diff) if len(diff) > 1 else (np.nan, np.nan, np.nan)
        p = C.wilcoxon_p(diff) if nm != "paper" and len(diff) > 1 else np.nan
        # per-cluster mean (equal cluster weights) of the objective
        cl = M.loc[nm].groupby(level=0).mean()
        rows.append({"spec": nm, "objective": float(M.loc[nm].mean()), "cluster_balanced": float(cl.mean()), "diff_vs_paper": mean_, "ci_lo": lo, "ci_hi": hi,
                     "p_wilcoxon": p, "frac_units_better": float((diff > 0).mean()) if len(diff) else np.nan, "n_units": len(diff),
                     **{f"obj_{c}": float(v) for c, v in cl.items()}})
    out = pd.DataFrame(rows)
    mask = out["spec"] != "paper"
    out.loc[mask, "p_holm"] = C.holm(out.loc[mask, "p_wilcoxon"].values)
    return out.sort_values("cluster_balanced", ascending=False).reset_index(drop=True)


# ============================================================================================================ stage helpers
def specs_from_names(names):
    return [spec_from_name(n) for n in names]


def best_levels_from_oat(oat_df, objective, min_gain, n_levels=2):
    ''' For each axis: the paper level plus the best non-paper level(s) that beat the paper by > min_gain on DEV. '''
    M = unit_table(oat_df, objective)
    score = {nm: float(M.loc[nm].mean()) for nm in M.index}
    base = score["paper"]
    levels = {}
    for ax, lvls in AXES.items():
        paper_lv = getattr(Spec(), ax)
        cands = []
        for lv in lvls:
            if lv == paper_lv:
                continue
            nm = replace(Spec(), **{ax: lv}).name()
            if nm in score and score[nm] - base > min_gain:
                cands.append((score[nm], lv))
        cands.sort(reverse=True)
        if cands:
            levels[ax] = [paper_lv] + [lv for _, lv in cands[: n_levels - 1]]
    return levels, score


# ================================================================================================================ real data
def paired_masking(model, X, y, spec, ops, fractions, seed, max_samples, use_absolute=True):
    from classes.fast_eval import evaluate_masking_fast
    rows = []
    imp = lambda Xc: explain_specs(model, Xc, [spec], seed=seed)[spec]
    for op in ops:
        sdf, summ = evaluate_masking_fast(model, X, y, imp, fractions=fractions, use_absolute=use_absolute, only_correct=True,
                                          random_repeats=3, seed=seed, max_samples=max_samples, perturbation_name=op)
        if len(summ) == 0:
            continue
        for fr in fractions:
            s = summ[summ["fraction"] == fr].set_index("mode")
            rows.append({"operator": op, "fraction": fr, "top_drop": s.loc["top", "mean_bounded_relative_score_drop"],
                         "bottom_drop": s.loc["bottom", "mean_bounded_relative_score_drop"], "random_drop": s.loc["random", "mean_bounded_relative_score_drop"],
                         "top_flip": s.loc["top", "flip_rate"]})
    return rows


def completeness(model, X, spec, seed):
    maps, ex = explain_specs(model, X, [spec], seed=seed, return_target=True)
    tot, tg = ex["total"][spec], ex["target"]
    corr = float(np.corrcoef(tot, tg)[0, 1]) if len(tot) > 2 and np.std(tot) > 0 and np.std(tg) > 0 else np.nan
    rel = float(np.median(np.abs(tot - tg) / (np.abs(tg) + 1e-6)))
    return corr, rel


def time_spec(model, X, spec, reps=3):
    import torch
    X = X[:32]
    explain_specs(model, X, [spec])
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        explain_specs(model, X, [spec])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) / len(X) * 1000)
    return float(np.median(ts))


def eval_real(datasets, tag, specs, device, args, log, cmap):
    rows = []
    for ds in datasets:
        try:
            model, (xtr, ytr, xte, yte) = C.fit_hydra(ds, args.seed, device)
        except Exception as e:                                           # noqa: BLE001
            log(f"  [{tag}] {ds}: skipped ({e})")
            continue
        xte = np.asarray(xte, dtype=np.float32).reshape(len(xte), -1)
        yte = np.asarray(yte)
        n = min(args.max_samples, len(xte))
        t0 = time.time()
        for sp in specs:
            corr, rel = completeness(model, xte[:n], sp, args.seed)
            for r in paired_masking(model, xte, yte, sp, args.operators, (args.fraction,), args.seed, args.max_samples):
                rows.append({"spec": sp.name(), "dataset": ds, "cluster": cmap.get(ds, -1), "split": tag, "complete_corr": corr, "complete_relerr": rel,
                             "rank": "abs", **r})
        # ranking-rule sanity: the paper's choice and the first shortlisted non-paper spec ranked by SIGNED value
        for sp in specs[:2]:
            for r in paired_masking(model, xte, yte, sp, args.operators, (args.fraction,), args.seed, args.max_samples, use_absolute=False):
                rows.append({"spec": sp.name(), "dataset": ds, "cluster": cmap.get(ds, -1), "split": tag, "complete_corr": np.nan, "complete_relerr": np.nan,
                             "rank": "signed", **r})
        log(f"  [{tag}] {ds}: {len(specs)} specs  {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


# ==================================================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["oat", "factorial", "heldout", "real", "report", "all"])
    ap.add_argument("--output-dir", default="outputs/review_response/16_design_space")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 dev seed, 2 held-out seeds, 160 samples, 20 eval samples, 2+1 real datasets")
    ap.add_argument("--clusters", nargs="*", default=CLUSTERS)
    ap.add_argument("--dev-seeds", type=int, nargs="*", default=[101, 102, 103])
    ap.add_argument("--heldout-seeds", type=int, nargs="*", default=[201, 202, 203, 204, 205])
    ap.add_argument("--n-samples", type=int, default=300, help="series generated per (cluster, seed) before the train/test split (repo default)")
    ap.add_argument("--n-eval", type=int, default=0, help="test series scored per unit (0 = all)")
    ap.add_argument("--objective", default="composite_signed", choices=["composite_signed", "composite_magnitude"])
    ap.add_argument("--min-gain", type=float, default=0.005, help="an OAT change enters the factorial only if it beats the paper by more than this on DEV")
    ap.add_argument("--max-factorial", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=6, help="size of the dev-selected shortlist carried to held-out / real data")
    ap.add_argument("--dev-per-cluster", type=int, default=10)
    ap.add_argument("--heldout-per-cluster", type=int, default=10)
    ap.add_argument("--real-dev", nargs="*", default=None)
    ap.add_argument("--real-heldout", nargs="*", default=None)
    ap.add_argument("--closest-csv", default="outputs/clustering/csv/closest_20_datasets_per_cluster.csv")
    ap.add_argument("--cluster-csv", default="outputs/clustering/csv/ucr_dataset_clusters_k4_with_types.csv")
    ap.add_argument("--operators", nargs="*", default=["global_mean", "local_mean", "linear_interpolation"])
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--max-samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--gate", type=float, default=None, help="one HYDRA test-accuracy gate for every cluster (default: 0.90, Spiky 0.80); 0 keeps all units")
    ap.add_argument("--shortlist-file", default=None, help="use this fixed shortlist (one spec per line) instead of re-deriving it from the development CSVs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.dev_seeds, args.heldout_seeds = args.dev_seeds[:1], args.heldout_seeds[:2]
        args.n_samples, args.n_eval, args.top_k, args.max_factorial = 160, 20, 3, 24
        args.max_samples = 8
        if not args.real_dev:
            args.real_dev = ["GunPoint", "ItalyPowerDemand"]
        if not args.real_heldout:
            args.real_heldout = ["Coffee"]

    global GATE_OVERRIDE
    GATE_OVERRIDE = args.gate
    device = C.get_device(args)
    out = C.out_dir(args)
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    obj = args.objective
    bank = Bank(device, args.n_samples)
    stages = ["oat", "factorial", "heldout", "real", "report"] if args.stage == "all" else [args.stage]

    def cached(name, fn):
        p = out / name
        if p.exists() and not args.force:
            log(f"  (using cached {p.name})")
            return pd.read_csv(p)
        df = fn()
        df.to_csv(p, index=False)
        return df

    # ---------------------------------------------------------------------------------------------------- stage: oat
    oat = None
    if any(s in stages for s in ("oat", "factorial", "heldout", "real", "report")):
        C.banner("STAGE 1  one-at-a-time screening on DEV synthetic seeds (paper + every single-axis change + controls)")
        oat = cached("gt_oat_dev.csv", lambda: eval_gt(bank, one_at_a_time(), args.clusters, args.dev_seeds, args.n_eval, "dev", log))
        s1 = summarise_vs_paper(oat, obj)
        s1.to_csv(out / "gt_oat_dev_summary.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 100):
            log(f"\nDEV, {obj}, equal cluster weights; diff = change vs the paper's choice, CI over (cluster, seed) units")
            log(s1[["spec", "cluster_balanced", "diff_vs_paper", "ci_lo", "ci_hi", "frac_units_better"]].round(4).to_string(index=False))

    # ----------------------------------------------------------------------------------------------- stage: factorial
    fac = None
    if any(s in stages for s in ("factorial", "heldout", "real", "report")):
        C.banner("STAGE 2  factorial grid over the best levels of every axis that helped (DEV seeds only)")
        levels, score = best_levels_from_oat(oat, obj, args.min_gain)
        log("axes that helped on DEV and the levels kept: " + (str({k: v for k, v in levels.items()}) if levels else "none -> the paper's choice is not improved on any single axis"))
        grid = full_grid(levels) if levels else [Spec()]
        # greedy-all: best level of every helpful axis simultaneously
        greedy = Spec(**{ax: lv[1] for ax, lv in levels.items()}) if levels else Spec()
        if len(grid) > args.max_factorial:
            rng = np.random.default_rng(0)
            keep = rng.choice(len(grid), size=args.max_factorial, replace=False)
            grid = [grid[i] for i in sorted(keep)]
            log(f"  grid has more than {args.max_factorial} cells -> random subsample (seed 0)")
        grid = list({s.name(): s for s in grid + [greedy, Spec()]}.values())
        log(f"  {len(grid)} variants")
        fac = cached("gt_factorial_dev.csv", lambda: eval_gt(bank, grid, args.clusters, args.dev_seeds, args.n_eval, "dev", log))
        s2 = summarise_vs_paper(fac, obj)
        s2.to_csv(out / "gt_factorial_dev_summary.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 90):
            log("\nTOP 12 on DEV")
            log(s2.head(12)[["spec", "cluster_balanced", "diff_vs_paper", "ci_lo", "ci_hi"]].round(4).to_string(index=False))

    # ----------------------------------------------------------------------------------------- shortlist (dev-only!)
    def make_shortlist():
        allp = pd.concat([oat, fac]) if fac is not None else oat
        allp = allp.drop_duplicates(["spec", "cluster", "seed"])
        s = summarise_vs_paper(allp, obj)
        ctrl = {replace(Spec(), weight=w).name() for w in CONTROL_WEIGHTS}
        cand = [r for r in s["spec"] if r != "paper" and r not in ctrl]
        top = cand[: args.top_k]
        exact = Spec(weight="contrib", spread="tapprod").name()           # exact-completeness reference
        exact2 = Spec(weight="contrib", spread="uniform", edge="renorm").name()
        names = ["paper"] + top + [x for x in (exact, exact2) if x not in top] + sorted(ctrl)
        return list(dict.fromkeys(names)), s

    short = None
    if any(s in stages for s in ("heldout", "real", "report")):
        short, dev_summary = make_shortlist()
        if args.shortlist_file:
            short = [l.strip() for l in open(args.shortlist_file) if l.strip()]
        dev_summary.to_csv(out / "dev_summary_all.csv", index=False)
        (out / "shortlist.txt").write_text("\n".join(short))
        log("\nSHORTLIST (chosen on DEV only):\n  " + "\n  ".join(short))

    # ------------------------------------------------------------------------------------------------ stage: heldout
    held = None
    if any(s in stages for s in ("heldout", "report")):
        C.banner("STAGE 3  shortlist on HELD-OUT synthetic seeds (new data, new HYDRA fits)")
        held = cached("gt_heldout.csv", lambda: eval_gt(bank, specs_from_names(short), args.clusters, args.heldout_seeds, args.n_eval, "heldout", log))
        h = summarise_vs_paper(held, obj)
        h.to_csv(out / "gt_heldout_summary.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 90):
            log("\nHELD-OUT, paired vs paper (Holm over the shortlist)")
            log(h[["spec", "cluster_balanced", "diff_vs_paper", "ci_lo", "ci_hi", "p_holm", "frac_units_better"]].round(4).to_string(index=False))
            dv = dev_summary.set_index("spec")["cluster_balanced"]
            hv = h.set_index("spec")["cluster_balanced"]
            ctrl_names = {replace(Spec(), weight=w).name() for w in CONTROL_WEIGHTS}
            both = [n for n in short if n in dv.index and n in hv.index and n not in ctrl_names]
            from scipy.stats import spearmanr
            if len(both) > 3:
                rho = spearmanr(dv[both], hv[both])[0]
                log(f"\nSelection check: Spearman(dev score, held-out score) over the shortlist = {rho:.2f}  (near 0 or negative = the search found noise)")
            gain_dev = dev_summary.set_index("spec")["diff_vs_paper"]
            gain_held = h.set_index("spec")["diff_vs_paper"]
            log("winner's curse (dev gain -> held-out gain):")
            for n in short[1:]:
                if n in gain_dev.index and n in gain_held.index:
                    log(f"  {n[:80]:80s} {gain_dev[n]:+.4f} -> {gain_held[n]:+.4f}")

    # --------------------------------------------------------------------------------------------------- stage: real
    real = None
    if any(s in stages for s in ("real", "report")):
        C.banner("STAGE 4  shortlist on real data: completeness, masking sanity, cost (DEV and HELD-OUT datasets)")
        cmap = C.cluster_map(args) if not args.quick else {}
        if args.real_dev is not None:
            dev_ds, held_ds = list(args.real_dev), list(args.real_heldout or [])
        else:
            from utils.cli import select_datasets_from_closest
            closest = C.resolve_path(args.closest_csv)
            dev_ds = select_datasets_from_closest(closest, datasets_per_cluster=args.dev_per_cluster)
            both_ds = select_datasets_from_closest(closest, datasets_per_cluster=args.dev_per_cluster + args.heldout_per_cluster)
            held_ds = [d for d in both_ds if d not in set(dev_ds)]
        specs = specs_from_names(short)

        def run_real():
            a = eval_real(dev_ds, "dev", specs, device, args, log, cmap)
            b = eval_real(held_ds, "heldout", specs, device, args, log, cmap)
            return pd.concat([a, b], ignore_index=True)

        real = cached("real_data.csv", run_real)

        # cost on the longest-dataset model of the first dev dataset available
        def run_cost():
            ds = (dev_ds + held_ds)[0]
            model, (xtr, ytr, xte, yte) = C.fit_hydra(ds, args.seed, device)
            xte = np.asarray(xte, dtype=np.float32).reshape(len(xte), -1)
            return pd.DataFrame([{"spec": sp.name(), "dataset": ds, "ms_per_series": time_spec(model, xte, sp)} for sp in specs])
        cost = cached("cost.csv", run_cost)

    # ------------------------------------------------------------------------------------------------- stage: report
    if "report" in stages:
        C.banner("REPORT")
        write_report(out, obj, short, oat, fac, held, real, cost if real is not None else None, dev_summary, args)

    (out / "run_log.txt").write_text("\n".join(lines))
    print(f"\nall outputs in {out}")


# ================================================================================================================== report
def write_report(out, obj, short, oat, fac, held, real, cost, dev_summary, args):
    md = ["# Design-space study of eHYDRA's saliency projection\n"]
    md.append(f"Objective for selection: `{obj}` (mean of signed cosine, confusion-matrix F1, top-10% IoU; or magnitude version), equal cluster weights, "
              f"unit = (cluster, data seed). DEV seeds {args.dev_seeds}; HELD-OUT seeds {args.heldout_seeds}. Variants chosen on DEV only.\n")

    # 1. axis effects on DEV
    s1 = summarise_vs_paper(oat, obj)
    md.append("## 1. Single-axis effects on DEV (paper = 0)\n")
    rows = []
    for _, r in s1.iterrows():
        rows.append(f"| `{r['spec']}` | {r['cluster_balanced']:.3f} | {r['diff_vs_paper']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['frac_units_better']:.2f} |")
    md.append("| change | score | diff vs paper | 95% CI | units better |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")

    # 2. held-out
    if held is not None:
        h = summarise_vs_paper(held, obj)
        md.append("## 2. Shortlist on HELD-OUT seeds (paired vs paper, Holm over shortlist)\n")
        rows = [f"| `{r['spec']}` | {r['cluster_balanced']:.3f} | {r['diff_vs_paper']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | "
                f"{'' if pd.isna(r.get('p_holm')) else format(r['p_holm'], '.3g')} | {r['frac_units_better']:.2f} |" for _, r in h.iterrows()]
        md.append("| variant | score | diff vs paper | 95% CI | p (Holm) | units better |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
        md.append("Per cluster (held-out, objective):\n")
        cols = [c for c in h.columns if c.startswith("obj_")]
        md.append(h[["spec"] + cols].round(3).to_markdown(index=False) + "\n")
        # metric-by-metric for the paper vs the best held-out non-control variant
        mets = held[[a >= gate_for(c) for a, c in zip(held["acc"], held["cluster"])]].groupby("spec")[GT_COLS].mean().round(3)
        md.append("Ground-truth metrics, mean over held-out units:\n\n" + mets.to_markdown() + "\n")

    # 3. real data
    if real is not None and len(real):
        md.append("## 3. Real data: completeness and masking sanity (DEV and HELD-OUT datasets)\n")
        r = real[real["rank"] == "abs"].copy()
        r["gap"] = r["top_drop"] - r["bottom_drop"]
        g = r.groupby(["split", "spec"]).agg(complete_corr=("complete_corr", "mean"), complete_relerr=("complete_relerr", "median"), gap=("gap", "mean"),
                                           top_drop=("top_drop", "mean"), n_ds=("dataset", "nunique")).round(3).reset_index()
        md.append(g.to_markdown(index=False) + "\n")
        r2 = real[real["rank"] == "signed"].copy()
        if len(r2):
            r2["gap"] = r2["top_drop"] - r2["bottom_drop"]
            md.append("Masking gap when ranking by the SIGNED value instead of |S| (axis: ranking rule):\n\n" +
                      r2.groupby(["split", "spec"])["gap"].mean().round(3).reset_index().to_markdown(index=False) + "\n")
        if cost is not None:
            md.append("Cost (ms per series, one dataset, batched):\n\n" + cost.round(2).to_markdown(index=False) + "\n")
    (out / "design_space_report.md").write_text("\n".join(md))
    print((out / "design_space_report.md").read_text()[:6000])
    print(f"\nwrote {out / 'design_space_report.md'}")


if __name__ == "__main__":
    main()
