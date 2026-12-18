''' 18 -- Ground truth on REAL backgrounds, model-free baselines against ground truth, and a second model (MiniRocket-style).

Place at <repo>/scripts/review_response/18_groundtruth_real_and_second_model.py
(needs classes/design_space.py, classes/minirocket_lite.py, scripts/analysis/saliency_ground_truth_metrics.py,
 scripts/synthetic_dataset_generation/ for --source generators)

SOURCES (what supplies the series and the known attribution Phi)
  --source real        SEMI-SYNTHETIC injection into REAL UCR series. Real series (class labels ignored, pooled train+test) are the
                       non-discriminative background; a Hann-windowed sinusoidal burst is injected at a random position (width
                       --width x L) with an amplitude of --amp x the series' own standard deviation. Class 1 gets a high-frequency burst
                       (--f-high cycles per window), class 0 a low-frequency burst (--f-low), so the class is carried by the burst's FREQUENCY and its
                       position is random: a sign-free amplitude map can localise the burst but cannot tell which way it pushes the score, and a
                       position-blind pooling model (HYDRA) must work out where its own evidence came from.
                       Phi = (2y - 1) * 1[t in burst]   (same convention as the repo's generators: sign = direction of the class evidence).
  --source generators  The repo's four cluster-calibrated generators (as in scripts/review_response/16_design_space.py).

EXPLAINERS scored against Phi on the SAME fitted model(s) with the repo's metrics (cosine, F1, top-k precision / IoU) + magnitude cosine:
  HYDRA:        eHYDRA (linear), eHYDRA-exact, unit weights, |w|/sigma, random weights, permuted weights
  MiniRocket:   eMiniRocket (exact additive evidence of the MiniRocket-style model in classes/minirocket_lite.py)
  Model-free:   amplitude |x-mean|, signed deviation x-mean, roughness |dx|, local variance, uniform-random saliency
UNIT of analysis = (background dataset or cluster, data seed). Units whose model test accuracy is below --gate are dropped, per model.
Paired differences to eHYDRA (linear) use bootstrap CIs over units, Wilcoxon, Holm.

Usage:  python scripts/review_response/18_groundtruth_real_and_second_model.py --source real --quick
        python scripts/review_response/18_groundtruth_real_and_second_model.py --source real --datasets-per-cluster 10 --seeds 3     # real backgrounds, 38 datasets
        python scripts/review_response/18_groundtruth_real_and_second_model.py --source generators --seeds 10                          # second model on the synthetic generators
'''
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                       # noqa: E402

ROOT = C.PROJECT_ROOT
sys.path.insert(0, str(ROOT / "scripts" / "synthetic_dataset_generation"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from classes.design_space import Spec, explain_specs, reference_means                     # noqa: E402

COLS = ["cosine_similarity", "confmat_f1", "topk10_iou", "topk10_precision", "mag_cos"]
HYDRA_EXPLAINERS = {"ehydra_lin": Spec(), "ehydra_exact": Spec(weight="contrib", edge="renorm"), "unit_weights": Spec(weight="unit"),
                    "abs_weights": Spec(weight="abs"), "random_weights": Spec(weight="random"), "permuted_weights": Spec(weight="permuted"),
                    # Pre-specified before any run on seeds >= 800: reference-based exact form, w_j (z'_j - r_j) over active features, r = training mean of z'. No tuning knobs.
                    "ehydra_centred": Spec(weight="contrib_centred", edge="renorm")}
LABEL = {"ehydra_lin": "eHYDRA (linear)", "ehydra_exact": "eHYDRA-exact", "unit_weights": "Unit weights", "abs_weights": "Sign-free weights",
         "random_weights": "Random weights", "permuted_weights": "Permuted weights", "eminirocket": "eMiniRocket (second model)",
         "amplitude": "Amplitude |x-mean|", "signed_dev": "Signed deviation x-mean", "roughness": "Roughness |dx|", "local_variance": "Local variance",
         "random_saliency": "Random saliency"}
LABEL.update({"ehydra_centred": "eHYDRA-centred", "hybrid_centred_unit": "Hybrid: centred x unit"})
LABEL.update({"erocket": "eROCKET (third model)", "erocket_centred": "eROCKET (centred)"})
LABEL.update({"emultirocket": "eMultiRocket", "emultirocket_centred": "eMultiRocket (centred)"})
LABEL.update({"hybrid_prod": "Hybrid: exact x unit", "hybrid_sign": "Hybrid: sign(exact) x unit", "eminirocket_centred": "eMiniRocket (centred)"})
# Pre-specified before any run on seeds >= 500: two hybrids that take sign from the exact map and support from the structure (unit-weight) map. No tuning knobs.
HYBRIDS = {"hybrid_prod": lambda ex, un: ex * un, "hybrid_sign": lambda ex, un: np.sign(ex) * un}
GATE = {"high_frequency": 0.90, "short_rough": 0.90, "smooth": 0.90, "spiky": 0.80}


# ------------------------------------------------------------------------------------------------------------------ metrics
def metrics_one(S, Phi):
    from saliency_ground_truth_metrics import evaluate_one_sample
    r = evaluate_one_sample(S.astype(np.float64), Phi.astype(np.float64), topk_fractions=(0.10,), magnitude_tol=0.05)
    a, b = np.abs(S.astype(np.float64)), np.abs(Phi.astype(np.float64))
    d = np.linalg.norm(a) * np.linalg.norm(b)
    r["mag_cos"] = float(a @ b / d) if d > 1e-12 else np.nan
    return r


def summarise_maps(maps, Phi, name, meta):
    per = pd.DataFrame([metrics_one(m, p) for m, p in zip(maps, Phi)])
    row = dict(meta, explainer=name)
    for c in COLS:
        row[c] = float(per[c].fillna(0.0).mean()) if c == "confmat_f1" else float(np.nanmean(per[c]))
    row["composite"] = float(np.mean([row["cosine_similarity"], row["confmat_f1"], row["topk10_iou"]]))
    return row


# ------------------------------------------------------------------------------------------------------------------- sources
def inject_real(Xpool, n, seed, width, amp, f_low, f_high):
    ''' n series drawn from the real pool; class-dependent frequency burst at a random position. Returns X (n, L), y, Phi (n, L). '''
    rng = np.random.default_rng(seed)
    L = Xpool.shape[1]
    w = max(24, int(round(width * L)))
    idx = rng.integers(0, len(Xpool), n)
    X = Xpool[idx].astype(np.float64).copy()
    y = (np.arange(n) % 2).astype(int)
    rng.shuffle(y)
    Phi = np.zeros_like(X)
    tt = np.arange(w)
    for i in range(n):
        start = int(rng.integers(0, L - w + 1))
        f = f_high if y[i] == 1 else f_low
        sd = X[i].std() + 1e-8
        burst = amp * sd * np.hanning(w) * np.sin(2 * np.pi * f * tt / w + rng.uniform(0, 2 * np.pi))
        X[i, start:start + w] += burst
        Phi[i, start:start + w] = 2 * y[i] - 1
    return X.astype(np.float32), y, Phi.astype(np.float32)


def load_pool(ds):
    from utils.data_utils import load_dataset
    xtr, ytr, xte, yte, _ = load_dataset(ds)
    return np.concatenate([np.asarray(xtr), np.asarray(xte)], 0).reshape(len(xtr) + len(xte), -1).astype(np.float32)


def split(X, y, Phi, seed, test_fraction=0.3):
    n = len(X)
    perm = np.random.RandomState(seed + 1000).permutation(n)
    n_te = int(round(n * test_fraction))
    te, tr = perm[:n_te], perm[n_te:]
    return X[tr], y[tr], X[te], y[te], Phi[te]


# --------------------------------------------------------------------------------------------------------------- explainers
def model_free(X, seed):
    rng = np.random.default_rng(seed + 11)
    L = X.shape[1]
    w = max(3, L // 20)
    c = X - X.mean(1, keepdims=True)
    return {"amplitude": np.abs(c), "signed_dev": c,
            "roughness": uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=w, axis=1),
            "local_variance": np.maximum(uniform_filter1d(X ** 2, size=w, axis=1) - uniform_filter1d(X, size=w, axis=1) ** 2, 0),
            "random_saliency": rng.uniform(-1, 1, X.shape)}


def ref_energy(S_unc, R):
    ''' Mean over series of ||reference-term map||^2 / ||uncentred map||^2: how much of the uncentred map is just the feature-mean level (S_unc - S_centred is exactly that term). '''
    return float(np.mean((R ** 2).sum(1) / ((S_unc ** 2).sum(1) + 1e-12)))


def run_unit(meta, Xtr, ytr, Xte, yte, Phi, args, device, gate):
    from classes.models.hydra_explainable import HydraModelExplainable
    n = min(args.n_eval, len(Xte)) if args.n_eval else len(Xte)
    Xe, Pe = Xte[:n], Phi[:n]
    rows = []
    acc = float("nan")
    if not args.only_minirocket:
        model = HydraModelExplainable(input_dim=Xtr.shape[1], seed=meta["seed"], device=device)
        model.fit(Xtr, ytr)
        acc = float(np.mean(model.predict(Xte) == yte))
    if not args.only_minirocket and acc >= gate:
        specs = list(HYDRA_EXPLAINERS.values())
        ref = reference_means(model, Xtr)
        maps, info = explain_specs(model, Xe, specs, seed=meta["seed"], ref=ref, return_target=True)
        sp_c, sp_x = HYDRA_EXPLAINERS["ehydra_centred"], HYDRA_EXPLAINERS["ehydra_exact"]
        share = float(np.mean(np.abs(info["offset"][sp_c]) / (np.abs(info["target"]) + 1e-6)))        # reference term relative to the score being decomposed
        cos_cx = float(np.mean([a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12) for a, b in zip(maps[sp_c], maps[sp_x])]))
        for k, sp in HYDRA_EXPLAINERS.items():
            rows.append(dict(summarise_maps(maps[sp], Pe, k, dict(meta, model="HYDRA", acc=acc)), ref_offset_share=share if k == "ehydra_centred" else np.nan,
                             cos_to_exact=cos_cx if k == "ehydra_centred" else np.nan))
        ex_m, un_m = maps[HYDRA_EXPLAINERS["ehydra_exact"]], maps[HYDRA_EXPLAINERS["unit_weights"]]
        for k, fn in HYBRIDS.items():
            rows.append(summarise_maps(fn(ex_m, un_m), Pe, k, dict(meta, model="HYDRA", acc=acc)))
        rows.append(summarise_maps(maps[sp_c] * un_m, Pe, "hybrid_centred_unit", dict(meta, model="HYDRA", acc=acc)))
        for k, m in model_free(Xe, meta["seed"]).items():
            rows.append(summarise_maps(m, Pe, k, dict(meta, model="none", acc=acc)))
    if not args.no_minirocket:
        from classes.minirocket_lite import MiniRocketLite
        try:
            mr = MiniRocketLite(num_features=args.num_features, seed=meta["seed"], device=device).fit(Xtr, ytr)
            acc_mr = float(np.mean(mr.predict(Xte) == yte))
            if acc_mr >= gate:
                Su, Sc = mr.explain_batch(Xe), mr.explain_batch(Xe, center=True)
                rows.append(summarise_maps(Su, Pe, "eminirocket", dict(meta, model="MiniRocket", acc=acc_mr)))
                rows.append(summarise_maps(Sc, Pe, "eminirocket_centred", dict(meta, model="MiniRocket", acc=acc_mr)))
                rows.append(dict(summarise_maps(Su - Sc, Pe, "eminirocket_refterm", dict(meta, model="MiniRocket", acc=acc_mr)), ref_energy_share=ref_energy(Su, Su - Sc)))
        except Exception as e:                                                # noqa: BLE001
            print(f"    MiniRocket failed on {meta['unit']}: {e}")
    if args.rocket:
        from classes.rocket_lite import RocketLite
        try:
            rk = RocketLite(num_kernels=args.rocket_kernels, seed=meta["seed"], device=device).fit(Xtr, ytr)
            acc_rk = float(np.mean(rk.predict(Xte) == yte))
            if acc_rk >= gate:
                Su, Sc = rk.explain_batch(Xe, center=False), rk.explain_batch(Xe, center=True)
                rows.append(summarise_maps(Su, Pe, "erocket", dict(meta, model="ROCKET", acc=acc_rk)))
                rows.append(summarise_maps(Sc, Pe, "erocket_centred", dict(meta, model="ROCKET", acc=acc_rk)))
                rows.append(dict(summarise_maps(Su - Sc, Pe, "erocket_refterm", dict(meta, model="ROCKET", acc=acc_rk)), ref_energy_share=ref_energy(Su, Su - Sc)))
        except Exception as e:                                                # noqa: BLE001
            print(f"    ROCKET failed on {meta['unit']}: {e}")
    if args.multirocket:
        from classes.multirocket_lite import MultiRocketLite, completeness_check
        try:
            mm = MultiRocketLite(num_features=args.multirocket_features, seed=meta["seed"], device=device).fit(Xtr, ytr)
            acc_mm = float(np.mean(mm.predict(Xte) == yte))
            if acc_mm >= gate:
                Su, Sc = mm.explain_batch(Xe, center=False), mm.explain_batch(Xe, center=True)
                comp = completeness_check(mm, Xe[:16], center=True)
                rows.append(dict(summarise_maps(Su, Pe, "emultirocket", dict(meta, model="MultiRocket", acc=acc_mm)), completeness_err=comp))
                rows.append(dict(summarise_maps(Sc, Pe, "emultirocket_centred", dict(meta, model="MultiRocket", acc=acc_mm)), completeness_err=comp))
                rows.append(dict(summarise_maps(Su - Sc, Pe, "emultirocket_refterm", dict(meta, model="MultiRocket", acc=acc_mm)), ref_energy_share=ref_energy(Su, Su - Sc)))
        except Exception as e:                                                # noqa: BLE001
            print(f"    MultiRocket failed on {meta['unit']}: {e}")
    return rows, acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap, "outputs/review_response/18_groundtruth")
    ap.add_argument("--source", choices=["real", "generators"], default="real")
    ap.add_argument("--seeds", type=int, default=3, help="data/model seeds per background dataset (real) or per cluster (generators)")
    ap.add_argument("--seed-offset", type=int, default=300)
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--width", type=float, default=0.20, help="burst width as a fraction of the series length")
    ap.add_argument("--amp", type=float, default=2.0, help="burst amplitude in units of each series' standard deviation")
    ap.add_argument("--f-low", type=float, default=2.0)
    ap.add_argument("--f-high", type=float, default=6.0)
    ap.add_argument("--gate", type=float, default=0.90, help="drop units whose model test accuracy is below this (generators: per-cluster gates)")
    ap.add_argument("--min-length", type=int, default=100, help="skip real backgrounds shorter than this (the burst needs room)")
    ap.add_argument("--num-features", type=int, default=9996)
    ap.add_argument("--no-minirocket", action="store_true")
    ap.add_argument("--rocket", action="store_true", help="also score a ROCKET-style model (PPV + max features; classes/rocket_lite.py): rows erocket, erocket_centred")
    ap.add_argument("--rocket-kernels", type=int, default=5000)
    ap.add_argument("--multirocket", action="store_true", help="also score a MultiRocket-style model (PPV, MPV, MIPV, LSPV on the series and its difference; classes/multirocket_lite.py): rows emultirocket, emultirocket_centred")
    ap.add_argument("--multirocket-features", type=int, default=9996)
    ap.add_argument("--only-minirocket", action="store_true", help="skip HYDRA and the model-free rows (use after changing MiniRocketLite; the MiniRocket rows are the only ones that change). Needs --merge-into.")
    ap.add_argument("--merge-into", default=None, help="with --only-minirocket: an earlier run's units.csv (same --source/--seeds/--seed-offset/datasets); its eminirocket rows are replaced by the new ones and all paired tables are recomputed")
    args = ap.parse_args()
    device = C.get_device(args)
    out = C.out_dir(args)
    C.banner(f"18 ground truth | source={args.source} | device {device}")

    units = []
    if args.source == "real":
        datasets = C.resolve_datasets(args)
        for ds in datasets:
            units += [(ds, s) for s in range(args.seeds)]
    else:
        from generate_datasets import build_generator
        for ck in ["high_frequency", "short_rough", "smooth", "spiky"]:
            units += [(ck, s) for s in range(args.seeds)]

    csv = out / "units.csv"
    done = pd.read_csv(csv) if csv.exists() and not args.force else pd.DataFrame()
    rows = done.to_dict("records") if len(done) else []
    finished = set(zip(done["unit"], done["seed"])) if len(done) else set()
    pool_cache = {}
    n_drop = 0
    for unit, s in units:
        if (unit, s) in finished:
            continue
        seed = args.seed_offset + s
        t0 = time.time()
        meta = {"unit": unit, "seed": seed, "source": args.source}
        if args.source == "real":
            if unit not in pool_cache:
                try:
                    pool_cache[unit] = load_pool(unit)
                except Exception as e:                                        # noqa: BLE001
                    print(f"  {unit}: skipped ({e})"); pool_cache[unit] = None
            pool = pool_cache[unit]
            if pool is None or pool.shape[1] < args.min_length:
                continue
            X, y, Phi = inject_real(pool, args.n_samples, seed, args.width, args.amp, args.f_low, args.f_high)
            gate = args.gate
        else:
            gen, _ = build_generator(unit)
            X3, y, A = gen.generate_data_and_attribs(args.n_samples, seed=seed)
            X, Phi = X3[:, 0, :].astype(np.float32), A[:, 0, :]
            gate = GATE[unit]
        Xtr, ytr, Xte, yte, Phite = split(X, y, Phi, seed)
        r, acc = run_unit(meta, Xtr, ytr, Xte, yte, Phite, args, device, gate)
        if not r:
            n_drop += 1
        rows += r
        pd.DataFrame(rows).to_csv(csv, index=False)
        print(f"  {unit:28s} seed {seed}: HYDRA acc {acc:.2f}{'' if (args.only_minirocket or acc >= gate) else '  (below gate: HYDRA explainers dropped)'}  {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    if args.only_minirocket:
        if not args.merge_into:
            sys.exit("--only-minirocket needs --merge-into <earlier units.csv>")
        old = pd.read_csv(args.merge_into)
        old = old[~old.explainer.isin(["eminirocket", "eminirocket_centred", "erocket", "erocket_centred", "eminirocket_refterm", "erocket_refterm", "emultirocket", "emultirocket_centred", "emultirocket_refterm"])]
        df = pd.concat([old, df], ignore_index=True)
    if df.empty:
        sys.exit("no unit passed the accuracy gate")
    df.to_csv(csv, index=False)
    C.banner(f"RESULT | {df.groupby('explainer')['unit'].nunique().max()} units | mean over units (gate {args.gate})")
    tab = df.pivot_table(index="explainer", values=COLS + ["composite"], aggfunc="mean")
    tab = tab.loc[[k for k in LABEL if k in tab.index]]
    with pd.option_context("display.width", 200):
        print(tab.round(3).to_string())

    diag = df[df.explainer.isin(["eminirocket_refterm", "erocket_refterm", "emultirocket_refterm", "ehydra_centred"])]
    if "completeness_err" in df and df.completeness_err.notna().any():
        print(f"\nMultiRocket completeness (centred, max relative error over the first 16 series per unit): worst {df.completeness_err.max():.2e}, median {df.completeness_err.median():.2e}")
    if len(diag):
        print("\nCENTRING DIAGNOSTIC (mean over units). refterm rows: map of the feature-mean term alone, scored against ground truth; ref_energy_share = its share of the uncentred map's energy.")
        print("ehydra_centred: ref_offset_share = |sum_active w r| / |score - intercept|; cos_to_exact = cosine(centred, exact).")
        with pd.option_context("display.width", 200):
            print(diag.groupby("explainer")[[c for c in ["cosine_similarity", "composite", "ref_energy_share", "ref_offset_share", "cos_to_exact"] if c in diag]].mean().round(3).to_string())
        diag.groupby("explainer").mean(numeric_only=True).to_csv(out / "centring_diagnostic.csv")
    # paired differences to eHYDRA (linear)
    base = df[df.explainer == "ehydra_lin"].set_index(["unit", "seed"])
    res = []
    for e in [k for k in LABEL if k != "ehydra_lin" and k in set(df.explainer)]:
        v = df[df.explainer == e].set_index(["unit", "seed"])
        common = v.index.intersection(base.index)
        if len(common) < 3:
            continue
        for m in COLS + ["composite"]:
            d = (v.loc[common, m] - base.loc[common, m]).values
            mean_, lo, hi = C.bootstrap_ci(d)
            res.append({"explainer": LABEL[e], "metric": m, "diff_vs_ehydra": mean_, "ci_lo": lo, "ci_hi": hi, "p": C.wilcoxon_p(d), "n_units": len(common)})
    r = pd.DataFrame(res)
    r["p_holm"] = C.holm(r["p"].values)
    r.to_csv(out / "paired_vs_ehydra.csv", index=False)
    base2 = df[df.explainer == "ehydra_exact"].set_index(["unit", "seed"])
    res2 = []
    for e in [k for k in LABEL if k not in ("ehydra_exact",) and k in set(df.explainer)]:
        v = df[df.explainer == e].set_index(["unit", "seed"])
        common = v.index.intersection(base2.index)
        if len(common) < 3:
            continue
        for m in COLS + ["composite"]:
            d = (v.loc[common, m] - base2.loc[common, m]).values
            mean_, lo, hi = C.bootstrap_ci(d)
            res2.append({"explainer": LABEL[e], "metric": m, "diff_vs_exact": mean_, "ci_lo": lo, "ci_hi": hi, "p": C.wilcoxon_p(d), "n_units": len(common)})
    r2 = pd.DataFrame(res2)
    if len(r2):
        r2["p_holm"] = C.holm(r2["p"].values)
        r2.to_csv(out / "paired_vs_exact.csv", index=False)
    print("\nPAIRED DIFFERENCE TO eHYDRA (linear): composite and cosine")
    with pd.option_context("display.width", 200):
        print(r[r.metric.isin(["composite", "cosine_similarity", "topk10_iou"])].round(3).to_string(index=False))
    tab.to_csv(out / "summary.csv")
    tex = tab.reset_index()
    tex["explainer"] = tex["explainer"].map(LABEL)
    C.save_text(out / "groundtruth_table.tex", C.latex_table(tex[["explainer"] + COLS + ["composite"]], f"Agreement with ground truth ({args.source}), mean over units.", f"tab:gt_{args.source}"))
    print(f"\n{n_drop} unit(s) below the accuracy gate for every model. all outputs in {out}")


if __name__ == "__main__":
    main()
