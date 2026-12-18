''' 22 -- Shortcut detection: does a model-based explanation reveal an artefact that the MODEL relies on, and stay quiet when it does not?

Place at <repo>/scripts/review_response/22_shortcut_detection.py

WHY THIS TEST
  A model-free saliency (amplitude, local variance, roughness) depends only on the INPUT, so it highlights an artefact whether or not the classifier uses it.
  A model-based explanation should highlight the artefact only when the model relies on it. This is the situation in which a user needs an explainer:
  "is my classifier cheating on this artefact?". Ground truth is known because we plant the artefact ourselves, and we verify reliance behaviourally.

DESIGN (per background dataset, seed, artefact type)
  A "shortcut" model : trained on data where the artefact appears in EVERY series of one target class and in none of the others.
  B "decoy"    model : trained on data where the SAME artefact appears in a random half of the series, independent of class.
  Both models are explained on the SAME test inputs: target-class test series with the artefact present (and predicted as the target class by both models).
  Model-free maps are therefore IDENTICAL for A and B (Delta = 0 by construction); a model-based map should score higher under A than under B.
  Reliance (behavioural check, no explainer involved) = P(predict target | non-target test series + artefact) - P(predict target | same series clean).
  Units are kept only if reliance(A) >= --min-reliance and reliance(B) <= --max-decoy-reliance.
  Artefacts: 'spike' (+3 SD plateau, easy for amplitude maps) and 'level' (+0.75 SD level shift, subtle); width --width-frac x L at a seeded fixed position.

SCORES (artefact window W, k = |W|): mass ratio = share of sum|S| inside W over W's share of the series (1 = chance); R-precision = precision of the top-k points by |S|.
HEADLINE = Delta = score(A) - score(B), paired over units, 95% bootstrap CI.

Usage:  python scripts/review_response/22_shortcut_detection.py --datasets GunPoint ArrowHead --seeds 1          # smoke test
        python scripts/review_response/22_shortcut_detection.py --datasets-per-cluster 10 --seeds 3 --output-dir outputs/review_response/22_shortcut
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
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from classes.design_space import Spec, explain_specs                     # noqa: E402

HYDRA_EXPLAINERS = {"ehydra_lin": Spec(), "ehydra_exact": Spec(weight="contrib", edge="renorm"), "unit_weights": Spec(weight="unit"),
                    "random_weights": Spec(weight="random"), "permuted_weights": Spec(weight="permuted")}
LABEL = {"ehydra_lin": "eHYDRA (linear)", "ehydra_exact": "eHYDRA-exact", "unit_weights": "Unit weights", "random_weights": "Random weights",
         "permuted_weights": "Permuted weights", "amplitude": "Amplitude |x-mean|", "roughness": "Roughness |dx|", "local_variance": "Local variance",
         "random_saliency": "Random saliency"}
ARTEFACT_AMP = {"spike": 3.0, "level": 0.75}


def score(S, win):
    absS = np.abs(S)
    k = int(win.sum())
    top = np.argsort(-absS)[:k]
    return {"mass_ratio": float((absS[win].sum() / (absS.sum() + 1e-12)) / (k / len(S))), "rprec": float(win[top].mean())}


def model_free(X, seed):
    rng = np.random.default_rng(seed + 11)
    w = max(3, X.shape[1] // 20)
    c = X - X.mean(1, keepdims=True)
    return {"amplitude": np.abs(c), "roughness": uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=w, axis=1),
            "local_variance": np.maximum(uniform_filter1d(X ** 2, size=w, axis=1) - uniform_filter1d(X, size=w, axis=1) ** 2, 0),
            "random_saliency": rng.uniform(-1, 1, X.shape)}


def add_artefact(X, rows, start, width, amp):
    X = X.copy()
    for i in rows:
        X[i, start:start + width] += amp * (X[i].std() + 1e-8)
    return X


def load_split(ds):
    from utils.data_utils import load_dataset
    xtr, ytr, xte, yte, _ = load_dataset(ds)
    xtr = np.asarray(xtr).reshape(len(xtr), -1).astype(np.float32)
    xte = np.asarray(xte).reshape(len(xte), -1).astype(np.float32)
    classes = np.unique(np.concatenate([np.asarray(ytr), np.asarray(yte)]))
    m = {c: i for i, c in enumerate(classes)}
    return xtr, np.array([m[c] for c in np.asarray(ytr)]), xte, np.array([m[c] for c in np.asarray(yte)]), len(classes)


def fit(Xtr, ytr, seed, device):
    from classes.models.hydra_explainable import HydraModelExplainable
    model = HydraModelExplainable(input_dim=Xtr.shape[1], seed=seed, device=device)
    model.fit(Xtr, ytr)
    return model


def run_unit(ds, seed, artefact, args, device, data):
    xtr, ytr, xte, yte, ncls = data
    L = xtr.shape[1]
    rng = np.random.default_rng(seed)
    width = max(3, int(round(args.width_frac * L)))
    start = int(rng.integers(int(0.1 * L), int(0.9 * L) - width))
    amp = ARTEFACT_AMP[artefact]
    target = 0
    win = np.zeros(L, bool)
    win[start:start + width] = True
    # training sets
    tr_A = add_artefact(xtr, np.where(ytr == target)[0], start, width, amp)
    half = rng.permutation(len(xtr))[: len(xtr) // 2]
    tr_B = add_artefact(xtr, half, start, width, amp)
    # test inputs
    non_t = np.where(yte != target)[0]
    tgt = np.where(yte == target)[0]
    if len(non_t) < 5 or len(tgt) < 5:
        return None
    te_art_non = add_artefact(xte, non_t, start, width, amp)
    te_art_tgt = add_artefact(xte, tgt, start, width, amp)
    out = {}
    models = {"A": fit(tr_A, ytr, seed, device), "B": fit(tr_B, ytr, seed, device)}
    preds = {}
    for k, m in models.items():
        p_clean = m.predict(xte[non_t]); p_art = m.predict(te_art_non[non_t])
        out[f"reliance_{k}"] = float((p_art == target).mean() - (p_clean == target).mean())
        out[f"acc_{k}"] = float((m.predict(xte) == yte).mean())
        preds[k] = m.predict(te_art_tgt[tgt])
    keep = tgt[(preds["A"] == target) & (preds["B"] == target)]
    if len(keep) < 5:
        return None
    keep = keep[: args.n_eval]
    Xe = te_art_tgt[keep]
    rows = []
    for k, m in models.items():
        specs = list(HYDRA_EXPLAINERS.values())
        maps = explain_specs(m, Xe, specs, seed=seed)
        for name, sp in HYDRA_EXPLAINERS.items():
            sc = [score(maps[sp][i], win) for i in range(len(Xe))]
            rows.append({"explainer": name, "condition": k, "mass_ratio": np.mean([s["mass_ratio"] for s in sc]), "rprec": np.mean([s["rprec"] for s in sc])})
    mf = model_free(Xe, seed)
    for name, mp in mf.items():
        sc = [score(mp[i], win) for i in range(len(Xe))]
        for k in ("A", "B"):
            rows.append({"explainer": name, "condition": k, "mass_ratio": np.mean([s["mass_ratio"] for s in sc]), "rprec": np.mean([s["rprec"] for s in sc])})
    meta = dict(unit=ds, seed=seed, artefact=artefact, n_explained=len(keep), width=width, **out)
    return [dict(meta, **r) for r in rows]


def summarise(df, args, out):
    ok = df[(df.reliance_A >= args.min_reliance) & (df.reliance_B <= args.max_decoy_reliance)]
    txt = [f"units kept (reliance(A) >= {args.min_reliance}, reliance(B) <= {args.max_decoy_reliance}): "
           f"{ok.groupby('artefact').apply(lambda g: g[['unit', 'seed']].drop_duplicates().shape[0]).to_dict()} of "
           f"{df.groupby('artefact').apply(lambda g: g[['unit', 'seed']].drop_duplicates().shape[0]).to_dict()}"]
    res = []
    for art, g in ok.groupby("artefact"):
        for name, h in g.groupby("explainer"):
            a = h[h.condition == "A"].set_index(["unit", "seed"]); b = h[h.condition == "B"].set_index(["unit", "seed"])
            idx = a.index.intersection(b.index)
            d_m = (a.loc[idx, "mass_ratio"] - b.loc[idx, "mass_ratio"]).values
            d_r = (a.loc[idx, "rprec"] - b.loc[idx, "rprec"]).values
            lo, hi = C.bootstrap_ci(d_m)[1:3] if len(d_m) > 1 else (np.nan, np.nan)
            res.append({"artefact": art, "explainer": LABEL[name], "mass_A": a.loc[idx, "mass_ratio"].mean(), "mass_B": b.loc[idx, "mass_ratio"].mean(),
                        "delta_mass": d_m.mean(), "ci_lo": lo, "ci_hi": hi, "rprec_A": a.loc[idx, "rprec"].mean(), "rprec_B": b.loc[idx, "rprec"].mean(),
                        "delta_rprec": d_r.mean(), "n_units": len(idx)})
    R = pd.DataFrame(res)
    R.to_csv(out / "summary.csv", index=False)
    txt.append(R.round(3).to_string(index=False))
    s = "\n".join(txt)
    C.save_text(out / "report.txt", s)
    print(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap, "outputs/review_response/22_shortcut")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=600)
    ap.add_argument("--artefacts", nargs="+", default=["spike", "level"], choices=list(ARTEFACT_AMP))
    ap.add_argument("--width-frac", type=float, default=0.05)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--min-reliance", type=float, default=0.10)
    ap.add_argument("--max-decoy-reliance", type=float, default=0.05)
    ap.add_argument("--min-length", type=int, default=100)
    args = ap.parse_args()
    C.configure_numerics(args.tf32)
    device = C.get_device(args)
    out = C.out_dir(args)
    C.banner(f"22 shortcut detection | device {device}")
    csv = out / "units.csv"
    df = pd.read_csv(csv) if csv.exists() and not args.force else pd.DataFrame()
    rows = df.to_dict("records") if len(df) else []
    done = set(zip(df.unit, df.seed, df.artefact)) if len(df) else set()
    for ds in C.resolve_datasets(args):
        try:
            data = load_split(ds)
        except Exception as e:                                                # noqa: BLE001
            print(f"  {ds}: skipped ({e})"); continue
        if data[0].shape[1] < args.min_length or data[4] < 2:
            continue
        for s in range(args.seeds):
            for art in args.artefacts:
                seed = args.seed_offset + s
                if (ds, seed, art) in done:
                    continue
                t0 = time.time()
                try:
                    r = run_unit(ds, seed, art, args, device, data)
                except Exception as e:                                        # noqa: BLE001
                    print(f"  {ds} seed {seed} {art}: failed ({type(e).__name__}: {e})"); continue
                if r is None:
                    print(f"  {ds} seed {seed} {art}: too few explainable series"); continue
                rows += r
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(f"  {ds} seed {seed} {art}: reliance A {r[0]['reliance_A']:+.2f} / B {r[0]['reliance_B']:+.2f} ({time.time() - t0:.0f}s)")
    if rows:
        summarise(pd.DataFrame(rows), args, out)
    print(f"all outputs in {out}")


if __name__ == "__main__":
    main()
