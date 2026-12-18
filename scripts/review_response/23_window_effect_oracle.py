''' 23 -- Exhaustive window-effect oracle: how well does each saliency map predict what masking EVERY window actually does to HYDRA's own decision score?

Place at <repo>/scripts/review_response/23_window_effect_oracle.py

WHAT IS EXHAUSTIVE HERE
  For a correctly classified test series x with predicted class c, HYDRA is cheap enough to evaluate EVERY window of width w = --width-frac x L:
  replace the window with a fill value and record drop_j = s_c(x) - s_c(x with window j masked) for all L - w + 1 windows (s_c = the ridge decision score of c).
  That exact profile is the model's own answer to "which windows matter" under that intervention. No explainer is involved and nothing is sampled.
  Two fills are used because the answer depends on the fill (the same background problem TSHAP exposes): the series mean, and linear interpolation across the window.

WHAT IS SCORED (per series, then averaged over series, then over units = (dataset, seed))
  rho_signed : Spearman correlation across windows between the map's signed window sum and drop_j.   (supports-c windows should have large positive drop)
  rho_abs    : Spearman correlation between the map's |S| window sum and |drop_j|.                    (sign-free: does the map find the windows that matter?)
  top1_pct   : percentile (0-1) that the window with the largest signed map sum has in the exhaustive drop ranking (1 = the model's most influential window).
  Explainers: eHYDRA (linear), eHYDRA-exact, unit weights, random weights, permuted weights, and model-free amplitude / roughness / local variance / random.

CAVEATS stated in the paper: the oracle is exact for the intervention, not for "where the evidence really came from"; HYDRA's score is not additive over positions, and the
result depends on the fill. Agreement with it is an additional faithfulness check, not ground truth.

Usage:  python scripts/review_response/23_window_effect_oracle.py --datasets GunPoint ArrowHead --seeds 1 --n-eval 8          # smoke test
        python scripts/review_response/23_window_effect_oracle.py --datasets-per-cluster 10 --seeds 2 --output-dir outputs/review_response/23_oracle
'''
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                       # noqa: E402

ROOT = C.PROJECT_ROOT
from classes.design_space import Spec, explain_specs                     # noqa: E402

HYDRA_EXPLAINERS = {"ehydra_lin": Spec(), "ehydra_exact": Spec(weight="contrib", edge="renorm"), "unit_weights": Spec(weight="unit"),
                    "random_weights": Spec(weight="random"), "permuted_weights": Spec(weight="permuted")}
LABEL = {"ehydra_lin": "eHYDRA (linear)", "ehydra_exact": "eHYDRA-exact", "unit_weights": "Unit weights", "random_weights": "Random weights",
         "permuted_weights": "Permuted weights", "amplitude": "Amplitude |x-mean|", "roughness": "Roughness |dx|", "local_variance": "Local variance",
         "random_saliency": "Random saliency"}


def model_free(X, seed):
    rng = np.random.default_rng(seed + 11)
    w = max(3, X.shape[1] // 20)
    c = X - X.mean(1, keepdims=True)
    return {"amplitude": np.abs(c), "roughness": uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=w, axis=1),
            "local_variance": np.maximum(uniform_filter1d(X ** 2, size=w, axis=1) - uniform_filter1d(X, size=w, axis=1) ** 2, 0),
            "random_saliency": rng.uniform(-1, 1, X.shape)}


def class_score(model, X, cls_label):
    d = np.asarray(model.decision_function(X))
    classes = list(model.classifier.classes_)
    if d.ndim == 1:                                    # binary ridge: one direction for classes_[1]
        return d if cls_label == classes[1] else -d
    return d[:, classes.index(cls_label)]


def window_variants(x, w, fill):
    L = len(x)
    n = L - w + 1
    V = np.tile(x, (n, 1))
    for j in range(n):
        if fill == "mean":
            V[j, j:j + w] = x.mean()
        else:                                          # linear interpolation across the window
            a = x[j - 1] if j > 0 else x[j + w]
            b = x[j + w] if j + w < L else x[j - 1 if j > 0 else 0]
            V[j, j:j + w] = np.linspace(a, b, w)
    return V


def window_sums(S, w):
    cs = np.concatenate([[0.0], np.cumsum(S)])
    return cs[w:] - cs[:-w]


def per_series(maps, drop, w):
    out = {}
    for name, S in maps.items():
        ws = window_sums(S, w); wa = window_sums(np.abs(S), w)
        rs = spearmanr(ws, drop).correlation if np.std(ws) > 0 else 0.0
        ra = spearmanr(wa, np.abs(drop)).correlation if np.std(wa) > 0 else 0.0
        rank = (drop < drop[int(np.argmax(ws))]).mean() if np.std(ws) > 0 else 0.5
        out[name] = (rs, ra, float(rank))
    return out


def load_split(ds):
    from utils.data_utils import load_dataset
    xtr, ytr, xte, yte, _ = load_dataset(ds)
    xtr = np.asarray(xtr).reshape(len(xtr), -1).astype(np.float32)
    xte = np.asarray(xte).reshape(len(xte), -1).astype(np.float32)
    return xtr, np.asarray(ytr), xte, np.asarray(yte)


def run_unit(ds, seed, args, device, data):
    from classes.models.hydra_explainable import HydraModelExplainable
    xtr, ytr, xte, yte = data
    model = HydraModelExplainable(input_dim=xtr.shape[1], seed=seed, device=device)
    model.fit(xtr, ytr)
    pred = model.predict(xte)
    ok = np.where(pred == yte)[0]
    if len(ok) < 3:
        return None
    rng = np.random.default_rng(seed)
    sel = rng.permutation(ok)[: args.n_eval]
    Xe, Pe = xte[sel], pred[sel]
    w = max(3, int(round(args.width_frac * xte.shape[1])))
    specs = list(HYDRA_EXPLAINERS.values())
    maps = explain_specs(model, Xe, specs, seed=seed)
    allmaps = {k: maps[sp] for k, sp in HYDRA_EXPLAINERS.items()}
    allmaps.update(model_free(Xe, seed))
    rows = []
    for fill in ("mean", "interp"):
        acc = {k: [] for k in allmaps}
        for i in range(len(Xe)):
            V = window_variants(Xe[i], w, fill)
            drop = class_score(model, Xe[i:i + 1], Pe[i])[0] - class_score(model, V, Pe[i])
            res = per_series({k: m[i] for k, m in allmaps.items()}, drop, w)
            for k, v in res.items():
                acc[k].append(v)
        for k, v in acc.items():
            a = np.array(v)
            rows.append({"unit": ds, "seed": seed, "fill": fill, "explainer": k, "rho_signed": a[:, 0].mean(), "rho_abs": a[:, 1].mean(), "top1_pct": a[:, 2].mean(),
                         "n_series": len(Xe), "width": w, "length": xte.shape[1]})
    return rows


def summarise(df, out):
    res = []
    for fill, g in df.groupby("fill"):
        base = g[g.explainer == "ehydra_lin"].set_index(["unit", "seed"])
        for name, h in g.groupby("explainer"):
            h = h.set_index(["unit", "seed"])
            r = {"fill": fill, "explainer": LABEL[name], "n_units": len(h)}
            for m in ("rho_signed", "rho_abs", "top1_pct"):
                mean, lo, hi = C.bootstrap_ci(h[m].values)
                r[m] = mean; r[m + "_lo"] = lo; r[m + "_hi"] = hi
            idx = h.index.intersection(base.index)
            d = (h.loc[idx, "rho_signed"] - base.loc[idx, "rho_signed"]).values
            if len(d) > 1:
                _, lo, hi = C.bootstrap_ci(d)
                r["rho_signed_diff_vs_lin"] = d.mean(); r["diff_lo"] = lo; r["diff_hi"] = hi
            res.append(r)
    R = pd.DataFrame(res)
    R.to_csv(out / "summary.csv", index=False)
    s = R[["fill", "explainer", "n_units", "rho_signed", "rho_signed_lo", "rho_signed_hi", "rho_abs", "top1_pct", "rho_signed_diff_vs_lin", "diff_lo", "diff_hi"]].round(3).to_string(index=False)
    C.save_text(out / "report.txt", s)
    print(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap, "outputs/review_response/23_oracle")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-offset", type=int, default=700)
    ap.add_argument("--n-eval", type=int, default=20, help="correctly classified test series per unit")
    ap.add_argument("--width-frac", type=float, default=0.10)
    ap.add_argument("--max-length", type=int, default=600, help="skip datasets longer than this (cost grows with the number of windows)")
    args = ap.parse_args()
    C.configure_numerics(args.tf32)
    device = C.get_device(args)
    out = C.out_dir(args)
    C.banner(f"23 window-effect oracle | device {device}")
    csv = out / "units.csv"
    df = pd.read_csv(csv) if csv.exists() and not args.force else pd.DataFrame()
    rows = df.to_dict("records") if len(df) else []
    done = set(zip(df.unit, df.seed)) if len(df) else set()
    for ds in C.resolve_datasets(args):
        try:
            data = load_split(ds)
        except Exception as e:                                                # noqa: BLE001
            print(f"  {ds}: skipped ({e})"); continue
        if data[0].shape[1] > args.max_length:
            print(f"  {ds}: skipped (length {data[0].shape[1]} > {args.max_length})"); continue
        for s in range(args.seeds):
            seed = args.seed_offset + s
            if (ds, seed) in done:
                continue
            t0 = time.time()
            try:
                r = run_unit(ds, seed, args, device, data)
            except Exception as e:                                            # noqa: BLE001
                print(f"  {ds} seed {seed}: failed ({type(e).__name__}: {e})"); continue
            if r is None:
                continue
            rows += r
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(f"  {ds} seed {seed}: done ({time.time() - t0:.0f}s)")
    if rows:
        summarise(pd.DataFrame(rows), out)
    print(f"all outputs in {out}")


if __name__ == "__main__":
    main()
