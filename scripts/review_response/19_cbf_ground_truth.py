''' 19 -- Known ground truth on a standard benchmark: Cylinder-Bell-Funnel (CBF, Saito 1994), the process behind the UCR CBF dataset.

Place at <repo>/scripts/review_response/19_cbf_ground_truth.py   (needs classes/design_space.py, classes/models/hydra_explainable.py)

CBF is generated, so the event interval [a, b] that defines each class is KNOWN for every series (the UCR file does not store it, so we regenerate with
the published definition: length 128, a ~ U[16, 32], b - a ~ U[32, 96], eta, eps(t) ~ N(0, 1);
  cylinder  (6 + eta) * 1[a <= t <= b] + eps         bell  (6 + eta) * 1[a <= t <= b] * (t - a) / (b - a) + eps         funnel  (6 + eta) * 1[a <= t <= b] * (b - t) / (b - a) + eps).
Ground truth for a correctly classified series: Phi_t = 1[a <= t <= b] (class-supporting evidence lies inside the event; outside it is noise).

Scores (|S| = magnitude, S = signed saliency of the predicted class), per correctly classified test series:
  cosine           cosine similarity between S and Phi (sign and shape: positive evidence inside the event)
  rprec            precision of the top-k points by |S| with k = event length (R-precision; chance = event length / 128)
  mass_ratio       share of sum|S| inside the event divided by the event's share of the series (1 = chance)
Explainers: eHYDRA-lin, eHYDRA-exact, unit weights, random/permuted weights, two PRE-SPECIFIED hybrids (exact x unit, sign(exact) x unit), model-free (amplitude, roughness,
local variance, random saliency). Paired differences with bootstrap CIs, Wilcoxon, Holm over explainers.

Usage:  python scripts/review_response/19_cbf_ground_truth.py --quick
        python scripts/review_response/19_cbf_ground_truth.py --seeds 20 --output-dir outputs/review_response/19_cbf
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
from classes.design_space import Spec, explain_specs                     # noqa: E402

L = 128
SPECS = {"ehydra_lin": Spec(), "ehydra_exact": Spec(weight="contrib", edge="renorm"), "unit_weights": Spec(weight="unit"),
         "random_weights": Spec(weight="random"), "permuted_weights": Spec(weight="permuted")}
LABEL = {"ehydra_lin": "eHYDRA (linear)", "ehydra_exact": "eHYDRA-exact", "unit_weights": "Unit weights", "random_weights": "Random weights", "permuted_weights": "Permuted weights",
         "hybrid_prod": "Hybrid: exact x unit", "hybrid_sign": "Hybrid: sign(exact) x unit", "amplitude": "Amplitude |x-mean|", "roughness": "Roughness |dx|",
         "local_variance": "Local variance", "random_saliency": "Random saliency"}
HYBRIDS = {"hybrid_prod": lambda ex, un: ex * un, "hybrid_sign": lambda ex, un: np.sign(ex) * un}
METRICS = ["cosine", "rprec", "mass_ratio"]


def make_cbf(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    t = np.arange(1, L + 1)
    X = np.zeros((n, L), dtype=np.float32)
    A = np.zeros(n, dtype=int); B = np.zeros(n, dtype=int)
    for i in range(n):
        a = rng.integers(16, 33); b = a + rng.integers(32, 97)
        eta = rng.normal(); eps = rng.normal(size=L)
        ind = ((t >= a) & (t <= b)).astype(float)
        shape = [ind, ind * (t - a) / (b - a), ind * (b - t) / (b - a)][y[i]]
        X[i] = (6 + eta) * shape + eps
        A[i], B[i] = a, min(b, L)
    Phi = np.zeros((n, L), dtype=np.float32)
    for i in range(n):
        Phi[i, A[i] - 1:B[i]] = 1.0
    return X, y, Phi


def score(S, Phi):
    ev = Phi > 0
    k = int(ev.sum())
    absS = np.abs(S)
    top = np.argsort(-absS)[:k]
    cos = float(S @ Phi / (np.linalg.norm(S) * np.linalg.norm(Phi) + 1e-12))
    return {"cosine": cos, "rprec": float(ev[top].mean()),
            "mass_ratio": float((absS[ev].sum() / (absS.sum() + 1e-12)) / (k / len(S)))}


def model_free(X, seed):
    rng = np.random.default_rng(seed + 11)
    w = max(3, X.shape[1] // 20)
    c = X - X.mean(1, keepdims=True)
    return {"amplitude": np.abs(c), "roughness": uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=w, axis=1),
            "local_variance": np.maximum(uniform_filter1d(X ** 2, size=w, axis=1) - uniform_filter1d(X, size=w, axis=1) ** 2, 0),
            "random_saliency": rng.uniform(-1, 1, X.shape)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=700)
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--gate", type=float, default=0.90)
    ap.add_argument("--output-dir", default="outputs/review_response/19_cbf")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.seeds = 2
    device = C.get_device(args)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    C.banner(f"19 CBF ground truth | {args.seeds} seeds | device {device}")
    from classes.models.hydra_explainable import HydraModelExplainable
    rows = []
    for s in range(args.seeds):
        seed = args.seed_offset + s
        t0 = time.time()
        X, y, Phi = make_cbf(args.n_train + args.n_test, seed)
        Xtr, ytr, Xte, yte, Pte = X[:args.n_train], y[:args.n_train], X[args.n_train:], y[args.n_train:], Phi[args.n_train:]
        model = HydraModelExplainable(input_dim=L, seed=seed, device=device)
        model.fit(Xtr, ytr)
        pred = np.asarray(model.predict(Xte))
        acc = float(np.mean(pred == yte))
        ok = np.where(pred == yte)[0]
        if acc < args.gate or len(ok) < 10:
            print(f"  seed {seed}: acc {acc:.2f} below gate, skipped"); continue
        Xe, Pe = Xte[ok], Pte[ok]
        specs = list(SPECS.values())
        maps = explain_specs(model, Xe, specs, seed=seed)
        allm = {k: maps[sp] for k, sp in SPECS.items()}
        for k, fn in HYBRIDS.items():
            allm[k] = fn(allm["ehydra_exact"], allm["unit_weights"])
        allm.update(model_free(Xe, seed))
        for k, m in allm.items():
            per = pd.DataFrame([score(a, b) for a, b in zip(m, Pe)])
            rows.append(dict(seed=seed, acc=acc, n=len(ok), explainer=k, **{c: float(per[c].mean()) for c in METRICS}))
        print(f"  seed {seed}: acc {acc:.2f}  {len(ok)} series  {time.time() - t0:.1f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "units.csv", index=False)
    tab = df.groupby("explainer")[METRICS].mean().loc[[k for k in LABEL if k in set(df.explainer)]]
    tab.to_csv(out / "summary.csv")
    print(tab.round(3).to_string())
    res = []
    for base in ("ehydra_lin", "ehydra_exact"):
        b = df[df.explainer == base].set_index("seed")
        for e in [k for k in LABEL if k != base and k in set(df.explainer)]:
            v = df[df.explainer == e].set_index("seed"); idx = v.index.intersection(b.index)
            for m in METRICS:
                d = (v.loc[idx, m] - b.loc[idx, m]).values
                mu, lo, hi = C.bootstrap_ci(d)
                res.append({"base": base, "explainer": LABEL[e], "metric": m, "diff": mu, "ci_lo": lo, "ci_hi": hi, "p": C.wilcoxon_p(d), "n_units": len(idx)})
    r = pd.DataFrame(res)
    for base in r.base.unique():
        mk = r.base == base
        r.loc[mk, "p_holm"] = C.holm(r.loc[mk, "p"].values)
    r.to_csv(out / "paired.csv", index=False)
    with pd.option_context("display.width", 200):
        print(r[r.metric.isin(["cosine", "rprec"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
