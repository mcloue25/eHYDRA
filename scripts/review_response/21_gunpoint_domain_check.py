''' 21 -- Domain sanity check on a real dataset with understood structure: GunPoint (and any other dataset named with --datasets).

Place at <repo>/scripts/review_response/21_gunpoint_domain_check.py

GunPoint records the x-position of an actor's hand: the "Gun" class draws a replica gun from a holster and points it, the "Point" class points a finger. Both
share the same plateau (hand held at the target); the classes differ in the MOTION at the two ends of the gesture (draw and holster for Gun). So a map that has
found the discriminative evidence should put more of its mass on the motion segments than on the plateau.
Definition (fixed here, before looking at any map): per series, smooth |dx| with a window of L/20 points; "motion" = points above the series' 70th percentile of that
signal (30% of the series). mass_ratio = (share of sum|S| inside the motion mask) / 0.30; 1.0 = no preference for motion.
Scored for eHYDRA-lin, eHYDRA-exact, unit weights, random / permuted weights, and model-free amplitude, on correctly classified test series; paired bootstrap CIs over series.
This is a sanity check against domain knowledge, NOT a ground-truth validation: the motion mask is a proxy, and a map could favour motion for the wrong reason
(model-free roughness favours it by construction, and is reported for that reason).
Writes gunpoint_check.csv, gunpoint_check.png (mean series per class with mean |S| profile).

Usage:  python scripts/review_response/21_gunpoint_domain_check.py --device cpu --output-dir outputs/review_response/21_gunpoint
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                                       # noqa: E402
from classes.design_space import Spec, explain_specs                     # noqa: E402

SPECS = {"eHYDRA (linear)": Spec(), "eHYDRA-exact": Spec(weight="contrib", edge="renorm"), "Unit weights": Spec(weight="unit"),
         "Random weights": Spec(weight="random"), "Permuted weights": Spec(weight="permuted")}


def motion_mask(X):
    w = max(3, X.shape[1] // 20)
    m = uniform_filter1d(np.abs(np.diff(X, axis=1, prepend=X[:, :1])), size=w, axis=1)
    return m >= np.percentile(m, 70, axis=1, keepdims=True)


def mass_ratio(S, M):
    a = np.abs(S)
    return (a * M).sum(1) / (a.sum(1) + 1e-12) / M.mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=["GunPoint"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-series", type=int, default=100)
    ap.add_argument("--output-dir", default="outputs/review_response/21_gunpoint")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = C.get_device(args)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in args.datasets:
        model, (xtr, ytr, xte, yte) = C.fit_hydra(ds, args.seed, device)
        X = np.asarray(xte, dtype=np.float32).reshape(len(xte), -1)
        pred = np.asarray(model.predict(X)); ok = np.where(pred == yte)[0][:args.max_series]
        Xe, ye = X[ok], np.asarray(yte)[ok]
        M = motion_mask(Xe)
        maps = explain_specs(model, Xe, list(SPECS.values()), seed=args.seed)
        allm = {k: maps[sp] for k, sp in SPECS.items()}
        w = max(3, X.shape[1] // 20)
        allm["Amplitude |x-mean|"] = np.abs(Xe - Xe.mean(1, keepdims=True))
        allm["Roughness |dx| (motion by construction)"] = uniform_filter1d(np.abs(np.diff(Xe, axis=1, prepend=Xe[:, :1])), size=w, axis=1)
        allm["Random saliency"] = np.random.default_rng(args.seed).uniform(-1, 1, Xe.shape)
        base = mass_ratio(allm["eHYDRA-exact"], M)
        print(f"\n{ds}: {len(ok)} correctly classified series (acc {np.mean(pred == yte):.3f}); motion mask = 30% of the series")
        for k, m in allm.items():
            r = mass_ratio(m, M); mu, lo, hi = C.bootstrap_ci(r)
            d = r - base; dmu, dlo, dhi = C.bootstrap_ci(d)
            rows.append(dict(dataset=ds, explainer=k, n=len(ok), mass_ratio=mu, ci_lo=lo, ci_hi=hi, diff_vs_exact=dmu, d_lo=dlo, d_hi=dhi))
            print(f"  {k:42s} mass ratio {mu:.3f} [{lo:.3f}, {hi:.3f}]   vs eHYDRA-exact {dmu:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            classes = np.unique(ye)
            fig, axs = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 2.7), sharey=True)
            axs = np.atleast_1d(axs)
            S = np.abs(allm["eHYDRA-exact"])
            for ax, c in zip(axs, classes):
                k = ye == c
                mu_ = Xe[k].mean(0); sd = Xe[k].std(0)
                ax.fill_between(range(Xe.shape[1]), mu_ - sd, mu_ + sd, color="0.85", lw=0)
                ax.plot(mu_, color="0.2", lw=1.2)
                ax.fill_between(range(Xe.shape[1]), ax.get_ylim()[0], ax.get_ylim()[0] + (S[k].mean(0) / S[k].mean(0).max()) * (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.35, color="#4C72B0", alpha=0.6, lw=0,
                                label="mean |eHYDRA-exact|")
                ax.fill_between(range(Xe.shape[1]), ax.get_ylim()[1] - 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]), ax.get_ylim()[1], where=M[k].mean(0) > 0.5, color="#C44E52", alpha=0.6, lw=0,
                                label="motion (majority of series)")
                ax.set_title(f"{ds}, class {c}", fontsize=9); ax.set_xlabel("time step")
            axs[0].legend(fontsize=6.5, frameon=False, loc="lower left"); axs[0].set_ylabel("value")
            fig.tight_layout(); fig.savefig(out / f"{ds.lower()}_check.png", dpi=200)
        except Exception as e:                                            # noqa: BLE001
            print("plot skipped:", e)
    pd.DataFrame(rows).to_csv(out / "gunpoint_check.csv", index=False)
    print(f"\nall outputs in {out}")


if __name__ == "__main__":
    main()
