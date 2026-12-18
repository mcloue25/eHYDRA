''' 25 -- Shortcut dose-response: does the explanation's focus on the artefact grow with how much the MODEL relies on it?

Place at <repo>/scripts/review_response/25_shortcut_dose_response.py   (imports helpers from 22_shortcut_detection.py in the same folder)

22 compares two extremes (artefact perfectly tied to the class vs independent of it). A reviewer can say the gap is a binary effect of two differently trained models.
Here the shortcut strength s in {0, 0.25, 0.5, 0.75, 1} is varied continuously: the artefact is added to a target-class training series with probability 0.5 + 0.5 s and to a
non-target series with probability 0.5 - 0.5 s (s = 0 is the decoy, s = 1 the full shortcut). Every model is explained on the SAME inputs (target-class test series with the artefact,
predicted as the target class by ALL models). Behavioural reliance is measured as in 22. Reported per explainer:
  * mean mass ratio and R-precision per strength
  * Spearman correlation, across all (unit, strength) points, between reliance and the mass ratio after removing each unit's mean (model-free maps must give 0 by construction, a model-based map clearly positive)
  * within-unit monotonicity: share of units whose mass ratio at s=1 exceeds s=0, and mean Spearman of mass vs s inside a unit

Usage:  python scripts/review_response/25_shortcut_dose_response.py --datasets GunPoint ArrowHead --seeds 1          # smoke test
        python scripts/review_response/25_shortcut_dose_response.py --datasets-per-cluster 10 --seeds 2 --output-dir outputs/review_response/25_dose
'''
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("shortcut22", HERE / "22_shortcut_detection.py")
S22 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S22)


def run_unit(ds, seed, artefact, strengths, args, device, data):
    xtr, ytr, xte, yte, ncls = data
    L = xtr.shape[1]
    rng = np.random.default_rng(seed)
    width = max(3, int(round(args.width_frac * L)))
    start = int(rng.integers(int(0.1 * L), int(0.9 * L) - width))
    amp = S22.ARTEFACT_AMP[artefact]
    target = 0
    win = np.zeros(L, bool); win[start:start + width] = True
    non_t, tgt = np.where(yte != target)[0], np.where(yte == target)[0]
    if len(non_t) < 5 or len(tgt) < 5:
        return None
    te_non = S22.add_artefact(xte, non_t, start, width, amp)
    te_tgt = S22.add_artefact(xte, tgt, start, width, amp)
    models, rel, preds = {}, {}, {}
    for s in strengths:
        r = np.random.default_rng(seed * 1000 + int(round(s * 100)))
        p_t, p_n = 0.5 + 0.5 * s, 0.5 - 0.5 * s
        has = np.where(((ytr == target) & (r.random(len(ytr)) < p_t)) | ((ytr != target) & (r.random(len(ytr)) < p_n)))[0]
        m = S22.fit(S22.add_artefact(xtr, has, start, width, amp), ytr, seed, device)
        models[s] = m
        rel[s] = float((m.predict(te_non[non_t]) == target).mean() - (m.predict(xte[non_t]) == target).mean())
        preds[s] = m.predict(te_tgt[tgt])
    ok = np.ones(len(tgt), bool)
    for s in strengths:
        ok &= preds[s] == target
    keep = tgt[ok]
    if len(keep) < 5:
        return None
    Xe = te_tgt[keep[: args.n_eval]]
    rows = []
    for s, m in models.items():
        maps = S22.explain_specs(m, Xe, list(S22.HYDRA_EXPLAINERS.values()), seed=seed)
        for name, sp in S22.HYDRA_EXPLAINERS.items():
            sc = [S22.score(maps[sp][i], win) for i in range(len(Xe))]
            rows.append({"unit": ds, "seed": seed, "artefact": artefact, "strength": s, "reliance": rel[s], "explainer": name,
                         "mass_ratio": np.mean([x["mass_ratio"] for x in sc]), "rprec": np.mean([x["rprec"] for x in sc]), "n_explained": len(Xe)})
    for name, mp in S22.model_free(Xe, seed).items():
        sc = [S22.score(mp[i], win) for i in range(len(Xe))]
        for s in strengths:
            rows.append({"unit": ds, "seed": seed, "artefact": artefact, "strength": s, "reliance": rel[s], "explainer": name,
                         "mass_ratio": np.mean([x["mass_ratio"] for x in sc]), "rprec": np.mean([x["rprec"] for x in sc]), "n_explained": len(Xe)})
    return rows


def summarise(df, out):
    res = []
    for (art, name), g in df.groupby(["artefact", "explainer"]):
        gg = g.copy(); k = ["unit", "seed"]
        for c in ("reliance", "mass_ratio"):
            gg[c] = gg[c] - gg.groupby(k)[c].transform("mean")                # remove unit differences: only the within-unit dose effect is left
        rho_all = spearmanr(gg.reliance, gg.mass_ratio).correlation if gg.mass_ratio.std() > 1e-12 and gg.reliance.std() > 1e-12 else 0.0
        per_unit, up = [], []
        for _, h in g.groupby(["unit", "seed"]):
            h = h.sort_values("strength")
            if h.mass_ratio.std() > 1e-12 and len(h) >= 3:
                per_unit.append(spearmanr(h.strength, h.mass_ratio).correlation)
            up.append(float(h.mass_ratio.iloc[-1] > h.mass_ratio.iloc[0]))
        row = {"artefact": art, "explainer": S22.LABEL[name], "n_units": g[["unit", "seed"]].drop_duplicates().shape[0], "rho_reliance_vs_mass_within_unit": rho_all,
               "mean_within_unit_rho": float(np.mean(per_unit)) if per_unit else 0.0, "share_units_s1_gt_s0": float(np.mean(up))}
        for s, hh in g.groupby("strength"):
            row[f"mass_s{s:g}"] = hh.mass_ratio.mean()
        res.append(row)
    R = pd.DataFrame(res)
    R.to_csv(out / "summary.csv", index=False)
    s = R.round(3).to_string(index=False)
    C.save_text(out / "report.txt", s)
    print(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(ap, "outputs/review_response/25_dose")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-offset", type=int, default=900)
    ap.add_argument("--artefacts", nargs="+", default=["spike", "level"], choices=list(S22.ARTEFACT_AMP))
    ap.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--width-frac", type=float, default=0.05)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--min-length", type=int, default=100)
    args = ap.parse_args()
    C.configure_numerics(args.tf32)
    device = C.get_device(args); out = C.out_dir(args)
    C.banner(f"25 shortcut dose-response | strengths {args.strengths} | device {device}")
    csv = out / "units.csv"
    df = pd.read_csv(csv) if csv.exists() and not args.force else pd.DataFrame()
    rows = df.to_dict("records") if len(df) else []
    done = set(zip(df.unit, df.seed, df.artefact)) if len(df) else set()
    for ds in C.resolve_datasets(args):
        try:
            data = S22.load_split(ds)
        except Exception as e:                                                # noqa: BLE001
            print(f"  {ds}: skipped ({e})"); continue
        if data[0].shape[1] < args.min_length or data[4] < 2:
            continue
        for s_ in range(args.seeds):
            for art in args.artefacts:
                seed = args.seed_offset + s_
                if (ds, seed, art) in done:
                    continue
                t0 = time.time()
                try:
                    r = run_unit(ds, seed, art, args.strengths, args, device, data)
                except Exception as e:                                        # noqa: BLE001
                    print(f"  {ds} seed {seed} {art}: failed ({type(e).__name__}: {e})"); continue
                if r is None:
                    print(f"  {ds} seed {seed} {art}: too few explainable series"); continue
                rows += r; pd.DataFrame(rows).to_csv(csv, index=False)
                rl = {x["strength"]: x["reliance"] for x in r}
                print(f"  {ds} seed {seed} {art}: reliance by strength " + " ".join(f"{k:g}:{v:+.2f}" for k, v in rl.items()) + f" ({time.time() - t0:.0f}s)")
    if rows:
        summarise(pd.DataFrame(rows), out)
    print(f"all outputs in {out}")


if __name__ == "__main__":
    main()
