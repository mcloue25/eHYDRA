''' 13_verify_baselines.py -- independent checks on the naive-baseline result (script 01), because that result is surprising and rests on code I wrote.

THREE CHECKS
  A. REFERENCE-PATH EQUALITY. For every baseline saliency, the masking numbers from the batched fast path (classes/fast_eval.py, used by script 01)
     must equal the paper's ORIGINAL one-series-at-a-time code (utils/explainability.mask_from_cached + model.predict/decision_function) fed the same
     importance array and the same random seed. Max difference should be ~1e-6. If not, script 01's baselines cannot be trusted.
  B. DOES THE AMPLITUDE WIN SURVIVE A DIFFERENT PERTURBATION OPERATOR? The paper masks a window with the series mean. The window that maximises
     sum |x - mean| is, by construction, the window whose mean-replacement changes the input most, so amplitude is expected to look good under
     that operator whatever the model does. Re-score all explainers under local_mean, linear_interpolation, blur and gaussian_noise. If amplitude's
     lead disappears (or eHYDRA overtakes it) under the others, the earlier result was largely an operator artefact.
  C. DISTORTION. Mean L2 distance between x and the masked series for each explainer's top window, relative to a random window of the same length.
     If amplitude's ratio is far above eHYDRA's, the masking metric is rewarding input distortion, not model sensitivity.

Usage (repo root):
    python scripts/review_response/13_verify_baselines.py --quick                       # 4 datasets, a few minutes
    python scripts/review_response/13_verify_baselines.py --output-dir outputs/review_response/13_verify   # 38-dataset subset
'''
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_common_args, banner, fit_hydra, get_device, out_dir, resolve_datasets, save_text  # noqa: E402

OPS = ["global_mean", "local_mean", "linear_interpolation", "blur", "gaussian_noise"]
SHOW = ["ehydra", "unit_weights", "random_weights", "permuted_weights", "random", "amplitude", "roughness", "local_variance"]


def reference_rows(model, X, y, imp_fn, fractions, repeats, seed, max_samples, op):
    ''' The paper's original per-series loop (utils.explainability.evaluate_masking_dataset), with the importance injected. '''
    from utils.explainability import (mask_from_cached, predicted_class_score, saliency_to_importance)
    from utils.perturbation import get_perturbation
    rng = np.random.default_rng(seed)
    pf = get_perturbation(op)
    preds = model.predict(X)
    cand = np.where(preds == y)[0][:max_samples]
    imps = np.stack([saliency_to_importance(s) for s in np.asarray(imp_fn(X[cand]), dtype=np.float32)])
    rows = []
    for ci, i in enumerate(cand):
        x = X[i]; pb = int(preds[i])
        sb = predicted_class_score(model.decision_function(x[None, :]), pb)
        for frac in fractions:
            for mode in ("top", "bottom"):
                o = mask_from_cached(model, x, imps[ci], pb, sb, frac, mode, rng, pf)
                rows.append((int(i), frac, mode, o["bounded_relative_score_drop"], float(o["flipped"])))
            bd, fl = [], []
            for _ in range(repeats):
                o = mask_from_cached(model, x, imps[ci], pb, sb, frac, "random", rng, pf)
                bd.append(o["bounded_relative_score_drop"]); fl.append(o["flipped"])
            rows.append((int(i), frac, "random", float(np.mean(bd)), float(np.mean(fl))))
    return pd.DataFrame(rows, columns=["sample_idx", "fraction", "mode", "bounded_drop", "flip"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/13_verify", max_samples=20)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--ops", nargs="+", default=OPS)
    ap.add_argument("--ref-datasets", type=int, default=2, help="Datasets used for the (slow) reference-path check A.")
    args = ap.parse_args()
    device = get_device(args)
    od = out_dir(args)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    nb = importlib.import_module("01_naive_baselines")
    from classes.fast_eval import FastScorer, evaluate_masking_fast
    from classes.sanity_checks import refit_classifier_on_labels
    from utils.explainability import select_contiguous_window, saliency_to_importance
    from utils.perturbation import get_perturbation

    datasets = resolve_datasets(args)
    report = ["# Verification of the naive-baseline result", ""]
    ref_max = {}
    gaps, dist = [], []
    for k, ds in enumerate(datasets):
        print(f"[{k + 1}/{len(datasets)}] {ds}", flush=True)
        model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
        shuffled = refit_classifier_on_labels(model, xtr, np.random.default_rng(args.seed).permutation(np.asarray(ytr)))
        fns = nb.make_importance_fns(model, args.seed, shuffled)
        scorer = FastScorer(model)
        # ---------------------------------------------------------------- A
        if k < args.ref_datasets:
            for name in ["ehydra", "unit_weights", "random_weights", "permuted_weights", "amplitude", "roughness", "local_variance"]:
                cache = {}

                def fixed(Xc, _n=name):                                  # same importance array for both paths
                    if "v" not in cache:
                        cache["v"] = np.asarray(fns[_n](Xc), dtype=np.float32)
                    return cache["v"]
                ref = reference_rows(model, xte, yte, fixed, args.fractions, args.random_repeats, args.seed, args.max_samples_per_dataset, "global_mean")
                fast, _ = evaluate_masking_fast(model, xte, yte, importance_fn=fixed, fractions=tuple(args.fractions), random_repeats=args.random_repeats,
                                                seed=args.seed, max_samples=args.max_samples_per_dataset, scorer=scorer)
                m = ref.merge(fast[["sample_idx", "fraction", "mode", "bounded_relative_score_drop", "flipped"]], on=["sample_idx", "fraction", "mode"])
                d_drop = float(np.abs(m.bounded_drop - m.bounded_relative_score_drop).max()); d_flip = float(np.abs(m.flip - m.flipped).max())
                ref_max[(ds, name)] = (d_drop, d_flip, len(m))
                print(f"   A ref-vs-fast {name:16s} rows={len(m):4d} max|drop diff|={d_drop:.1e} max|flip diff|={d_flip:.2f}")
        # ---------------------------------------------------------------- B
        for op in args.ops:
            for name in SHOW:
                s, _ = evaluate_masking_fast(model, xte, yte, importance_fn=fns[name], fractions=(0.10,), random_repeats=args.random_repeats, seed=args.seed,
                                             max_samples=args.max_samples_per_dataset, perturbation_name=op, scorer=scorer)
                if s.empty:
                    continue
                g = s.groupby("mode").agg(flip=("flipped", "mean"), drop=("bounded_relative_score_drop", "mean"))
                gaps.append(dict(dataset=ds, op=op, explainer=name, gap_flip=g.loc["top", "flip"] - g.loc["random", "flip"],
                                 gap_drop=g.loc["top", "drop"] - g.loc["random", "drop"]))
        # ---------------------------------------------------------------- C
        preds = scorer.predict(xte); idx = np.where(preds == yte)[0][:args.max_samples_per_dataset]
        if len(idx):
            Xc = xte[idx]; rng = np.random.default_rng(args.seed); pf = get_perturbation("global_mean")
            for name in SHOW:
                imp = np.stack([saliency_to_importance(s) for s in np.asarray(fns[name](Xc), dtype=np.float32)])
                ratios = []
                for x, im in zip(Xc, imp):
                    mt = select_contiguous_window(im, 0.10, "top", rng)
                    d_top = np.linalg.norm(x - pf(x, mt))
                    d_r = np.mean([np.linalg.norm(x - pf(x, select_contiguous_window(im, 0.10, "random", rng))) for _ in range(10)])
                    ratios.append(d_top / (d_r + 1e-12))
                dist.append(dict(dataset=ds, explainer=name, distortion_ratio=float(np.mean(ratios))))

    banner("A. Fast path vs original code path")
    worst = max(ref_max.values(), key=lambda t: t[0])
    ok = worst[0] < 1e-4 and max(t[1] for t in ref_max.values()) == 0
    msg = f"worst bounded-drop difference {worst[0]:.1e}, worst flip difference {max(t[1] for t in ref_max.values()):.2f} over {sum(t[2] for t in ref_max.values())} rows -> {'PASS' if ok else 'FAIL: do not trust script 01'}"
    print(msg); report += ["## A. Reference-path equality", msg, ""]

    G = pd.DataFrame(gaps)
    banner("B. Top-minus-random gap at 10% masking, mean over datasets, by perturbation operator")
    for metric in ("gap_flip", "gap_drop"):
        t = G.groupby(["explainer", "op"])[metric].mean().unstack("op").reindex(SHOW)[args.ops]
        t["rank_of_ehydra_in_column"] = ""
        print(f"\n{metric}"); print(t.drop(columns="rank_of_ehydra_in_column").round(3).to_string())
        ranks = t.drop(columns="rank_of_ehydra_in_column").rank(ascending=False).loc["ehydra"]
        print("eHYDRA rank among", len(SHOW), "explainers per operator:", ", ".join(f"{o}={int(r)}" for o, r in ranks.items()))
        report += [f"## B. {metric}", "```", t.drop(columns='rank_of_ehydra_in_column').round(3).to_string(), "```", "eHYDRA rank: " + ", ".join(f"{o}={int(r)}" for o, r in ranks.items()), ""]
    G.to_csv(od / "perturbation_operator_gaps.csv", index=False)

    D = pd.DataFrame(dist)
    banner("C. Distortion of the top window relative to a random window (ratio of L2 distances; 1 = same as random)")
    dt = D.groupby("explainer").distortion_ratio.mean().reindex(SHOW)
    print(dt.round(3).to_string())
    report += ["## C. Distortion ratio (top window / random window)", "```", dt.round(3).to_string(), "```", ""]
    D.to_csv(od / "distortion_ratio.csv", index=False)
    interp = ("INTERPRETATION: if amplitude has the largest distortion ratio and its gap shrinks (or eHYDRA ranks higher) under local_mean / "
              "linear_interpolation / blur, the 'amplitude beats eHYDRA' result is mostly a property of mean-replacement masking, not evidence that eHYDRA "
              "is uninformative. If amplitude and unit weights stay on top under every operator, the masking protocol cannot distinguish eHYDRA from "
              "input structure and the paper must say so.")
    print("\n" + interp); report.append(interp)
    save_text(od / "verification_report.md", "\n".join(report))
    print(f"\nall outputs in {od}")


if __name__ == "__main__":
    main()
