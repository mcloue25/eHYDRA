''' 00_selftest.py -- RUN THIS FIRST.

Checks, on your machine and your data, that the tools every other review-response script relies on reproduce the repo's own code:

  1. classes.fast_projection.explain_batch   ==  UpdatedHydra.get_saliency_map (via model.explain)
  2. classes.fast_eval.FastScorer            ==  model.decision_function / model.predict
  3. classes.fast_eval.evaluate_masking_fast ==  utils.explainability.evaluate_masking_dataset
  4. classes.fast_eval.deletion_curves_fast  ==  classes.captum_comparison.turbe_deletion_curve
  5. the scaler/ridge decomposition the approximation analysis relies on:  decision = b + sum_j w_j * z'_j
  6. MiniRocketLite: exact additive decomposition of its decision score over time positions (used by 05_*)

Usage:   python scripts/review_response/00_selftest.py            (about 1-2 minutes)
         python scripts/review_response/00_selftest.py --datasets GunPoint Coffee
Exit code 0 only if every check passes.
'''
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROJECT_ROOT, banner, fit_hydra, get_device  # noqa: E402

import torch  # noqa: E402


def load_original_deletion_fn():
    ''' The repo's own deletion-curve function. classes/captum_comparison.py needs tsCaptum/MrSQM at import time, so if that import
        fails we pull the function's source out of the file and run it directly (it only needs numpy and one helper). '''
    try:
        from classes.captum_comparison import turbe_deletion_curve, get_predicted_class_score
        return turbe_deletion_curve, get_predicted_class_score
    except Exception:
        src = (PROJECT_ROOT / "classes/captum_comparison.py").read_text()
        fn = src[src.index("def turbe_deletion_curve"): src.index("@dataclass", src.index("def turbe_deletion_curve"))]
        ws = (PROJECT_ROOT / "classes/windowshap.py").read_text()
        i0 = ws.index("def get_predicted_class_score")
        m_end = re.search(r"\n\n\n|\ndef |\nclass ", ws[i0 + 10:])
        gp = ws[i0: i0 + 10 + (m_end.start() if m_end else len(ws))]
        ns = {"np": np, "HydraModelExplainable": object}
        exec(gp, ns); exec(fn, ns)
        return ns["turbe_deletion_curve"], ns["get_predicted_class_score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=["GunPoint", "PickupGestureWiimoteZ"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tf32", action="store_true", help="Leave TF32 convolutions ON (default: OFF, which is what the other scripts use).")
    args = ap.parse_args()
    device = get_device(args)
    if device.type == "cuda":
        import torch as _t
        print(f"[numerics] cuDNN {_t.backends.cudnn.version()} | allow_tf32 cudnn={_t.backends.cudnn.allow_tf32} matmul={_t.backends.cuda.matmul.allow_tf32}")

    from classes.fast_eval import FastScorer, deletion_curves_fast, evaluate_masking_fast
    from classes.fast_projection import explain_batch
    from utils.explainability import evaluate_masking_dataset
    turbe, get_pcs = load_original_deletion_fn()

    results = []
    def record(name, ok, detail):
        results.append((name, ok, detail)); print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    for ds in args.datasets:
        banner(f"self-test on {ds}   (device: {device})")
        model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
        n_eval = 6 if xte.shape[1] > 500 else 10

        # 1 projection
        # reference = the ORIGINAL per-series numpy loop (get_saliency_map_reference), independent of the batched code path
        def ref_explain(x):
            xb = np.asarray(x, dtype=np.float32)[None, :]
            pred = model.predict(xb)[0]
            ci = int(np.where(model.classifier.classes_ == pred)[0][0]) if len(model.classifier.classes_) > 2 else 0
            s_ = model.transform.get_saliency_map_reference(model._to_tensor(xb), model.classifier, model.scaler, class_index=ci)
            s_ = np.asarray(s_, dtype=np.float32)
            return s_[0] if s_.ndim == 2 else s_
        ref = np.stack([ref_explain(x) for x in xte[:n_eval]])
        new = explain_batch(model, xte[:n_eval])
        rel = np.abs(ref - new).max() / (np.abs(ref).max() + 1e-12)
        record(f"{ds}: batched projection == ORIGINAL loop (get_saliency_map_reference)", rel < 1e-3 and (ref.argmax(1) == new.argmax(1)).all(), f"relative max error {rel:.1e}")
        try:
            from classes.design_space import Spec, explain_specs
            ds_map = explain_specs(model, xte[:n_eval], [Spec()])[Spec()] * 9.0
            rel2 = np.abs(ref - ds_map).max() / (np.abs(ref).max() + 1e-12)
            record(f"{ds}: design_space Spec() x 9 == ORIGINAL loop", rel2 < 1e-3, f"relative max error {rel2:.1e}")
            sp = Spec(weight="contrib", edge="renorm")          # eHYDRA-exact, the headline form (tap-product spreading is NOT complete by construction)
            _, ex = explain_specs(model, xte[:n_eval], [sp], return_target=True)
            comp = np.abs(ex["total"][sp] - ex["target"]).max() / (np.abs(ex["target"]).max() + 1e-12)
            record(f"{ds}: exact-contribution map sums to (decision score - intercept)", comp < 1e-2, f"relative max error {comp:.1e}")
        except ImportError:
            print("  (classes/design_space.py not installed; design-space checks skipped)")

        # 2 scorer
        sc = FastScorer(model)
        d_ref, d_new = np.asarray(model.decision_function(xte)), sc.decision(xte)
        same_pred = float((model.predict(xte) == sc.predict(xte)).mean())
        tol = 1e-3 * max(1.0, float(np.abs(d_ref).max()))
        record(f"{ds}: FastScorer == decision_function / predict", np.abs(d_ref - d_new).max() < tol and same_pred > 0.99,
               f"max |decision diff| {np.abs(d_ref - d_new).max():.1e}, identical predictions {same_pred:.4f}")

        # 3 masking evaluation
        kw = dict(fractions=(0.05, 0.10, 0.20), random_repeats=3, seed=args.seed, max_samples=n_eval)
        ref_s, _ = evaluate_masking_dataset(model, xte, yte, **kw)
        new_s, _ = evaluate_masking_fast(model, xte, yte, importance_fn=lambda X: explain_batch(model, X), **kw)
        key = ["sample_idx", "fraction", "mode"]
        a, b = ref_s.sort_values(key).reset_index(drop=True), new_s.sort_values(key).reset_index(drop=True)
        ok = len(a) == len(b) and np.isclose(a["flipped"], b["flipped"]).mean() > 0.97 and np.abs(a["bounded_relative_score_drop"] - b["bounded_relative_score_drop"]).max() < 1e-2
        record(f"{ds}: batched masking evaluation == evaluate_masking_dataset", ok,
               f"{len(a)} rows, flipped equal {np.isclose(a['flipped'], b['flipped']).mean():.4f}, max |bounded drop diff| {np.abs(a['bounded_relative_score_drop'] - b['bounded_relative_score_drop']).max():.1e}")

        # 4 deletion curves
        idx = np.where(model.predict(xte) == yte)[0][:5]
        imp = np.abs(explain_batch(model, xte[idx])); pl = model.predict(xte[idx])
        nd = deletion_curves_fast(sc, xte[idx], pl, imp)
        rd = [turbe(model, xte[i], int(pl[j]), imp[j], float(get_pcs(model, xte[i][None], int(pl[j]))), 20) for j, i in enumerate(idx)]
        da = max(abs(nd["aucs_top"].iloc[j] - rd[j]["aucs_top"]) for j in range(len(idx)))
        db = max(abs(nd["f1s"].iloc[j] - rd[j]["f1s"]) for j in range(len(idx)))
        record(f"{ds}: batched deletion curves == turbe_deletion_curve", da < 1e-3 and db < 1e-3, f"max |AUCS diff| {da:.1e}, max |F1S diff| {db:.1e}")

        # 5 decomposition identity (validates how the approximation analysis reads the scaler)
        S, ex = explain_batch(model, xte[:n_eval], return_extra=True)
        z = torch.as_tensor(ex["z_raw"], device=device)
        sig, mu = model.scaler.sigma.to(device), model.scaler.mu.to(device)
        zp = ((z.clamp(0).sqrt() - mu) * (z.clamp(0).sqrt() != 0)) / sig
        coef = np.asarray(model.classifier.coef_); icpt = np.atleast_1d(model.classifier.intercept_)
        w = torch.as_tensor(coef if coef.ndim == 2 else coef[None, :], dtype=torch.float32, device=device)
        cidx = ex["class_idx"] if coef.ndim == 2 and coef.shape[0] > 1 else np.zeros(len(z), int)
        recon = (zp * w[cidx]).sum(1).cpu().numpy() + (icpt[cidx] if len(icpt) > 1 else icpt[0])
        scores = ex["scores"][np.arange(len(z)), cidx] if ex["scores"].ndim == 2 else ex["scores"]
        record(f"{ds}: decision == b + sum_j w_j z'_j", np.abs(recon - scores).max() < 1e-3, f"max error {np.abs(recon - scores).max():.1e}")

    # numerics diagnostic: is the repo's OWN decision function invariant to batch size on this machine?
    banner("numerics diagnostic: batch-size invariance of HYDRA's decision scores (repo code path, same fitted model)")
    model, (xtr, ytr, xte, yte) = fit_hydra(args.datasets[-1], args.seed, device)
    if device.type != "cuda":
        print("  (CPU run: convolutions are deterministic here, nothing to diagnose. Run on the GPU to see the effect.)")
    else:
        from classes.fast_eval import FastScorer
        X = xte[:min(60, len(xte))]
        def decisions(bs):
            sc = FastScorer(model); outs = []
            for s0 in range(0, len(X), bs):
                outs.append(sc.decision(X[s0:s0 + bs]))
            return np.concatenate(outs, 0)
        print(f"  dataset {args.datasets[-1]}, {len(X)} test series, decision scores recomputed with batch sizes 1 / 8 / 64 / all;")
        print("  columns: max |difference vs batch size 1| and % of predictions that CHANGE vs batch size 1\n")
        print(f"  {'TF32':6s} {'batch':>6s} {'max|d diff|':>12s} {'% preds changed':>16s}")
        for tf32 in (True, False):
            torch.backends.cudnn.allow_tf32 = tf32; torch.backends.cuda.matmul.allow_tf32 = tf32
            base = decisions(1); sc = FastScorer(model); pb = sc.predict_from_decision(base)
            for bs in (8, 64, len(X)):
                d = decisions(bs); pd_ = sc.predict_from_decision(d)
                print(f"  {'on' if tf32 else 'off':6s} {bs:6d} {np.abs(d - base).max():12.2e} {100 * float((pd_ != pb).mean()):15.1f}%")
        torch.backends.cudnn.allow_tf32 = args.tf32; torch.backends.cuda.matmul.allow_tf32 = args.tf32
        print("\n  If TF32=on shows large differences / changed predictions and TF32=off shows ~1e-6, then TF32 (via batch-size-dependent cuDNN")
        print("  algorithm choice) is why GPU HYDRA outputs depend on how series are batched. That also affects the repo's own results.")

    # 6 MiniRocketLite exactness
    banner("self-test: MiniRocketLite additive decomposition")
    try:
        from classes.minirocket_lite import MiniRocketLite, completeness_check
        from utils.data_utils import load_dataset
        xtr, ytr, xte, yte, _ = load_dataset(args.datasets[0])
        mr = MiniRocketLite(num_features=2000, seed=args.seed, device=device).fit(xtr, ytr)
        err = completeness_check(mr, xte[:8])
        record("MiniRocketLite: sum of per-position evidence == linear score", err < 1e-3, f"max relative error {err:.1e}")
    except ImportError as e:
        record("MiniRocketLite import", False, f"classes/minirocket_lite.py not found ({e})")

    banner("SUMMARY")
    bad = [r for r in results if not r[1]]
    print(f"{len(results) - len(bad)}/{len(results)} checks passed")
    for n, ok, d in bad:
        print(f"  FAILED: {n} -- {d}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
