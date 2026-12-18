''' Batched versions of the repo's two evaluation routines.

    evaluate_masking_fast()  <->  utils.explainability.evaluate_masking_dataset()
    deletion_curves_fast()   <->  classes.captum_comparison.turbe_deletion_curve()

Both keep the original semantics: the same window selection (select_contiguous_window), the same perturbation operators,
the same order of random-number draws, the same bounded relative score drop and the same flip definition. What changes is that
every masked series of a dataset is scored in ONE batched pass instead of one model call each, which is what makes
"10 explainers x 128 datasets x several seeds" feasible. 00_selftest.py verifies the equivalence on your data.
'''
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from utils.explainability import bounded_relative_score_drop, saliency_to_importance, select_contiguous_window
from utils.perturbation import get_perturbation

from classes.fast_projection import _chunk_size, _ridge_arrays


class GenericScorer:
    ''' Batched decision scores / predictions for ANY model that can supply a batched decision function and its class labels.
        This is the interface evaluate_masking_fast() and deletion_curves_fast() need (MiniRocketLite uses it directly).
    '''
    def __init__(self, decision_fn, classes):
        self.decision_fn = decision_fn
        self._classes = np.asarray(classes)

    @property
    def classes(self):
        return self._classes

    def decision(self, X):
        return np.asarray(self.decision_fn(np.asarray(X, dtype=np.float32)), dtype=np.float64)

    def predict_from_decision(self, d):
        if d.ndim == 1:
            return self.classes[(d > 0).astype(int)]
        return self.classes[d.argmax(1)]

    def predict(self, X):
        return self.predict_from_decision(self.decision(X))

    def class_scores(self, X, pred_labels):
        ''' Decision score of the class given by pred_labels (label values), as utils.explainability.predicted_class_score. '''
        d = self.decision(X)
        pred_labels = np.asarray(pred_labels)
        if d.ndim == 1:
            return np.where(pred_labels == 1, d, -d)
        cols = np.searchsorted(self.classes, pred_labels)
        return d[np.arange(len(d)), cols]


class FastScorer(GenericScorer):
    ''' Batched scorer for a fitted HydraModelExplainable. It reads the model's CURRENT classifier on every call, so a model whose
        .classifier was swapped (e.g. the shuffled-label control) is scored correctly.
    '''
    def __init__(self, model, max_elements=2.0e8):
        self.model = model
        self.max_elements = max_elements

    @property
    def classes(self):
        return np.asarray(self.model.classifier.classes_)

    @torch.no_grad()
    def decision(self, X):
        X = np.asarray(X, dtype=np.float32)
        m = self.model
        coef, icpt = _ridge_arrays(m, m.device)
        step = _chunk_size(m.transform, X.shape[1], self.max_elements)
        outs = []
        for s in range(0, len(X), step):
            xb = torch.from_numpy(X[s:s + step]).unsqueeze(1).to(m.device)
            z = m.scaler.transform(m.transform(xb))
            if coef.ndim == 1:
                d = z @ coef + icpt[0]
            elif coef.shape[0] == 1:
                d = z @ coef[0] + icpt[0]
            else:
                d = z @ coef.T + icpt
            outs.append(d.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(outs, 0)


def evaluate_masking_fast(model, X_test, y_test, importance_fn, fractions=(0.05, 0.10, 0.20), use_absolute=True, only_correct=True,
                          random_repeats=5, seed=42, max_samples=None, perturbation_name="global_mean", scorer=None):
    ''' Same output as utils.explainability.evaluate_masking_dataset(), but batched.

        importance_fn(X_candidates) -> (n, L) array of saliency values for the candidate series (absolute value is taken here
        when use_absolute=True, exactly as the original). Pass any explainer: eHYDRA, a baseline, a permuted-weight variant...
    '''
    scorer = scorer or FastScorer(model)
    rng = np.random.default_rng(seed)
    perturb = get_perturbation(perturbation_name)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test)

    base_dec = scorer.decision(X_test)
    base_preds = scorer.predict_from_decision(base_dec)
    base_acc = float(np.mean(base_preds == y_test))
    cand = np.arange(len(X_test))
    if only_correct:
        cand = cand[base_preds == y_test]
    if max_samples is not None:
        cand = cand[:max_samples]
    if len(cand) == 0:
        return pd.DataFrame(), pd.DataFrame(columns=["fraction", "mode", "perturbation", "n_samples", "mean_score_drop",
                                                     "mean_bounded_relative_score_drop", "flip_rate", "base_accuracy"])

    Xc = X_test[cand]
    pred_before = base_preds[cand].astype(int)
    score_before = scorer.class_scores(Xc, pred_before)
    saliency = np.asarray(importance_fn(Xc), dtype=np.float32)
    importance = np.stack([saliency_to_importance(s, use_absolute=use_absolute) for s in saliency])

    # Build every masked series in the SAME order the original draws random numbers: per sample -> per fraction -> (top, bottom, random x repeats)
    masked, meta = [], []
    for ci in range(len(cand)):
        x = Xc[ci]
        for frac in fractions:
            for mode in ("top", "bottom"):
                m = select_contiguous_window(importance[ci], frac, mode, rng)
                masked.append(perturb(x, m, rng=rng)); meta.append((ci, frac, mode, -1))
            for r in range(random_repeats):
                m = select_contiguous_window(importance[ci], frac, "random", rng)
                masked.append(perturb(x, m, rng=rng)); meta.append((ci, frac, "random", r))
    masked = np.stack(masked)
    dec_after = scorer.decision(masked)
    pred_after_all = scorer.predict_from_decision(dec_after)
    ci_arr = np.array([m[0] for m in meta])
    score_after_all = scorer.class_scores(masked, pred_before[ci_arr])

    rows, idx = [], 0
    for ci in range(len(cand)):
        i = int(cand[ci])
        for frac in fractions:
            for mode in ("top", "bottom"):
                sa = float(score_after_all[idx]); pa = int(pred_after_all[idx]); idx += 1
                rows.append({"sample_idx": i, "fraction": frac, "mode": mode, "perturbation": perturbation_name,
                             "true_label": int(y_test[i]), "base_pred": int(pred_before[ci]), "masked_pred": pa,
                             "score_before": float(score_before[ci]), "score_after": sa, "score_drop": float(score_before[ci] - sa),
                             "bounded_relative_score_drop": bounded_relative_score_drop(float(score_before[ci]), sa),
                             "flipped": int(pred_before[ci] != pa)})
            drops, bdrops, flips, preds = [], [], [], []
            for r in range(random_repeats):
                sa = float(score_after_all[idx]); pa = int(pred_after_all[idx]); idx += 1
                drops.append(float(score_before[ci] - sa)); bdrops.append(bounded_relative_score_drop(float(score_before[ci]), sa))
                flips.append(int(pred_before[ci] != pa)); preds.append(pa)
            rows.append({"sample_idx": i, "fraction": frac, "mode": "random", "perturbation": perturbation_name,
                         "true_label": int(y_test[i]), "base_pred": int(pred_before[ci]), "masked_pred": int(round(np.mean(preds))),
                         "score_before": float(score_before[ci]), "score_after": np.nan, "score_drop": float(np.mean(drops)),
                         "bounded_relative_score_drop": float(np.mean(bdrops)), "flipped": float(np.mean(flips))})
    sample_df = pd.DataFrame(rows)
    summary_df = (sample_df.groupby(["fraction", "mode", "perturbation"], as_index=False)
                  .agg(n_samples=("sample_idx", "count"), mean_score_drop=("score_drop", "mean"),
                       mean_bounded_relative_score_drop=("bounded_relative_score_drop", "mean"), flip_rate=("flipped", "mean")))
    summary_df["base_accuracy"] = base_acc
    return sample_df, summary_df


def deletion_curves_fast(scorer, X, pred_labels, importance, n_steps=20):
    ''' Turbe et al. deletion curves for many (series, importance) pairs at once; same maths as captum_comparison.turbe_deletion_curve.

        X (n, L), pred_labels (n,), importance (n, L) -> DataFrame with aucs_top, aucs_bottom, f1s and the normaliser `denom`
        (denom is returned so that degenerate samples, where masking everything barely changes the score, can be flagged).
    '''
    X = np.asarray(X, dtype=np.float32)
    importance = np.asarray(importance, dtype=np.float32)
    n, T = X.shape
    pred_labels = np.asarray(pred_labels).astype(int)
    fractions = np.linspace(0, 1, n_steps + 1)
    score_before = scorer.class_scores(X, pred_labels)
    fills = X.mean(1)
    all_masked = np.repeat(fills[:, None], T, axis=1).astype(np.float32)
    score_all = scorer.class_scores(all_masked, pred_labels)
    denom = np.abs(score_before - score_all) + 1e-8

    stack, owner = [], []
    for i in range(n):
        rank_top = np.argsort(importance[i])[::-1]
        rank_bot = np.argsort(importance[i])
        for frac in fractions:
            n_mask = int(round(frac * T))
            xt = X[i].copy(); xb = X[i].copy()
            if n_mask > 0:
                xt[rank_top[:n_mask]] = fills[i]; xb[rank_bot[:n_mask]] = fills[i]
            stack.append(xt); stack.append(xb); owner.append(i); owner.append(i)
    stack = np.stack(stack)
    owner = np.array(owner)
    s = scorer.class_scores(stack, pred_labels[owner])
    s = s.reshape(n, len(fractions), 2)
    rows = []
    for i in range(n):
        d_top = np.clip((score_before[i] - s[i, :, 0]) / denom[i], -1, 1)
        d_bot = np.clip((score_before[i] - s[i, :, 1]) / denom[i], -1, 1)
        a_top, a_bot = float(np.trapezoid(d_top, fractions)), float(np.trapezoid(d_bot, fractions))
        a, b = a_top, 1.0 - a_bot
        rows.append({"aucs_top": a_top, "aucs_bottom": a_bot, "f1s": (2 * a * b / (a + b)) if (a + b) > 0 else 0.0,
                     "denom": float(denom[i]), "score_before": float(score_before[i])})
    return pd.DataFrame(rows)
