''' RocketLite: a compact torch re-implementation of the ROCKET recipe (random kernels, PPV and MAX features, ridge), built to test whether eHYDRA's idea
    generalises to a feature type that is NOT a sum over positions.

    ROCKET features per kernel: PPV = (1/T) sum_u 1[c(u) > 0] (a sum over positions, as in MiniRocket) and MAX = max_u c(u) (a single winning position, like HYDRA's
    max competition but with one winner). With a scale-only standardiser and a ridge classifier the decision score is linear in the features, so
        score - intercept = sum_f (w_f / sigma_f) z_f.
    Reference-based (centred) decomposition: z_f -> z_f - mu_f (mu_f = training mean). Then
        PPV feature: position u receives (w_f/sigma_f) * (1[c(u) > 0] - mu_f) / T         (a sum over positions)
        MAX feature: the argmax position receives (w_f/sigma_f) * (max_u c(u) - mu_f)    (the single winner)
    Each position's evidence is divided by its number of valid taps and spread over the kernel's dilated receptive field (renorm), so the spread map is COMPLETE:
        sum_t S_t = score - intercept - sum_f w_f mu_f / sigma_f.      completeness_check() verifies it.

    Not bit-identical to the reference ROCKET (kernel lengths {7, 9, 11}; weights N(0,1) mean-centred; bias U(-1, 1); dilation 2^U(0, log2((L-1)/(len-1)));
    random padding; dilations are shared across kernels only through grouping). Describe it as "a ROCKET-style model".
'''
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV

from classes.fast_eval import GenericScorer


class RocketLite:
    def __init__(self, num_kernels=1000, seed=42, device=None, max_elements=6.0e7):
        self.num_kernels = num_kernels
        self.seed = seed
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_elements = max_elements
        self.is_fitted = False

    # ------------------------------------------------------------------------------------------------------ kernels
    def _build(self, L):
        rng = np.random.default_rng(self.seed)
        groups = {}
        for k in range(self.num_kernels):
            ln = int(rng.choice([7, 9, 11]))
            w = rng.normal(size=ln); w -= w.mean()
            b = float(rng.uniform(-1, 1))
            d = int(2 ** rng.uniform(0, np.log2(max(2.0, (L - 1) / (ln - 1)))))
            pad = ((ln - 1) * d) // 2 if rng.random() < 0.5 else 0
            groups.setdefault((ln, d, pad), []).append((w, b))
        self.groups_ = []
        for (ln, d, pad), items in groups.items():
            W = torch.tensor(np.stack([it[0] for it in items]), dtype=torch.float32).unsqueeze(1).to(self.device)
            B = torch.tensor([it[1] for it in items], dtype=torch.float32).to(self.device)
            self.groups_.append({"len": ln, "d": d, "pad": pad, "W": W, "b": B})
        self.n_kernels_ = sum(len(g["b"]) for g in self.groups_)

    def _chunk(self, L):
        worst = max(len(g["b"]) for g in self.groups_) * L
        return int(max(1, min(1024, self.max_elements // worst)))

    # ---------------------------------------------------------------------------------------------------- features
    @torch.no_grad()
    def _features_t(self, xb):
        ppv, mx = [], []
        for g in self.groups_:
            c = F.conv1d(xb, g["W"], dilation=g["d"], padding=g["pad"]) + g["b"].view(1, -1, 1)
            ppv.append((c > 0).float().mean(-1)); mx.append(c.max(-1).values)
        return torch.cat(ppv + mx, 1)

    @torch.no_grad()
    def _features_np(self, X):
        X = np.asarray(X, dtype=np.float32)
        step = self._chunk(X.shape[1])
        return np.concatenate([self._features_t(torch.from_numpy(X[s:s + step]).unsqueeze(1).to(self.device)).cpu().numpy() for s in range(0, len(X), step)], 0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[1] < 12:
            raise ValueError("series too short for ROCKET-style kernels")
        self.length_ = X.shape[1]
        self._build(self.length_)
        Z = self._features_np(X)
        sigma = Z.std(0); sigma[sigma < 1e-8] = 1.0
        self.sigma_ = sigma.astype(np.float32); self.mu_ = Z.mean(0).astype(np.float32)
        self.clf_ = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(Z / self.sigma_, np.asarray(y))
        self.classes_ = self.clf_.classes_
        self.is_fitted = True
        return self

    @torch.no_grad()
    def decision_function(self, X):
        return self.clf_.decision_function(self._features_np(X) / self.sigma_)

    def predict(self, X):
        return self.clf_.predict(self._features_np(X) / self.sigma_)

    def scorer(self):
        return GenericScorer(lambda X: np.asarray(self.decision_function(X), dtype=np.float64), self.classes_)

    # ------------------------------------------------------------------------------------------------------ explain
    @torch.no_grad()
    def explain_batch(self, X, return_totals=False, center=True):
        ''' Complete saliency map for the predicted class (binary: the single ridge direction). center=False uses z (no reference); the map then sums to score - intercept. '''
        X = np.asarray(X, dtype=np.float32)
        N, L = X.shape
        coef = np.asarray(self.clf_.coef_, dtype=np.float32)
        icpt = np.atleast_1d(self.clf_.intercept_).astype(np.float32)
        coef_t = torch.as_tensor(coef, device=self.device); sig = torch.as_tensor(self.sigma_, device=self.device); mu = torch.as_tensor(self.mu_, device=self.device)
        binary = coef_t.ndim == 1 or coef_t.shape[0] == 1
        K = self.n_kernels_
        step = self._chunk(L)
        S_all, tot_all, lin_all = [], [], []
        for s0 in range(0, N, step):
            xb = torch.from_numpy(X[s0:s0 + step]).unsqueeze(1).to(self.device)
            B = xb.shape[0]
            z = self._features_t(xb)
            zs = z / sig
            if binary:
                wv = coef_t if coef_t.ndim == 1 else coef_t[0]
                w = wv.unsqueeze(0).expand(B, -1)
                scores = zs @ wv + float(icpt[0]); icpt_used = float(icpt[0])
                ref = float(wv @ (mu / sig)) if center else 0.0
            else:
                sc = zs @ coef_t.T + torch.as_tensor(icpt, device=self.device)
                cidx = sc.argmax(1); w = coef_t[cidx]; scores = sc.gather(1, cidx[:, None])[:, 0]
                icpt_used = torch.as_tensor(icpt, device=self.device)[cidx]
                ref = (w @ (mu / sig)) if center else 0.0
            we = w / sig                                                     # (B, 2K): PPV block then MAX block
            S = torch.zeros(B, L, device=self.device)
            off = 0
            for g in self.groups_:
                G = len(g["b"]); ln, d, p = g["len"], g["d"], g["pad"]
                c = F.conv1d(xb, g["W"], dilation=d, padding=p) + g["b"].view(1, -1, 1)            # (B, G, T)
                T = c.shape[-1]
                w_ppv = we[:, off:off + G]; w_max = we[:, K + off:K + off + G]
                mu_ppv = mu[off:off + G] if center else torch.zeros(G, device=self.device)
                mu_max = mu[K + off:K + off + G] if center else torch.zeros(G, device=self.device)
                ev = ((c > 0).float() - mu_ppv.view(1, G, 1)) * w_ppv.unsqueeze(-1) / T            # PPV evidence per position
                am = c.argmax(-1)                                                                  # (B, G) winning position of the MAX feature
                mx = c.max(-1).values
                ev_max = torch.zeros_like(c)
                ev_max.scatter_(2, am.unsqueeze(-1), ((mx - mu_max.view(1, G)) * w_max).unsqueeze(-1))
                C = (ev + ev_max).sum(1)                                                           # (B, T)
                t_idx = torch.arange(T, device=self.device)
                nvalid = torch.zeros(T, device=self.device)
                for m in range(ln):
                    o = t_idx - p + m * d
                    nvalid += ((o >= 0) & (o < L)).float()
                C = C / nvalid.clamp(min=1.0)
                for m in range(ln):
                    o = t_idx - p + m * d
                    v = (o >= 0) & (o < L)
                    if bool(v.any()):
                        S.index_add_(1, o[v], C[:, v])
                off += G
            S_all.append(S.cpu().numpy()); tot_all.append(S.sum(1).cpu().numpy())
            lin = scores - icpt_used - ref
            lin_all.append((lin.cpu().numpy() if torch.is_tensor(lin) else np.asarray(lin)))
        S_all = np.concatenate(S_all, 0)
        if return_totals:
            return S_all, np.concatenate(tot_all), np.concatenate(lin_all)
        return S_all


def completeness_check(model: RocketLite, X, center=True):
    _, total, lin = model.explain_batch(X, return_totals=True, center=center)
    return float(np.max(np.abs(total - lin) / (np.abs(lin) + 1e-6)))
