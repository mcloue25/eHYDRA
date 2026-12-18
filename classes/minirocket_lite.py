''' MiniRocketLite: a compact torch re-implementation of the MiniRocket recipe, built to test whether eHYDRA's idea generalises.

THE IDEA UNDER TEST
    A ROCKET-family classifier is a linear model on features built from convolution kernels. If every feature is a SUM over time
    positions (HYDRA: counts / summed activations; MiniRocket: proportion of positions where the convolution exceeds a bias), the
    linear score splits into per-position evidence, which can be copied back onto the 9 taps of each kernel's dilated receptive
    field -- exactly what eHYDRA does.

    For MiniRocket this split is EXACT (no approximation): PPV_f = (1/T) * sum_u 1[c_f(u) > bias_f] is linear in per-position
    indicators and the scaler is affine, so   sum_u evidence(u) = decision_score - intercept   (completeness_check() verifies it).
    HYDRA's square-root and zero mask make its projection approximate; this model shows the family-level principle without that caveat.

WHAT IS AND IS NOT FAITHFUL TO aeon's MiniRocket
    Same: the 84 fixed kernels (length 9, weights -1 / 2), exponentially spaced dilations, biases taken from quantiles of the
    convolution output of one random training series per (dilation, kernel) using the golden-ratio quantile sequence, PPV features,
    alternating padding, a scale-only standardiser and RidgeClassifierCV(alphas=logspace(-3, 3, 10)).
    Different: feature counts per dilation are split evenly rather than by the original's duplicate-count rule, and everything runs
    in torch. Accuracy should be close to aeon's MiniRocketClassifier (05_second_model_minirocket.py --check-accuracy compares them),
    but it is not bit-identical and should be described as "a MiniRocket-style model", not as MiniRocket.
'''
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV

from classes.fast_eval import GenericScorer

PHI = 0.6180339887498949


def _kernels():
    idx = list(itertools.combinations(range(9), 3))               # 84 combinations of the three "2" positions
    W = -torch.ones(len(idx), 1, 9)
    for k, triple in enumerate(idx):
        W[k, 0, list(triple)] = 2.0
    return W


class MiniRocketLite:
    def __init__(self, num_features=9996, max_dilations_per_kernel=32, seed=42, device=None, max_elements=8.0e7):
        self.num_features = num_features
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.seed = seed
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_elements = max_elements
        self.W = _kernels().to(self.device)
        self.is_fitted = False

    # ------------------------------------------------------------------------------------------------------- schedule
    def _build_schedule(self, L):
        max_exp = np.log2((L - 1) / 8.0)
        dil = np.unique(np.floor(2 ** np.linspace(0, max_exp, min(self.max_dilations_per_kernel, int(max_exp * 4) + 2))).astype(int))
        dil = dil[dil >= 1]
        self.dilations = [int(d) for d in dil]
        per_kernel = max(1, self.num_features // 84)
        base, rem = divmod(per_kernel, len(self.dilations))
        self.n_f = [base + (1 if i < rem else 0) for i in range(len(self.dilations))]
        self.n_f = [max(1, n) for n in self.n_f]
        self.offsets = np.concatenate([[0], np.cumsum([84 * n for n in self.n_f])]).astype(int)
        self.F_total = int(self.offsets[-1])
        # which kernels are padded for each dilation: (dilation_index + kernel_index) even
        self._ks = [{True: torch.tensor([k for k in range(84) if (di + k) % 2 == 0], device=self.device),
                     False: torch.tensor([k for k in range(84) if (di + k) % 2 == 1], device=self.device)} for di in range(len(self.dilations))]

    def _pad(self, d, padded):
        return 4 * d if padded else 0

    def _chunk(self, L):
        worst = 42 * max(self.n_f) * L
        return int(max(1, min(2048, self.max_elements // worst)))

    # ---------------------------------------------------------------------------------------------------------- fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        N, L = X.shape
        if L < 9 + 8:
            raise ValueError("series too short for MiniRocket-style kernels")
        self.length_ = L
        self._build_schedule(L)
        gen = torch.Generator().manual_seed(int(self.seed))
        Xc = torch.from_numpy(X).unsqueeze(1)
        self.biases_ = []
        counter = 0
        for di, d in enumerate(self.dilations):
            nf = self.n_f[di]
            B = torch.empty(84, nf)
            for k in range(84):
                ex = int(torch.randint(0, N, (1,), generator=gen))
                pad = self._pad(d, (di + k) % 2 == 0)
                c = F.conv1d(Xc[ex:ex + 1], self.W.cpu()[k:k + 1], dilation=d, padding=pad)[0, 0]
                q = ((torch.arange(nf, dtype=torch.float64) + 1 + counter) * PHI) % 1.0
                B[k] = torch.quantile(c.double(), q).float()
                counter += nf
            self.biases_.append(B.to(self.device))
        Z = self._features_np(X)
        sigma = Z.std(0)
        sigma[sigma < 1e-8] = 1.0
        self.sigma_ = sigma.astype(np.float32)
        self.mu_ = Z.mean(0).astype(np.float32)
        self.clf_ = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(Z / self.sigma_, np.asarray(y))
        self.classes_ = self.clf_.classes_
        self.is_fitted = True
        return self

    # ------------------------------------------------------------------------------------------------------ features
    @torch.no_grad()
    def _ppv(self, xb):
        B = xb.shape[0]
        blocks = []
        for di, d in enumerate(self.dilations):
            nf = self.n_f[di]
            block = torch.zeros(B, 84, nf, device=xb.device)
            for padded in (True, False):
                ks = self._ks[di][padded]
                conv = F.conv1d(xb, self.W[ks], dilation=d, padding=self._pad(d, padded))              # (B, K, T)
                bias = self.biases_[di][ks].view(1, len(ks), nf, 1)
                block[:, ks, :] = (conv.unsqueeze(2) > bias).float().mean(-1)
            blocks.append(block.reshape(B, 84 * nf))
        return torch.cat(blocks, 1)

    @torch.no_grad()
    def _features_np(self, X):
        X = np.asarray(X, dtype=np.float32)
        step = self._chunk(X.shape[1])
        out = [self._ppv(torch.from_numpy(X[s:s + step]).unsqueeze(1).to(self.device)).cpu().numpy() for s in range(0, len(X), step)]
        return np.concatenate(out, 0)

    # --------------------------------------------------------------------------------------------------------- scoring
    @torch.no_grad()
    def decision_function(self, X):
        Z = self._features_np(X) / self.sigma_
        return self.clf_.decision_function(Z)

    def predict(self, X):
        return self.clf_.predict(self._features_np(X) / self.sigma_)

    def scorer(self):
        ''' Batched scorer in the interface classes.fast_eval expects. '''
        return GenericScorer(lambda X: np.asarray(self.decision_function(X), dtype=np.float64), self.classes_)

    # ----------------------------------------------------------------------------------------------------- explanation
    @torch.no_grad()
    def explain_batch(self, X, return_totals=False, center=False, renorm=True):
        ''' Saliency for the predicted class (binary: the single ridge direction, as eHYDRA does).

            For every dilation and every kernel/bias feature f: position u contributes (w_f / sigma_f) * 1[conv(u) > bias_f] / T to the score.
            That per-position evidence is spread over the 9 taps of its dilated receptive field that lie inside the series. With renorm=True (default) each position's
            evidence is divided by its number of valid taps first, so the SPREAD MAP is complete (sums to the score); renorm=False reproduces the earlier behaviour,
            in which the full evidence was copied to every tap and the spread map summed to roughly 6-13x the score (only the position-level evidence was complete).
            center=True subtracts each feature's training mean from its indicator (a reference-based decomposition of the score around the training-mean score,
            the analogue of eHYDRA's scaler, which already centres); the map then sums to (score - intercept - sum_f w_f mu_f / sigma_f).
            With return_totals=True also returns sum_u evidence(u) and the linear score minus intercept, which must be equal.
        '''
        X = np.asarray(X, dtype=np.float32)
        N, L = X.shape
        coef = np.asarray(self.clf_.coef_, dtype=np.float32)
        icpt = np.atleast_1d(self.clf_.intercept_).astype(np.float32)
        coef_t = torch.as_tensor(coef, device=self.device); sig_t = torch.as_tensor(self.sigma_, device=self.device)
        step = self._chunk(L)
        S_all, tot_all, lin_all = [], [], []
        for s0 in range(0, N, step):
            xb = torch.from_numpy(X[s0:s0 + step]).unsqueeze(1).to(self.device)
            B = xb.shape[0]
            z = self._ppv(xb)
            zs = z / sig_t
            if coef_t.ndim == 1 or coef_t.shape[0] == 1:
                w = (coef_t if coef_t.ndim == 1 else coef_t[0]).unsqueeze(0).expand(B, -1)
                scores = zs @ (coef_t if coef_t.ndim == 1 else coef_t[0]) + float(icpt[0])
            else:
                sc = zs @ coef_t.T + torch.as_tensor(icpt, device=self.device)
                cidx = sc.argmax(1)
                w = coef_t[cidx]
                scores = sc.gather(1, cidx[:, None])[:, 0]
            w_eff = w / sig_t
            mu_t = torch.as_tensor(self.mu_, device=self.device) if center else None
            ref = float((coef_t if coef_t.ndim == 1 else coef_t[0]) @ (mu_t / sig_t)) if (center and (coef_t.ndim == 1 or coef_t.shape[0] == 1)) else 0.0
            icpt_used = float(icpt[0]) if (coef_t.ndim == 1 or coef_t.shape[0] == 1) else torch.as_tensor(icpt, device=self.device)[cidx]
            S = torch.zeros(B, L, device=self.device)
            total = torch.zeros(B, device=self.device)
            for di, d in enumerate(self.dilations):
                nf = self.n_f[di]
                wblk = w_eff[:, self.offsets[di]:self.offsets[di + 1]].reshape(B, 84, nf)
                for padded in (True, False):
                    ks = self._ks[di][padded]
                    p = self._pad(d, padded)
                    conv = F.conv1d(xb, self.W[ks], dilation=d, padding=p)                              # (B, K, T)
                    T = conv.shape[-1]
                    bias = self.biases_[di][ks].view(1, len(ks), nf, 1)
                    ind = (conv.unsqueeze(2) > bias).float()                                            # (B, K, nf, T)
                    if center:
                        mblk = mu_t[self.offsets[di]:self.offsets[di + 1]].reshape(1, 84, nf, 1)
                        ind = ind - mblk[:, ks]
                    C = (ind * wblk[:, ks].unsqueeze(-1)).sum((1, 2)) / T                               # (B, T)
                    total += C.sum(1)
                    t_idx = torch.arange(T, device=self.device)
                    if renorm:
                        nvalid = torch.zeros(T, device=self.device)
                        for m in range(9):
                            o = t_idx - p + m * d
                            nvalid += ((o >= 0) & (o < L)).float()
                        C = C / nvalid.clamp(min=1.0)
                    for m in range(9):
                        orig = t_idx - p + m * d
                        valid = (orig >= 0) & (orig < L)
                        if bool(valid.any()):
                            S.index_add_(1, orig[valid], C[:, valid])
            S_all.append(S.cpu().numpy())
            tot_all.append(S.sum(1).cpu().numpy() if renorm else total.cpu().numpy())
            lin_all.append((scores - icpt_used - ref).cpu().numpy() if not isinstance(icpt_used, float) else (scores - icpt_used - ref).cpu().numpy())
        S_all = np.concatenate(S_all, 0)
        if return_totals:
            return S_all, np.concatenate(tot_all), np.concatenate(lin_all)
        return S_all


def completeness_check(model: MiniRocketLite, X, center=False, renorm=True):
    ''' Max relative error between sum_u evidence(u) and (decision score - intercept). Should be ~1e-6 (float32 round-off). '''
    _, total, lin = model.explain_batch(X, return_totals=True, center=center, renorm=renorm)
    return float(np.max(np.abs(total - lin) / (np.abs(lin) + 1e-6)))
