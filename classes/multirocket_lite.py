''' MultiRocketLite: a compact torch re-implementation of the MultiRocket recipe, built to test whether eHYDRA's construction carries to pooled features that are
    NOT sums over positions.

    MultiRocket = MiniRocket's 84 fixed kernels applied to the series AND its first difference, four pooled features per (kernel, dilation, bias):
        PPV   proportion of positive values            (1/T) sum_u 1[c(u) > b]                       (a sum over positions)
        MPV   mean of positive values                  sum_{u: c(u)>b} (c(u) - b) / n_pos            (a ratio)
        MIPV  mean of the (normalised) indices of positives  sum_{u: c(u)>b} (u/T) / n_pos          (a ratio)
        LSPV  longest stretch of positives / T         (a single run)
    A scale-only standardiser and a ridge classifier make the score linear in the features:  score - intercept = sum_f (w_f / sigma_f) z_f.

    Reference-based decomposition (center=True subtracts the training mean mu_f from each feature; center=False uses mu_f = 0). Each feature's term w~_f (z_f - mu_f)
    is split EXACTLY over positions:
        PPV   position u gets   w~ (1[c(u)>b] - mu) / T
        MPV   positive u gets   w~ ((c(u) - b) - mu) / n_pos          (n_pos = 0: every position gets  -w~ mu / T)
        MIPV  positive u gets   w~ ((u/T) - mu) / n_pos               (same fallback)
        LSPV  u in the longest run gets  w~ (z - mu) / run_length    (no positive: every position gets  w~ (0 - mu) / T)
    Evidence at position u is divided by its number of valid taps and copied onto the 9 taps of its dilated receptive field (renorm), as in MiniRocketLite. For the
    difference branch a tap at difference index o is split equally between series positions o and o+1. The spread map is COMPLETE:
        sum_t S_t = score - intercept - sum_f w~_f mu_f.     completeness_check() verifies it (float32 round-off).

    Not bit-identical to aeon's MultiRocket (feature counts are split evenly; LSPV and MIPV are normalised by T; biases use the same golden-ratio quantile scheme).
    Describe it as "a MultiRocket-style model".
'''
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV

from classes.fast_eval import GenericScorer
from classes.minirocket_lite import _kernels, PHI


class MultiRocketLite:
    NP = 4                                                               # pooled features per bias: PPV, MPV, MIPV, LSPV

    def __init__(self, num_features=9996, max_dilations_per_kernel=32, seed=42, device=None, max_elements=3.0e7):
        self.num_features = num_features
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.seed = seed
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_elements = max_elements
        self.W = _kernels().to(self.device)
        self.is_fitted = False

    # ------------------------------------------------------------------------------------------------------- schedule
    def _build_schedule(self, L):
        Ld = L - 1
        max_exp = np.log2((Ld - 1) / 8.0)
        dil = np.unique(np.floor(2 ** np.linspace(0, max_exp, min(self.max_dilations_per_kernel, int(max_exp * 4) + 2))).astype(int))
        self.dilations = [int(d) for d in dil if d >= 1]
        per = max(1, self.num_features // (84 * 2 * self.NP))               # biases per (kernel, branch)
        base, rem = divmod(per, len(self.dilations))
        self.n_b = [max(1, base + (1 if i < rem else 0)) for i in range(len(self.dilations))]
        sizes = [84 * n * self.NP for n in self.n_b]
        self.blk = np.concatenate([[0], np.cumsum(sizes + sizes)]).astype(int)    # branch 0 blocks then branch 1 blocks
        self.F_total = int(self.blk[-1])
        self._ks = [{True: torch.tensor([k for k in range(84) if (di + k) % 2 == 0], device=self.device),
                     False: torch.tensor([k for k in range(84) if (di + k) % 2 == 1], device=self.device)} for di in range(len(self.dilations))]

    @staticmethod
    def _pad(d, padded):
        return 4 * d if padded else 0

    def _chunk(self, L):
        worst = 42 * max(self.n_b) * L * 3
        return int(max(1, min(1024, self.max_elements // worst)))

    def _block(self, branch, di):
        i = branch * len(self.dilations) + di
        return int(self.blk[i]), int(self.blk[i + 1])

    # ------------------------------------------------------------------------------------------------------ pooling
    @staticmethod
    def _pool(conv, bias):
        ''' conv (B,K,T), bias (1,K,nf,1) -> dict of per-feature values (B,K,nf) and the per-position quantities the explanation needs. '''
        c = conv.unsqueeze(2)                                             # (B,K,1,T)
        pos = c > bias                                                    # (B,K,nf,T)
        ind = pos.float()
        T = conv.shape[-1]
        npos = ind.sum(-1)                                                # (B,K,nf)
        idx = torch.arange(T, device=conv.device, dtype=torch.float32).view(1, 1, 1, T)
        safe = npos.clamp(min=1.0)
        ppv = npos / T
        mpv = (ind * (c - bias)).sum(-1) / safe
        mipv = (ind * idx / T).sum(-1) / safe
        # longest run of positives, vectorised: run length ending at u = u - (index of the last non-positive at or before u)
        ar = torch.arange(T, device=conv.device).view(1, 1, 1, T)
        last0 = torch.where(pos, torch.full_like(ar, -1).expand_as(pos), ar.expand_as(pos))
        last0 = torch.cummax(last0, dim=-1).values
        run = torch.where(pos, ar - last0, torch.zeros_like(last0))       # (B,K,nf,T) int
        best, end = run.max(-1)                                           # (B,K,nf)
        lspv = best.float() / T
        return dict(ppv=ppv, mpv=mpv, mipv=mipv, lspv=lspv, ind=ind, npos=npos, best=best, end=end, c=c, idx=idx, ar=ar)

    # ------------------------------------------------------------------------------------------------------ features
    @torch.no_grad()
    def _series(self, xb):
        ''' (B,1,L) -> list over branches of (B,1,L_b). '''
        return [xb, xb[:, :, 1:] - xb[:, :, :-1]]

    @torch.no_grad()
    def _features_t(self, xb):
        B = xb.shape[0]
        outs = []
        for br, xs in enumerate(self._series(xb)):
            for di, d in enumerate(self.dilations):
                nb = self.n_b[di]
                block = torch.zeros(B, 84, nb, self.NP, device=xb.device)
                for padded in (True, False):
                    ks = self._ks[di][padded]
                    conv = F.conv1d(xs, self.W[ks], dilation=d, padding=self._pad(d, padded))
                    bias = self.biases_[br][di][ks].view(1, len(ks), nb, 1)
                    P = self._pool(conv, bias)
                    block[:, ks] = torch.stack([P["ppv"], P["mpv"], P["mipv"], P["lspv"]], -1)
                outs.append(block.reshape(B, -1))
        return torch.cat(outs, 1)

    @torch.no_grad()
    def _features_np(self, X):
        X = np.asarray(X, dtype=np.float32)
        step = self._chunk(X.shape[1])
        return np.concatenate([self._features_t(torch.from_numpy(X[s:s + step]).unsqueeze(1).to(self.device)).cpu().numpy() for s in range(0, len(X), step)], 0)

    # ---------------------------------------------------------------------------------------------------------- fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        N, L = X.shape
        if L < 24:
            raise ValueError("series too short for MultiRocket-style kernels")
        self.length_ = L
        self._build_schedule(L)
        gen = torch.Generator().manual_seed(int(self.seed))
        Xc = torch.from_numpy(X).unsqueeze(1)
        self.biases_ = [[], []]
        for br in range(2):
            counter = 0
            for di, d in enumerate(self.dilations):
                nb = self.n_b[di]
                Bm = torch.empty(84, nb)
                for k in range(84):
                    ex = int(torch.randint(0, N, (1,), generator=gen))
                    xs = Xc[ex:ex + 1] if br == 0 else Xc[ex:ex + 1, :, 1:] - Xc[ex:ex + 1, :, :-1]
                    c = F.conv1d(xs, self.W.cpu()[k:k + 1], dilation=d, padding=self._pad(d, (di + k) % 2 == 0))[0, 0]
                    q = ((torch.arange(nb, dtype=torch.float64) + 1 + counter) * PHI) % 1.0
                    Bm[k] = torch.quantile(c.double(), q).float()
                    counter += nb
                self.biases_[br].append(Bm.to(self.device))
        Z = self._features_np(X)
        sigma = Z.std(0)
        sigma[sigma < 1e-8] = 1.0
        self.sigma_ = sigma.astype(np.float32)
        self.mu_ = Z.mean(0).astype(np.float32)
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

    # ----------------------------------------------------------------------------------------------------- explanation
    @torch.no_grad()
    def explain_batch(self, X, return_totals=False, center=True):
        X = np.asarray(X, dtype=np.float32)
        N, L = X.shape
        coef = np.asarray(self.clf_.coef_, dtype=np.float32)
        icpt = np.atleast_1d(self.clf_.intercept_).astype(np.float32)
        coef_t = torch.as_tensor(coef, device=self.device)
        sig = torch.as_tensor(self.sigma_, device=self.device)
        mu = torch.as_tensor(self.mu_, device=self.device) if center else torch.zeros(self.F_total, device=self.device)
        binary = coef_t.ndim == 1 or coef_t.shape[0] == 1
        step = self._chunk(L)
        S_all, tot_all, lin_all = [], [], []
        for s0 in range(0, N, step):
            xb = torch.from_numpy(X[s0:s0 + step]).unsqueeze(1).to(self.device)
            B = xb.shape[0]
            zs = self._features_t(xb) / sig
            if binary:
                wv = coef_t if coef_t.ndim == 1 else coef_t[0]
                w = wv.unsqueeze(0).expand(B, -1)
                scores = zs @ wv + float(icpt[0]); icpt_used = float(icpt[0])
                ref = float(wv @ (mu / sig))
            else:
                sc = zs @ coef_t.T + torch.as_tensor(icpt, device=self.device)
                cidx = sc.argmax(1); w = coef_t[cidx]; scores = sc.gather(1, cidx[:, None])[:, 0]
                icpt_used = torch.as_tensor(icpt, device=self.device)[cidx]
                ref = (w @ (mu / sig))
            we = w / sig                                                       # (B, F)
            S = torch.zeros(B, L, device=self.device)
            for br, xs in enumerate(self._series(xb)):
                Lb = xs.shape[-1]
                Sb = torch.zeros(B, Lb, device=self.device)
                for di, d in enumerate(self.dilations):
                    nb = self.n_b[di]
                    a, b_ = self._block(br, di)
                    wblk = we[:, a:b_].reshape(B, 84, nb, self.NP)
                    mblk = mu[a:b_].reshape(1, 84, nb, self.NP)
                    for padded in (True, False):
                        ks = self._ks[di][padded]
                        p = self._pad(d, padded)
                        conv = F.conv1d(xs, self.W[ks], dilation=d, padding=p)
                        T = conv.shape[-1]
                        bias = self.biases_[br][di][ks].view(1, len(ks), nb, 1)
                        P = self._pool(conv, bias)
                        wk, mk = wblk[:, ks], mblk[:, ks]                      # (B,K,nb,4), (1,K,nb,4)
                        ind, npos, safe = P["ind"], P["npos"], P["npos"].clamp(min=1.0).unsqueeze(-1)
                        none = (P["npos"] == 0).unsqueeze(-1)                  # (B,K,nb,1)
                        # PPV
                        ev = (ind - mk[..., 0:1]) * wk[..., 0:1] / T
                        # MPV, MIPV: positives share the term; no positive -> spread -mu over all T
                        mpv_t = ind * ((P["c"] - bias) - mk[..., 1:2]) / safe
                        mipv_t = ind * (P["idx"] / T - mk[..., 2:3]) / safe
                        ev = ev + torch.where(none, (-mk[..., 1:2]) / T, mpv_t) * wk[..., 1:2]
                        ev = ev + torch.where(none, (-mk[..., 2:3]) / T, mipv_t) * wk[..., 2:3]
                        # LSPV: longest run shares (z - mu); no positive -> spread -mu over all T
                        best = P["best"].unsqueeze(-1)
                        inrun = (P["ar"] > (P["end"].unsqueeze(-1) - best)) & (P["ar"] <= P["end"].unsqueeze(-1)) & (best > 0)
                        z_l = (best.float() / T)
                        lsp = torch.where(best > 0, inrun.float() * (z_l - mk[..., 3:4]) / best.clamp(min=1).float(), (-mk[..., 3:4]) / T)
                        ev = ev + lsp * wk[..., 3:4]
                        C = ev.sum((1, 2))                                      # (B,T)
                        t_idx = torch.arange(T, device=self.device)
                        nvalid = torch.zeros(T, device=self.device)
                        for m in range(9):
                            o = t_idx - p + m * d
                            nvalid += ((o >= 0) & (o < Lb)).float()
                        C = C / nvalid.clamp(min=1.0)
                        for m in range(9):
                            o = t_idx - p + m * d
                            v = (o >= 0) & (o < Lb)
                            if bool(v.any()):
                                Sb.index_add_(1, o[v], C[:, v])
                if br == 0:
                    S += Sb
                else:                                                           # difference index o <-> series positions o and o+1
                    S[:, :-1] += 0.5 * Sb
                    S[:, 1:] += 0.5 * Sb
            S_all.append(S.cpu().numpy()); tot_all.append(S.sum(1).cpu().numpy())
            lin = scores - icpt_used - ref
            lin_all.append(lin.cpu().numpy() if torch.is_tensor(lin) else np.asarray(lin))
        S_all = np.concatenate(S_all, 0)
        if return_totals:
            return S_all, np.concatenate(tot_all), np.concatenate(lin_all)
        return S_all


def completeness_check(model: MultiRocketLite, X, center=True):
    _, total, lin = model.explain_batch(X, return_totals=True, center=center)
    return float(np.max(np.abs(total - lin) / (np.abs(lin) + 1e-6)))
