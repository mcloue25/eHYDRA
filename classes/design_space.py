''' Design space of the eHYDRA saliency projection: every choice the paper made by hand, as an explicit, testable axis.

PLACE AT  <repo>/classes/design_space.py

One Spec = one complete way of turning a fitted HYDRA model + one series into a saliency map. Spec() with all defaults is the
paper's eHYDRA (up to a global constant: receptive-field weights here sum to 1 per winning position instead of 9 x 1).

Per (dilation, branch) block HYDRA's features are, per group h and kernel k:
    max feature  z = sum over positions t where kernel k won the arg-max, of  max_v(t)  (only where max_v > 0)
    min feature  z = number of positions t where kernel k won the arg-min
and the classifier sees  z' = (sqrt(z) - mu) / sigma  (0 if z == 0).  So one winning position t carries a "unit" amount
m_t (= max_v(t) for max features, 1 for min features) of its feature, and a Spec decides
    (1) how much score to attribute per unit of that feature       -> `weight`
    (2) what a unit is for max and for min features                -> `max_act`, `zero_mask`, `feats`, `min_mode`
    (3) how a position's attribution is spread over its 9 taps     -> `spread`, `edge`
    (4) which blocks / classes / scales contribute                 -> `branch`, `dil`, `cls`
    (5) post-processing                                            -> `gross`, `post`

AXES (levels). The first level of every axis is the paper's choice.
    weight    ehydra | raw | abs | gradient | contrib | contrib_nomu | (controls: unit | random | permuted)
              ehydra        w/sigma                                    (the paper; linearises sqrt, ignores mu)
              raw           w                                          (ignores the scaler)
              abs           |w|/sigma                                  (sign-free)
              gradient      (w/sigma) / (2 sqrt z)                     (local derivative w.r.t. z)
              contrib       exact contribution of the feature  w * z'  split over its winning positions in proportion to m_t
              contrib_nomu  as contrib but without the -mu offset term: (w/sigma) sqrt z
              contrib_centred  reference-based: w * (z' - r) for ACTIVE features (z > 0), r = training mean of z' (pass ref=; see reference_means()).
                            Inactive features have no winning position, so their reference term cannot be located and is left out; the map then sums to
                            (score - intercept) - sum_active w_j r_j, which explain_specs returns as total_offset when return_target=True.
    max_act   raw | sqrt | unit        unit amount of a max-feature win: max_v, sqrt(max_v), or 1 (count)
    zero_mask True | False             only count max wins with max_v > 0 (as HYDRA's transform does) or all of them
    feats     both | max_only | min_only
    min_mode  count | neg_act | abs_act      unit amount of a min-feature win: 1, min_v (<=0 usually), or |min_v|
    spread    uniform | absw | tapprod | centre
              uniform   every one of the 9 taps gets the same share (paper)
              absw      taps share in proportion to |kernel weight| of the winning kernel
              tapprod   taps share in proportion to  kernel_weight[m] * x[tap m] / activation   (exact decomposition of the
                        activation into its 9 tap products; signed)
              centre    only the centre tap (m = 4) receives the attribution
    edge      drop | renorm            taps outside the series are dropped (paper) or the share is renormalised over valid taps
    branch    both | raw | diff        which input branch's features contribute
    dil       none | inv_d | inv_sqrt_d    scale a block's contribution by 1/d or 1/sqrt(d) (wide receptive fields are diluted)
    cls       pred | margin | absmean  explain the predicted class (paper), predicted - runner-up, or mean |w| over classes
    gross     False | True             sum |contribution| instead of signed contribution
    post      none | box5              none or 5-point moving average of the finished map

Note: `gradient` and `contrib_nomu` (with raw max activation and count min features) give the SAME map up to a constant factor 2,
because (w/sigma)/(2 sqrt z) per unit and (w/sigma) sqrt(z)/z per unit differ only by that factor; both are kept so the table shows it.

Completeness: spread weights sum to 1 per position, so for contrib + (uniform|absw|centre with edge=renorm, or tapprod),
feats=both, dil=none, cls=pred, gross=False, the map sums exactly to (decision score - intercept) of the explained class.
`explain_specs` returns that target so callers can verify it.
'''
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import itertools
import numpy as np
import torch
import torch.nn.functional as F

from classes.fast_projection import block_layout, _chunk_size, _ridge_arrays, scores_and_class_index, feature_weights as _fp_weights

AXES = {
    "weight":    ["ehydra", "raw", "abs", "gradient", "contrib", "contrib_nomu"],
    "max_act":   ["raw", "sqrt", "unit"],
    "zero_mask": [True, False],
    "feats":     ["both", "max_only", "min_only"],
    "min_mode":  ["count", "neg_act", "abs_act"],
    "spread":    ["uniform", "absw", "tapprod", "centre"],
    "edge":      ["drop", "renorm"],
    "branch":    ["both", "raw", "diff"],
    "dil":       ["none", "inv_d", "inv_sqrt_d"],
    "cls":       ["pred", "margin", "absmean"],
    "gross":     [False, True],
    "post":      ["none", "box5"],
}
CONTROL_WEIGHTS = ["unit", "random", "permuted"]
EXTRA_WEIGHTS = ["contrib_centred"]            # needs ref=; deliberately NOT an AXES level so the screening grids of script 16 are unchanged
_LINEAR = ("ehydra", "raw", "abs", "gradient", "unit", "random", "permuted")
_CONTRIB = ("contrib", "contrib_nomu", "contrib_centred")


@dataclass(frozen=True)
class Spec:
    weight: str = "ehydra"
    max_act: str = "raw"
    zero_mask: bool = True
    feats: str = "both"
    min_mode: str = "count"
    spread: str = "uniform"
    edge: str = "drop"
    branch: str = "both"
    dil: str = "none"
    cls: str = "pred"
    gross: bool = False
    post: str = "none"

    def name(self):
        base = Spec()
        diffs = [f"{k}={v}" for k, v in asdict(self).items() if v != getattr(base, k)]
        return "paper" if not diffs else "+".join(diffs)

    def validate(self):
        for k, v in asdict(self).items():
            ok = AXES[k] + (CONTROL_WEIGHTS + EXTRA_WEIGHTS if k == "weight" else [])
            if v not in ok:
                raise ValueError(f"{k}={v!r} not in {ok}")
        return self


def spec_from_name(name: str) -> Spec:
    if name == "paper":
        return Spec()
    kw = {}
    for part in name.split("+"):
        k, v = part.split("=")
        kw[k] = {"True": True, "False": False}.get(v, v)
    return Spec(**kw).validate()


def one_at_a_time(base: Spec | None = None, include_controls=True):
    ''' base + every single-axis change of base (the screening design). '''
    base = base or Spec()
    out = [base]
    for ax, levels in AXES.items():
        for lv in levels:
            if lv != getattr(base, ax):
                out.append(replace(base, **{ax: lv}))
    if include_controls:
        out += [replace(base, weight=w) for w in CONTROL_WEIGHTS]
    return out


def full_grid(levels_by_axis: dict):
    ''' Cartesian product over the given {axis: [levels]}; unspecified axes stay at the paper's value. '''
    keys = list(levels_by_axis)
    return [Spec(**dict(zip(keys, combo))).validate() for combo in itertools.product(*[levels_by_axis[k] for k in keys])]


# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def _class_weights(model, cidx, scores_full, cls, device):
    ''' (B, M) ridge weights of the class to explain. cls: pred | margin | absmean. Binary models have one direction. '''
    coef, _ = _ridge_arrays(model, device)
    B = cidx.shape[0]
    if coef.ndim == 1:
        return coef.unsqueeze(0).expand(B, -1)
    if coef.shape[0] == 1:
        return coef[0].unsqueeze(0).expand(B, -1)
    if cls == "pred":
        return coef[cidx]
    if cls == "absmean":
        return coef.abs().mean(0, keepdim=True).expand(B, -1)
    # margin: predicted minus best other class
    sc = scores_full.clone()
    sc[torch.arange(B), cidx] = -1e30
    runner = sc.argmax(1)
    return coef[cidx] - coef[runner]


@torch.no_grad()
def _feature_terms(model, z_raw, z_scaled, w_cls, spec, seed, ref=None):
    ''' Returns ("lin", a) with a (B, M) per-unit coefficients, or ("tot", T) with T (B, M) total feature contributions. '''
    sigma = model.scaler.sigma.to(z_raw.device)
    mu = model.scaler.mu.to(z_raw.device)
    pos = z_raw > 0
    wt = spec.weight
    if wt == "contrib_centred":
        if ref is None:
            raise ValueError("weight='contrib_centred' needs ref= (training mean of the scaled features; see reference_means)")
        r = ref.to(z_raw.device).unsqueeze(0)
        return "tot", torch.where(pos, w_cls * (z_scaled - r), torch.zeros_like(z_scaled))
    if wt in _CONTRIB:
        T = w_cls * z_scaled                                           # exact: zero for inactive features
        if wt == "contrib_nomu":
            T = T + torch.where(pos, w_cls / sigma * mu, torch.zeros_like(T))
        return "tot", T
    if wt == "ehydra":
        return "lin", w_cls / sigma
    if wt == "raw":
        return "lin", w_cls
    if wt == "abs":
        return "lin", (w_cls / sigma).abs()
    if wt == "gradient":
        sq = torch.where(pos, z_raw.clamp(min=0).sqrt(), torch.ones_like(z_raw))
        return "lin", torch.where(pos, (w_cls / sigma) * 0.5 / sq, torch.zeros_like(z_raw))
    if wt == "unit":
        return "lin", torch.ones_like(z_raw)
    # random / permuted use the repo's definitions (class index only matters for permuted -> pass pre-chosen weights)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    M = z_raw.shape[1]
    if wt == "random":
        noise = torch.randn(M, generator=g).to(z_raw.device)
        return "lin", (noise * (w_cls / sigma).std()).unsqueeze(0).expand(z_raw.shape[0], -1)
    perm = torch.randperm(M, generator=g).to(z_raw.device)
    return "lin", (w_cls / sigma)[:, perm]


def _tap_shares(spec, blk_W, win, v, Xp, d, T, h, k, valid):
    ''' Shares over the 9 taps for every (b, h, t) for the spreads that depend on the winning kernel (absw, tapprod): (B, h, T, 9).
        blk_W (h, k, 9) signed kernel weights; win (B, h, T) winning kernel; v (B, h, T) activation at the winner;
        Xp (B, 1, L + 2p) zero-padded series; valid (T, 9) bool of taps that fall inside the series.
    '''
    B = win.shape[0]
    dev = win.device
    hidx = torch.arange(h, device=dev)[None, :, None].expand(B, h, T)
    Wwin = blk_W[hidx, win]                                            # (B, h, T, 9) signed kernel of the winner
    vm = valid[None, None].to(Wwin.dtype)
    if spec.spread == "absw":
        a = Wwin.abs()
        if spec.edge == "renorm":
            a = a * vm
        sh = a / a.sum(-1, keepdim=True).clamp(min=1e-12)
        return sh if spec.edge == "renorm" else sh * vm
    # tapprod: tap products W[m] * x[tap m] sum to the activation; padded taps have x = 0 so they already carry nothing
    xt = torch.stack([Xp[:, 0, m * d: m * d + T] for m in range(9)], -1)          # (B, T, 9)
    u = Wwin * xt.unsqueeze(1)
    vs = torch.where(v.abs() > 1e-6, v, torch.ones_like(v)).unsqueeze(-1)
    return u / vs


@torch.no_grad()
def explain_specs(model, X, specs, seed=0, max_elements=2.0e8, return_target=False, ref=None):
    ''' Saliency of every spec for every series in X, sharing all convolutions between specs.

        X       (N, L) array
        returns {spec: (N, L) float32 array}; with return_target also {"target": (N,) decision score - intercept of the
        explained (predicted) class, "total": {spec: (N,) map sums}} to check completeness.
    '''
    X = np.asarray(X, dtype=np.float32)
    N, L = X.shape
    dev = model.device
    tr = model.transform
    h, k = tr.h, tr.k
    blocks, _ = block_layout(tr)
    coef, icpt = _ridge_arrays(model, dev)
    specs = [s.validate() for s in specs]
    step = _chunk_size(tr, L, max_elements)
    step = max(1, step // max(1, min(len(specs), 4)))                  # extra headroom: tap-share tensors are (B,h,T,9)
    out = {s: [] for s in specs}
    targets = []
    offsets = {s: [] for s in specs if s.weight == "contrib_centred"}
    for st in range(0, N, step):
        xb = torch.from_numpy(X[st:st + step]).unsqueeze(1).to(dev)
        B = xb.shape[0]
        z_raw = model.transform(xb)
        z_sc = model.scaler.transform(z_raw)
        scores, cidx = scores_and_class_index(model, z_sc)
        scores_full = scores if scores.ndim == 2 else scores.unsqueeze(1)
        if return_target:
            chosen = scores if scores.ndim == 1 else scores.gather(1, cidx[:, None])[:, 0]
            b0 = icpt[0] if coef.ndim == 1 or coef.shape[0] == 1 else icpt[cidx]
            targets.append((chosen - b0).detach().cpu().numpy())
        # per-spec feature terms (cache by (weight, cls))
        cache = {}
        terms = {}
        for s in specs:
            key = (s.weight, s.cls)
            if key not in cache:
                wc = _class_weights(model, cidx, scores_full, s.cls, dev)
                cache[key] = _feature_terms(model, z_raw, z_sc, wc, s, seed, ref)
                if s.weight == "contrib_centred":
                    cache[key + ("offset",)] = (wc * ref.to(dev).unsqueeze(0) * (z_raw > 0)).sum(1)
            terms[s] = cache[key]
            if s.weight == "contrib_centred":
                offsets[s].append(cache[key + ("offset",)].detach().cpu().numpy())
        S = {s: torch.zeros(B, L, device=dev) for s in specs}
        diff_x = torch.diff(xb) if tr.divisor > 1 else None
        for blk in blocks:
            d, p = blk["d"], blk["p"]
            if blk["fi"] == 0:
                Xin = xb
            else:
                Xin = diff_x
            Wblk = tr.W[blk["di"], blk["fi"]]                           # (h*k, 1, 9)
            Z = F.conv1d(Xin, Wblk, dilation=d, padding=p).view(B, h, k, -1)
            T = Z.shape[-1]
            max_v, max_i = Z.max(2)
            min_v, min_i = Z.min(2)
            Wr = Wblk.view(h, k, 9)
            Xp = F.pad(Xin, (p, p))
            t_idx = torch.arange(T, device=dev)
            orig = t_idx[:, None] - p + torch.arange(9, device=dev)[None, :] * d      # (T, 9)
            valid = (orig >= 0) & (orig < L)
            orig_c = orig.clamp(0, L - 1)
            sl_max = slice(blk["off_max"], blk["off_max"] + h * k)
            sl_min = slice(blk["off_min"], blk["off_min"] + h * k)
            for s in specs:
                if s.branch == "raw" and blk["fi"] != 0:
                    continue
                if s.branch == "diff" and blk["fi"] == 0:
                    continue
                kind, A = terms[s]
                pos_max = (max_v > 0) if s.zero_mask else torch.ones_like(max_v, dtype=torch.bool)
                mm = {"raw": max_v, "sqrt": max_v.clamp(min=0).sqrt(), "unit": torch.ones_like(max_v)}[s.max_act] * pos_max
                mn = {"count": torch.ones_like(min_v), "neg_act": min_v, "abs_act": min_v.abs()}[s.min_mode]
                contribs = []
                for tag, m_unit, idx, v, sl in (("max", mm, max_i, max_v, sl_max), ("min", mn, min_i, min_v, sl_min)):
                    if (tag == "max" and s.feats == "min_only") or (tag == "min" and s.feats == "max_only"):
                        continue
                    Ablk = A[:, sl].reshape(B, h, k)
                    # gather per-position coefficient of the winning kernel: Ablk (B,h,k) -> (B,h,T)
                    A_at = Ablk.gather(2, idx)
                    if kind == "lin":
                        c = A_at * m_unit
                    else:
                        D = torch.zeros(B, h, k, device=dev).scatter_add_(2, idx, m_unit)
                        D_at = D.gather(2, idx)
                        safe = torch.where(D_at.abs() > 1e-8, D_at, torch.ones_like(D_at))
                        c = torch.where(D_at.abs() > 1e-8, A_at * m_unit / safe, torch.zeros_like(m_unit))
                    if s.gross:
                        c = c.abs()
                    contribs.append((c, idx, v))
                if not contribs:
                    continue
                f = 1.0 if s.dil == "none" else (1.0 / d if s.dil == "inv_d" else d ** -0.5)
                if s.spread in ("uniform", "centre"):
                    # share is identical for every group -> sum over h first
                    c_tot = sum(c for c, _, _ in contribs).sum(1) * f                  # (B, T)
                    if s.spread == "centre":
                        w9 = torch.zeros(T, 9, device=dev); w9[:, 4] = 1.0
                    else:
                        w9 = torch.ones(T, 9, device=dev) / 9.0
                    w9 = w9 * valid.to(w9.dtype)
                    if s.edge == "renorm":
                        w9 = w9 / w9.sum(1, keepdim=True).clamp(min=1e-12)
                    for m in range(9):
                        S[s].index_add_(1, orig_c[:, m], c_tot * w9[:, m][None, :] * valid[:, m].to(c_tot.dtype)[None, :])
                else:
                    tot = torch.zeros(B, T, 9, device=dev)
                    for c, idx, v in contribs:
                        sh = _tap_shares(s, Wr, idx, v, Xp, d, T, h, k, valid)           # (B, h, T, 9)
                        tot = tot + (c.unsqueeze(-1) * sh).sum(1)
                    tot = tot * f
                    for m in range(9):
                        S[s].index_add_(1, orig_c[:, m], tot[:, :, m] * valid[:, m].to(tot.dtype)[None, :])
        for s in specs:
            m_ = S[s]
            if s.post == "box5":
                m_ = F.avg_pool1d(F.pad(m_.unsqueeze(1), (2, 2), mode="replicate"), 5, stride=1)[:, 0]
            out[s].append(m_.detach().cpu().numpy())
    res = {s: np.concatenate(v, 0) for s, v in out.items()}
    if return_target:
        tgt = np.concatenate(targets, 0)
        info = {"target": tgt, "total": {s: res[s].sum(1) for s in specs}}
        if offsets:
            info["offset"] = {s: np.concatenate(v, 0) for s, v in offsets.items()}
        return res, info
    return res


@torch.no_grad()
def reference_means(model, Xtrain, chunk=256):
    ''' Training mean of the scaled HYDRA features z' (masked zeros included): the reference r for weight='contrib_centred'. Returns a (M,) tensor. '''
    Xtrain = np.asarray(Xtrain, dtype=np.float32)
    dev = model.device
    tot, n = None, 0
    for st in range(0, len(Xtrain), chunk):
        xb = torch.from_numpy(Xtrain[st:st + chunk]).unsqueeze(1).to(dev)
        z = model.scaler.transform(model.transform(xb))
        tot = z.sum(0) if tot is None else tot + z.sum(0)
        n += z.shape[0]
    return (tot / n).detach()
