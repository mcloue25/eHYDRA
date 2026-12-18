''' Batched, exact re-implementation of eHYDRA's saliency projection.

WHY THIS FILE EXISTS
    UpdatedHydra.get_saliency_map() explains ONE series at a time. For every (dilation, branch) block it copies four tensors
    from GPU to CPU, then runs 18 np.add.at calls. np.add.at is very slow and the GPU<->CPU syncs stall the device, so the
    reported ~0.185 s per explanation is implementation overhead, not a property of the method.

    project_batch() does the same arithmetic for a whole batch of series on the device, with no Python loop over samples,
    no host transfers and no np.add.at (9 index_add_ calls per block instead). The result is identical to get_saliency_map()
    up to float32 round-off; classes/../scripts/review_response/00_selftest.py checks this on your data.

WHAT IT ALSO PROVIDES (used by the review-response scripts)
    * feature-weight modes: the paper's weights ("ehydra"), structure-only unit weights ("unit"), sign-free weights ("abs"),
      random and permuted weights, and two projections that account for HYDRA's square-root non-linearity ("contrib", "gradient")
    * "gross" importance: sum of |contributions| (no sign cancellation), used by the F1S~ diagnosis

Everything here is read-only with respect to the fitted model: nothing is refitted and no repo file is modified.
'''
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

WEIGHT_MODES = ("ehydra", "unit", "abs", "random", "permuted", "contrib", "gradient")
VARIANTS = ("combined", "max_only", "min_only", "min_activation_scaled")


def block_layout(transform):
    ''' Feature layout of HYDRA's forward(): for each dilation, for each branch (raw, diff): [max block, min block].
        Returns (blocks, n_features). Each block knows its dilation d, padding p and its offsets into the feature vector.
    '''
    h, k = transform.h, transform.k
    blocks, off = [], 0
    for di in range(transform.num_dilations):
        d = int(transform.dilations[di].item())
        p = int(transform.paddings[di].item())
        for fi in range(transform.divisor):
            blocks.append({"di": di, "fi": fi, "d": d, "p": p, "off_max": off, "off_min": off + h * k})
            off += 2 * h * k
    return blocks, off


def _chunk_size(transform, length, max_elements=2.0e8):
    ''' Series per chunk so that the largest convolution output (chunk x h*k x length) stays under max_elements floats. '''
    per_series = transform.h * transform.k * max(1, length)
    return int(max(1, min(4096, max_elements // per_series)))


def _ridge_arrays(model, device):
    clf = model.classifier
    coef = torch.as_tensor(np.asarray(clf.coef_), dtype=torch.float32, device=device)
    icpt = torch.as_tensor(np.atleast_1d(np.asarray(clf.intercept_)), dtype=torch.float32, device=device)
    return coef, icpt


@torch.no_grad()
def scores_and_class_index(model, z_scaled):
    ''' Decision scores on the device and the class index eHYDRA explains (mirrors HydraModelExplainable.explain):
        multiclass -> index of the predicted class; binary -> 0 (the single ridge direction).
    '''
    coef, icpt = _ridge_arrays(model, z_scaled.device)
    if coef.ndim == 1:                                    # binary: coef_ is (M,)
        scores = z_scaled @ coef + icpt[0]                # (B,)
        return scores, torch.zeros(z_scaled.shape[0], dtype=torch.long, device=z_scaled.device)
    if coef.shape[0] == 1:                                # binary stored as (1, M)
        scores = z_scaled @ coef[0] + icpt[0]
        return scores, torch.zeros(z_scaled.shape[0], dtype=torch.long, device=z_scaled.device)
    scores = z_scaled @ coef.T + icpt                     # (B, C)
    return scores, scores.argmax(1)


@torch.no_grad()
def feature_weights(model, z_raw, class_idx, mode="ehydra", seed=0):
    ''' Per-sample, per-feature weights (B, M) that multiply each winning activation / count during projection.

        ehydra    w / sigma                                  (the paper)
        unit      1                                          structure only: where HYDRA kernels fire, no learned weights
        abs       |w| / sigma                                sign-free
        random    N(0, std(w/sigma)^2), fixed per call       untrained-classifier control
        permuted  permute w over features, then / sigma      the repo's "permuted weights" control
        contrib   (w/sigma) * (sqrt(z) - mu) / z             exact per-feature contribution of the real model, spread over wins
        gradient  (w/sigma) / (2 sqrt(z))                    local derivative of the real model w.r.t. the raw count z
    '''
    if mode not in WEIGHT_MODES:
        raise ValueError(f"unknown weight mode {mode!r}; choose from {WEIGHT_MODES}")
    device = z_raw.device
    B, M = z_raw.shape
    coef, _ = _ridge_arrays(model, device)
    if coef.ndim == 1:
        w = coef.unsqueeze(0).expand(B, -1)
    elif coef.shape[0] == 1:
        w = coef[0].unsqueeze(0).expand(B, -1)
    else:
        w = coef[class_idx]                               # (B, M)
    sigma = model.scaler.sigma.to(device)
    mu = model.scaler.mu.to(device)

    if mode == "permuted":
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        perm = torch.randperm(M, generator=g).to(device)
        return w[:, perm] / sigma
    w_adj = w / sigma
    if mode == "ehydra":
        return w_adj
    if mode == "unit":
        return torch.ones_like(w_adj)
    if mode == "abs":
        return w_adj.abs()
    if mode == "random":
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(M, generator=g).to(device)
        return (noise * w_adj.std()).unsqueeze(0).expand(B, -1)
    pos = z_raw > 0
    sq = z_raw.clamp(min=0).sqrt()
    safe_z = torch.where(pos, z_raw, torch.ones_like(z_raw))
    if mode == "contrib":
        r = torch.where(pos, (sq - mu) / safe_z, torch.zeros_like(z_raw))
        return w_adj * r
    safe_sq = torch.where(pos, sq, torch.ones_like(sq))
    r = torch.where(pos, 0.5 / safe_sq, torch.zeros_like(z_raw))   # mode == "gradient"
    return w_adj * r


@torch.no_grad()
def project_batch(transform, X, feat_w, variant="combined", gross=False, taps_only_valid=True):
    ''' Project per-feature weights back onto the time axis for a batch.

        X       (B, 1, L) tensor on the transform's device
        feat_w  (B, M)    tensor from feature_weights()
        returns (B, L)    saliency; with gross=True the contributions enter as |contribution| (no sign cancellation)

        Semantics are those of UpdatedHydra.get_saliency_map(): every winning position adds its (activation x weight) for max
        features, or its weight for min features, to each of the 9 taps of its dilated receptive field that lie inside the series.
    '''
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    B, _, L = X.shape
    device = X.device
    h, k = transform.h, transform.k
    blocks, n_feat = block_layout(transform)
    if feat_w.shape[1] != n_feat:
        raise ValueError(f"feat_w has {feat_w.shape[1]} features, transform has {n_feat}")
    S = torch.zeros(B, L, device=device, dtype=torch.float32)
    diff_X = torch.diff(X) if transform.divisor > 1 else None

    for blk in blocks:
        d, p = blk["d"], blk["p"]
        Xin = X if blk["fi"] == 0 else diff_X
        Z = F.conv1d(Xin, transform.W[blk["di"], blk["fi"]], dilation=d, padding=p).view(B, h, k, -1)
        T = Z.shape[-1]
        max_v, max_i = Z.max(2)                           # (B, h, T)
        min_v, min_i = Z.min(2)
        w_max = feat_w[:, blk["off_max"]: blk["off_max"] + h * k].reshape(B, h, k)
        w_min = feat_w[:, blk["off_min"]: blk["off_min"] + h * k].reshape(B, h, k)
        w_at_max = w_max.gather(2, max_i)                 # weight of the kernel that won, at every position
        w_at_min = w_min.gather(2, min_i)

        max_c = torch.where(max_v > 0, max_v * w_at_max, torch.zeros_like(max_v))
        min_c = w_at_min
        if variant == "max_only":
            min_c = torch.zeros_like(min_c)
        elif variant == "min_only":
            max_c = torch.zeros_like(max_c)
        elif variant == "min_activation_scaled":
            min_c = min_v * w_at_min
        if gross:
            max_c, min_c = max_c.abs(), min_c.abs()
        C = (max_c + min_c).sum(1)                        # (B, T): all groups add to the same time axis

        t_idx = torch.arange(T, device=device)
        for m in range(9):                                # receptive-field taps
            orig = t_idx - p + m * d
            valid = (orig >= 0) & (orig < L)
            if bool(valid.any()):
                S.index_add_(1, orig[valid], C[:, valid])
    return S


@torch.no_grad()
def explain_batch(model, X, mode="ehydra", variant="combined", gross=False, seed=0, return_extra=False, max_elements=2.0e8):
    ''' Saliency for many series at once.

        model   a fitted HydraModelExplainable
        X       (N, L) numpy array (or tensor)
        returns (N, L) float32 numpy array; with return_extra also a dict with raw features, decision scores and class index
    '''
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"expected (N, L), got {X.shape}")
    N, L = X.shape
    device = model.device
    step = _chunk_size(model.transform, L, max_elements)
    outs, extras = [], {"z_raw": [], "scores": [], "class_idx": []}
    for start in range(0, N, step):
        xb = torch.from_numpy(X[start:start + step]).unsqueeze(1).to(device)
        z_raw = model.transform(xb)                       # raw counts (B, M); transform.forward, no extra batching needed
        z_scaled = model.scaler.transform(z_raw)
        scores, cidx = scores_and_class_index(model, z_scaled)
        fw = feature_weights(model, z_raw, cidx, mode=mode, seed=seed)
        S = project_batch(model.transform, xb, fw, variant=variant, gross=gross)
        outs.append(S.detach().cpu().numpy())
        if return_extra:
            extras["z_raw"].append(z_raw.detach().cpu().numpy()); extras["scores"].append(scores.detach().cpu().numpy())
            extras["class_idx"].append(cidx.detach().cpu().numpy())
    S_all = np.concatenate(outs, 0)
    if return_extra:
        return S_all, {k_: np.concatenate(v, 0) for k_, v in extras.items()}
    return S_all


def sync(device):
    ''' Block until queued GPU work has finished (needed for honest timings); no-op on CPU / MPS. '''
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()
