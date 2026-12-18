r'''
Step-by-step figure for eHYDRA-EXACT (the headline form), companion to the linear-form
steps figure in plot_worked_example_figures.py. Same four-panel layout, same palettes
and journal styling, so the two figures can sit side by side or replace one another.

What differs from the linear-form figure
  (a) winners at every position u            -- identical
  (b) ONE feature's contribution w_j z'_j is split by its win shares m/sum(m) over the
      positions where its kernel won, then spread over the valid taps of each R(u)
  (c) every feature's share profile adds up to S_t; the map sums to s_c(x) - b
      (completeness: the running total is printed on the panel)
  (d) |S_t| and the top-saliency window                -- identical

The data are one self-consistent toy example: the winners in (a), the feature
contributions in (b) and the map in (c) are computed from each other, and completeness
is asserted, so the numbers on the panels are exactly what Equation (exact_saliency)
produces for this toy. Illustrative schematic, not measured data (say so in the caption).

Usage (from the repository root):
    python3 scripts/plotting/plot_ehydra_exact_steps.py                 # four panels + combined
    python3 scripts/plotting/plot_ehydra_exact_steps.py --steps combined
    python3 scripts/plotting/plot_ehydra_exact_steps.py --palette journal --hatch
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_worked_example_figures as base            # reuses palettes, JOURNAL_RC, panels (a) and (d)
from plot_worked_example_figures import (INK, MID, LIGHT, ACTIVATION, STEP_PALETTES, JOURNAL_RC,
                                         _STEP_STYLE, _STEP_SCALE, _pal, _kh, _fs, _step_axes_clean,
                                         _draw_step_winners, _draw_step_window, _step_legend, _save_both)

OUT_DIR = base.OUT_DIR

# (key, output file stem, row)
EXACT_PANELS = [("winners", "ehydra_exact_step_1_winners", 0), ("spread", "ehydra_exact_step_2_spread", 0),
                ("accumulate", "ehydra_exact_step_3_accumulate", 1), ("window", "ehydra_exact_step_4_window", 1)]

# w_j z'_j, the feature's contribution to the score, for (type, kernel). Chosen by hand to give a readable map.
CONTRIB = {("max", 0): 0.040, ("max", 1): 0.024, ("max", 2): 0.020, ("max", 3): 0.012,
           ("min", 0): 0.010, ("min", 1): -0.012, ("min", 2): 0.014, ("min", 3): -0.020}
HL = ("max", 1)                      # the feature shown in panel (b)
HL_WINS = {4: 0.45, 9: 0.80, 25: 0.30}          # the only positions where kernel k2 wins the max, with its activations
STRONG = range(12, 23)                          # kernel k1 wins here with large activations: one contiguous strong region


def _exact_data(seed: int = 7):
    rng = np.random.RandomState(seed)
    T, u_star, d = 30, 14, 2
    act = np.round(rng.uniform(0.25, 0.55, T), 2)
    max_w = rng.choice([2, 3], T, p=[0.5, 0.5])
    for p_ in STRONG:
        max_w[p_] = 0; act[p_] = np.round(rng.uniform(0.75, 1.0), 2)
    min_w = rng.choice(4, T, p=[0.12, 0.2, 0.46, 0.22])
    for p, a in HL_WINS.items():
        max_w[p] = HL[1]; act[p] = a
    min_w[u_star] = 2

    # features: (type, kernel) -> list of (u, m): m is the activation for a max feature and 1 for a min feature
    feats = {}
    for k in range(4):
        feats[("max", k)] = [(int(u), float(act[u])) for u in range(T) if max_w[u] == k]
        feats[("min", k)] = [(int(u), 1.0) for u in range(T) if min_w[u] == k]

    def taps_of(u):
        tp = u + (np.arange(9) - 4) * d
        return tp[(tp >= 0) & (tp < T)]              # taps in the padding are dropped and the share renormalised

    # contribution of every feature at every step: c_j * sum_u (m_u / sum m) * 1[t in R(u)] / |R(u) valid|
    prof = {}
    for key, wins in feats.items():
        a = np.zeros(T)
        if wins:
            tot = sum(m for _, m in wins)
            for u, m in wins:
                tp = taps_of(u)
                a[tp] += CONTRIB[key] * (m / tot) / len(tp)
        prof[key] = a
    S = sum(prof.values())
    total = sum(CONTRIB[k] for k, w in feats.items() if w)           # features that never win contribute nothing here
    assert abs(S.sum() - total) < 1e-12, "completeness violated in the toy example"

    imp, w = np.abs(S), 7
    ts = int(np.argmax(np.convolve(imp, np.ones(w), mode="valid")))
    hl_wins = feats[HL]
    tot = sum(m for _, m in hl_wins)
    return dict(T=T, u=u_star, d=d, t=np.arange(T), tt=np.linspace(0, T - 1, 400), max_w=max_w, min_w=min_w,
                feats=feats, prof=prof, S=S, total=total, imp=imp, w=w, ts=ts,
                hl=[(u, m, m / tot, taps_of(u)) for u, m in hl_wins], hl_c=CONTRIB[HL])


def _draw_exact_spread(ax, D):
    """(b) one feature: its contribution c = w z' is split by win share, then each share is spread over the
    valid taps of its own receptive field (one lane per winning position; same shade as its segment)."""
    P = _pal(); T = D["T"]; kc = P["kernels"][HL[1]]; c = D["hl_c"]
    for s_ in ("left", "bottom", "top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    x0, x1, ybar, hbar = 0.5, T - 0.5, 9.0, 1.7
    ax.text(x0, ybar + hbar + 0.4, "$w_j z_j'$" + f" = {c:.3f}, split by share $m/\\sum m$", fontsize=_fs(6.8),
            color=INK, ha="left", va="bottom")
    alphas = [1.0, 0.72, 0.48]
    hmax = max(c * sh / len(tp) for (_, _, sh, tp) in D["hl"])
    lane_h, lane_gap = 1.1, 1.15
    left = x0
    for i, (u, m, sh, tp) in enumerate(D["hl"]):
        wdt = (x1 - x0) * sh
        al = alphas[i % 3]
        ax.add_patch(plt.Rectangle((left, ybar), wdt, hbar, facecolor=kc, alpha=al, edgecolor="white", linewidth=0.8,
                                    zorder=3))
        ax.text(left + wdt / 2, ybar + hbar * 0.68, f"{sh:.2f}", ha="center", va="center", fontsize=_fs(6.8),
                color="white", fontweight="bold", zorder=4)
        ax.text(left + wdt / 2, ybar + hbar * 0.25, f"$u{{=}}{u}$", ha="center", va="center", fontsize=_fs(5.8),
                color="white", zorder=4)
        base = ybar - 1.0 - lane_gap - i * (lane_h + lane_gap)
        ax.plot([0, T - 1], [base, base], color=LIGHT, linewidth=0.5, zorder=1)
        per_tap = c * sh / len(tp)
        ax.text(0, base + lane_h * 0.98 + 0.12, f"$u{{=}}{u}$: {sh:.2f} $\\times$ {c:.3f} $\\div$ {len(tp)} taps = {per_tap:.4f} per tap",
                fontsize=_fs(5.6), color=MID, ha="left", va="bottom")
        for t in tp:
            ax.bar(t, per_tap / hmax * lane_h * 0.80, bottom=base, width=0.8, facecolor=kc, alpha=al,
                   edgecolor="white", linewidth=0.3, zorder=2)
        left += wdt
    ytop = base - 0.4
    ax.set_xlim(-0.8, T); ax.set_ylim(ytop, ybar + hbar + 1.5)


def _draw_exact_accumulate(ax, D):
    """(c) every feature's share profile adds up to S_t; the map sums to s_c(x) - b."""
    P = _pal(); _step_axes_clean(ax); T, S = D["T"], D["S"]
    pos, neg = np.zeros(T), np.zeros(T)
    for (typ, k), a in D["prof"].items():
        for t in range(T):
            v = a[t]
            if v == 0:
                continue
            base = pos if v >= 0 else neg
            ax.bar(t, v, bottom=base[t], width=0.8, facecolor=P["kernels"][k], alpha=1.0 if typ == "max" else 0.62,
                   edgecolor="white", hatch=_kh(k), linewidth=0.25, zorder=2)
            base[t] += v
    ax.plot(D["t"], S, color="black", linewidth=1.0, marker="o", markersize=2.0, zorder=5)
    ax.axhline(0, color=MID, linewidth=0.6, zorder=1)
    ax.text(T - 0.5, S.max() * 1.02, "$S_t$", ha="right", va="top", fontsize=_fs(8))
    ax.text(0.3, pos.max() * 1.18, f"$\\sum_t S_t$ = {S.sum():.3f} $= s_c(x)-b$", fontsize=_fs(6.9), color=INK,
            va="top", ha="left", fontweight=P["formula_weight"])
    ax.text(T - 0.3, neg.min() * 1.08, "opposes class", fontsize=_fs(6.6), color=MID, va="top", ha="right")
    ax.set_xlim(-0.8, T); ax.set_ylim(neg.min() * 1.7, pos.max() * 1.35)
    ax.set_xlabel("time step $t$", fontsize=_fs(7), labelpad=2); ax.tick_params(axis="x", labelsize=_fs(6.8))


def _draw_exact_window(ax, D):
    P = _pal(); _step_axes_clean(ax); T, imp, w, ts = D["T"], D["imp"], D["w"], D["ts"]
    ax.fill_between(D["t"], 0, imp, color=P["imp_fill"], alpha=P["imp_fill_alpha"], linewidth=0)
    ax.plot(D["t"], imp, color=P["imp_line"], linewidth=P["imp_lw"] * 0.8)
    ax.axvspan(ts - 0.5, ts + w - 0.5, color=P["shade"], alpha=P["shade_alpha_d"], zorder=0)
    ax.text(ts + (w - 1) / 2, imp.max() * 1.10, f"top window ($w{{=}}{w}$)", ha="center", va="bottom",
            fontsize=_fs(7), color=P["note"])
    ax.set_xlim(-0.8, T); ax.set_ylim(0, imp.max() * 1.34)
    ax.set_xlabel("time step $t$", fontsize=_fs(7), labelpad=2); ax.tick_params(axis="x", labelsize=_fs(6.8))


_DRAW = {"winners": _draw_step_winners, "spread": _draw_exact_spread, "accumulate": _draw_exact_accumulate,
         "window": _draw_exact_window}


def plot_exact_steps(out_dir: Path, individual: bool = True, combined: bool = True, seed: int = 7,
                     palette: str = "original", hatch: bool = False):
    assert palette in STEP_PALETTES
    _STEP_STYLE.update(palette=palette, hatch=hatch)
    D = _exact_data(seed)
    with plt.rc_context(JOURNAL_RC):
        if individual:
            _STEP_SCALE[0] = 1.18
            for key, stem, row in EXACT_PANELS:
                if row == 0:
                    fig = plt.figure(figsize=(2.6, 2.0)); ax = fig.add_axes([0.03, 0.04, 0.96, 0.92])
                else:
                    fig = plt.figure(figsize=(2.6, 2.4)); ax = fig.add_axes([0.05, 0.31, 0.88, 0.66])
                _DRAW[key](ax, D)
                if key in ("accumulate", "window"):
                    _step_legend(fig, y=0.0)
                _save_both(fig, out_dir / f"{stem}.png", tight=False)
        if combined:
            _STEP_SCALE[0] = 1.0
            fig = plt.figure(figsize=(5.0, 3.7))
            gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.12, height_ratios=[0.84, 1.0])
            titles = ["winners at every position $u$", "one feature: split, then spread",
                      "all features add up to $S_t$", "$|S_t|$ and window selection"]
            for (key, _, _), letter, title, g in zip(EXACT_PANELS, "abcd", titles,
                                                      [gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1]]):
                ax = fig.add_subplot(g); _DRAW[key](ax, D)
                ax.set_title(rf"$\mathbf{{({letter})}}$  {title}", loc="left", fontsize=7.6, pad=4)
            _step_legend(fig, y=-0.06)
            _save_both(fig, out_dir / "ehydra_exact_step_by_step.png", tight=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--palette", choices=["original", "journal"], default="original")
    p.add_argument("--hatch", action="store_true", help="hatch pattern per kernel (black-and-white-safe cue)")
    p.add_argument("--steps", choices=["both", "individual", "combined"], default="both")
    a = p.parse_args()
    base.apply_thesis_style()
    plot_exact_steps(Path(a.out_dir), individual=a.steps in ("both", "individual"),
                     combined=a.steps in ("both", "combined"), palette=a.palette, hatch=a.hatch)


if __name__ == "__main__":
    main()