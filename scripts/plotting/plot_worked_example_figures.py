r'''
Two static companion figures for Section~\ref{sec:saliency_projection},
adapted from the viva-voce Manim animations (beat_3_adjusting_the_weights.py,
beat_4_max_min_contribution_asymmetry.py, beat_5_saliency_map_totality.py)
into print-ready matplotlib figures for the journal paper. The animations
are for a spoken viva walkthrough and cannot be embedded in a static PDF;
these figures carry the same real worked-example numbers (activation=0.836,
adjusted max weight=0.0193, adjusted min weight=0.0088) into a single frame
a reader can absorb without narration.

Figure 1 (receptive-field contribution): the toy series with the shaded
9-point receptive field R(u), the winning kernel position, and the max/min
contribution arithmetic laid out beside it -- the concrete instance of
Equations~\eqref{eq:receptive_field} and~\eqref{eq:saliency_map} that the
Methodology section currently states abstractly without ever showing it
produce a number.

Figure 2 (saliency map assembly): zooms out from that one kernel's
contribution to the full assembled saliency profile, illustrating that the
real map sums many such contributions across every kernel, dilation, group
and branch. This panel is explicitly schematic (a smoothed illustrative
curve, not measured data) and captioned as such -- it is a companion to the
one closed-form-pass payoff, not a results figure.

Usage:
    python3 scripts/plotting/plot_worked_example_figures.py
'''
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from utils.plot_config import METHOD_COLOURS, apply_thesis_style

OUT_DIR = PROJECT_ROOT / "outputs" / "plots" / "methodology"

# Real numbers from generate_worked_example.py, reused unchanged from the
# viva-voce Manim beats for continuity with the thesis's own worked example.
ACTIVATION = 0.836
ADJUSTED_MAX_WEIGHT = 0.0193
ADJUSTED_MIN_WEIGHT = 0.0088
MAX_CONTRIBUTION = ACTIVATION * ADJUSTED_MAX_WEIGHT  # 0.0161
MIN_CONTRIBUTION = ADJUSTED_MIN_WEIGHT                # 0.0088, unscaled
TOTAL_CONTRIBUTION = MAX_CONTRIBUTION + MIN_CONTRIBUTION  # 0.0249


def toy_series(x):
    return 0.9 * np.sin(x * 0.7) + 0.15 * np.sin(x * 3)


def plot_receptive_field_contribution(out_path: Path, rf_start: float = 6, rf_end: float = 14, u: float = 10):
    r''' Figure 1: recreates the viva-voce Manim composition (beat_4) as a
        static print figure -- curve + shaded receptive field + winning
        kernel position on top; the max/min contribution bars spanning the
        field's width in the middle; the arithmetic written out at the
        bottom, colour-matched to each bar. Three vertically stacked panels
        sharing one x-axis, not three disconnected pieces.
    '''
    fig, (ax_curve, ax_bars, ax_text) = plt.subplots(
        3, 1, figsize=(8.5, 7.4), gridspec_kw={"height_ratios": [2.4, 0.7, 1.6]}, sharex=True
    )

    # --- top: input series, shaded receptive field, winning kernel ---
    x = np.linspace(0.3, 19.5, 500)
    ax_curve.plot(x, toy_series(x), color=METHOD_COLOURS["ehydra"], linewidth=2)
    ax_curve.axvspan(rf_start, rf_end, facecolor="#F5C518", alpha=0.12, edgecolor="#D9A400", linewidth=1.5, zorder=0)
    ax_curve.text((rf_start + rf_end) / 2, 1.75, "Receptive field $R(u)$, 9 timesteps",
                   ha="center", fontsize=10.5, color="#8a6d00")

    u_y = toy_series(np.array([u]))[0]
    ax_curve.scatter([u], [u_y], color="#D65F5F", zorder=5, s=70)
    ax_curve.text(u - 0.85, u_y - 0.60, "winning kernel, position $u$", fontsize=9.5, color="#D65F5F")

    ax_curve.set_xlim(0, 20)
    ax_curve.set_ylim(-1.6, 2.3)
    ax_curve.grid(False)
    ax_curve.set_yticks([])
    for side in ("left", "top", "right"):
        ax_curve.spines[side].set_visible(False)
    ax_curve.spines["bottom"].set_visible(True)
    ax_curve.spines["bottom"].set_position(("data", -1.6))
    ax_curve.set_xticks(list(range(0, 21, 2)))
    ax_curve.tick_params(axis="x", bottom=True, labelbottom=True, labelsize=8.5)
    ax_curve.set_xlabel("Time step $t$", fontsize=9.5)

    # --- middle: max/min contribution bars, spanning exactly the field's width ---
    bar_h = 0.38
    ax_bars.barh(0.55, rf_end - rf_start, height=bar_h, left=rf_start,
                 color=METHOD_COLOURS["ehydra"], edgecolor="none")
    ax_bars.barh(0.0, rf_end - rf_start, height=bar_h, left=rf_start,
                 color="#D65F5F", edgecolor="none")
    ax_bars.text(rf_start - 0.3, 0.55, "Max feature", ha="right", va="center", fontsize=9.5,
                 color=METHOD_COLOURS["ehydra"], fontweight="bold")
    ax_bars.text(rf_end + 0.3, 0.0, "Min feature", ha="left", va="center", fontsize=9.5,
                 color="#D65F5F", fontweight="bold")

    ax_bars.set_xlim(0, 20)
    ax_bars.set_ylim(-0.4, 1.0)
    ax_bars.axis("off")

    # --- bottom: the arithmetic, colour-matched to each bar, two columns ---
    ax_text.axis("off")
    left_x, right_x = 0.02, 0.55
    ax_text.text(left_x, 1.00, "Max feature", fontsize=11, color=METHOD_COLOURS["ehydra"], fontweight="bold", transform=ax_text.transAxes)
    ax_text.text(left_x, 0.78, f"activation  =  {ACTIVATION}", fontsize=10, transform=ax_text.transAxes)
    ax_text.text(left_x, 0.60, f"adjusted weight  =  {ADJUSTED_MAX_WEIGHT}", fontsize=10, transform=ax_text.transAxes)
    ax_text.text(left_x, 0.38, f"contribution  =  {ACTIVATION} $\\times$ {ADJUSTED_MAX_WEIGHT}", fontsize=10, color=METHOD_COLOURS["ehydra"], transform=ax_text.transAxes)
    ax_text.text(left_x, 0.16, f"=  {MAX_CONTRIBUTION:.4f}", fontsize=13, color=METHOD_COLOURS["ehydra"], fontweight="bold", transform=ax_text.transAxes)

    ax_text.text(right_x, 1.00, "Min feature", fontsize=11, color="#D65F5F", fontweight="bold", transform=ax_text.transAxes)
    ax_text.text(right_x, 0.78, "no activation used", fontsize=10, transform=ax_text.transAxes)
    ax_text.text(right_x, 0.60, f"adjusted weight  =  {ADJUSTED_MIN_WEIGHT}", fontsize=10, transform=ax_text.transAxes)
    ax_text.text(right_x, 0.38, f"contribution  =  {ADJUSTED_MIN_WEIGHT} alone", fontsize=10, color="#D65F5F", transform=ax_text.transAxes)
    ax_text.text(right_x, 0.16, f"=  {MIN_CONTRIBUTION:.4f}", fontsize=13, color="#D65F5F", fontweight="bold", transform=ax_text.transAxes)

    fig.suptitle("Worked example: max vs. min feature contributions to $R(u)$", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0.11, 1, 0.96])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    print(f"-> {out_path}")
    plt.close(fig)


def plot_saliency_map_assembly(out_path: Path, seed: int = 7):
    r''' Figure 2: zoom-out schematic from one kernel's R(u) contribution to
        the full assembled saliency profile. Explicitly illustrative, not
        measured data -- captioned as such in the LaTeX \caption.
    '''
    fig, ax = plt.subplots(figsize=(8, 3.2))

    rng = np.random.RandomState(seed)
    xs = np.linspace(0, 16, 200)
    base = 0.9 * np.exp(-0.5 * ((xs - 9) / 2.2) ** 2) + 0.15
    noise = rng.normal(0, 0.025, size=len(xs))
    ys = np.clip(base + noise, 0.02, None)

    ax.plot(xs, ys, color=METHOD_COLOURS["ehydra"], linewidth=2)
    ax.fill_between(xs, 0, ys, color=METHOD_COLOURS["ehydra"], alpha=0.12)

    rf_start, rf_end = 6, 14
    ax.axvspan(rf_start, rf_end, color="#F5C518", alpha=0.15, zorder=0)
    ax.annotate("one kernel's $R(u)$ contribution\n(Figure 1)", xy=(10, 0.05),
                xytext=(10, -0.35), ha="center", fontsize=8.5, color="#8a6d00",
                arrowprops=dict(arrowstyle="->", color="#8a6d00", lw=1))

    ax.set_xlim(0, 16)
    ax.set_ylim(-0.5, 1.3)
    ax.set_xlabel("Time step $t$")
    ax.set_title("Every kernel, dilation, group and branch sums into the full saliency map $S^{(c)}(x)$", fontsize=10)
    ax.grid(False)
    ax.set_yticks([])
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    print(f"-> {out_path}")
    plt.close(fig)


def plot_kernel_competition_mechanism(out_path: Path, seed: int = 11):
    r''' Illustrates the max/min kernel competition mechanism (Section
        \ref{sec:hydra_background}): at one convolution position, several
        candidate kernels in a group compete, the kernel with the largest
        activation wins the max competition (its magnitude is accumulated),
        and the kernel with the smallest activation wins the min competition
        (only its win is tallied, not its magnitude). Deliberately a
        different visual metaphor from the original HYDRA paper's Figure 3
        (overlaid candidate shapes + a bar-chart "race" rather than
        colour-coded line traces and a digit grid) -- inspired by the same
        concept, not a reproduction of that copyrighted figure.
        Illustrative values, not measured data.
    '''
    rng = np.random.RandomState(seed)
    fig, (ax_series, ax_bars) = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})

    # --- left: one segment of series with several candidate kernel shapes overlaid ---
    t = np.linspace(-1.4, 1.4, 60)
    target = 0.8 * np.sin(t * 2.1) - 0.15 * t
    kernel_colours = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
    n_kernels = 6
    shapes = []
    for i in range(n_kernels):
        wobble = rng.normal(0, 0.28, size=t.shape)
        smooth = np.convolve(wobble, np.ones(5) / 5, mode="same")
        # keep mid-pack competitors safely below the forced winners' magnitude below
        shape = target + smooth * (0.3 + 0.35 * rng.rand())
        shapes.append(shape)
    # force an UNAMBIGUOUS max winner (amplified close match) and min winner
    # (amplified inverted match) -- amplitude margin, not just shape similarity,
    # guarantees these win regardless of the random competitors' draw.
    shapes[0] = 1.3 * target + rng.normal(0, 0.03, size=t.shape)     # max winner: closest match, boosted
    shapes[3] = -1.3 * target + rng.normal(0, 0.05, size=t.shape)    # min winner: worst match, boosted
    activations = np.array([np.dot(s, target) / len(t) for s in shapes])
    max_idx, min_idx = int(np.argmax(activations)), int(np.argmin(activations))
    assert max_idx == 0 and min_idx == 3, "forced winners were not actually extremal -- check amplitude margins"

    ax_series.plot(t, target, color="#333333", linewidth=2.4, zorder=5, label="input segment")
    for i, shape in enumerate(shapes):
        if i == max_idx:
            continue
        colour = "#D65F5F" if i == min_idx else kernel_colours[i]
        alpha = 0.9 if i == min_idx else 0.35
        lw = 2.0 if i == min_idx else 1.2
        ax_series.plot(t, shape, color=colour, alpha=alpha, linewidth=lw, zorder=3 if i == min_idx else 2)
    ax_series.plot(t, shapes[max_idx], color=METHOD_COLOURS["ehydra"], linewidth=2.2, zorder=4)

    ax_series.set_title("(a) Candidate kernels at one position", fontsize=10)
    ax_series.grid(False)
    ax_series.set_xticks([])
    ax_series.set_yticks([])
    for side in ("left", "top", "right", "bottom"):
        ax_series.spines[side].set_visible(False)
    ax_series.text(t[0], target[0] + 0.35, "input segment", fontsize=8, color="#333333", ha="left")

    # per-kernel identity legend, ties each curve back to the same $k_1$..$k_6$
    # identities panel (b)'s bar labels already use -- without this, panel (a)'s
    # faded curves have no way to be read back to a specific kernel.
    legend_colours = []
    for i in range(n_kernels):
        if i == max_idx:
            legend_colours.append(METHOD_COLOURS["ehydra"])
        elif i == min_idx:
            legend_colours.append("#D65F5F")
        else:
            legend_colours.append(kernel_colours[i])
    ymin, ymax = ax_series.get_ylim()
    span = ymax - ymin
    y_dot = ymin - 0.16 * span
    y_label = ymin - 0.27 * span
    ax_series.set_ylim(ymin - 0.38 * span, ymax)
    x_span = t[-1] - t[0]
    for i in range(n_kernels):
        x_pos = t[0] + x_span * (i + 0.5) / n_kernels
        ax_series.scatter(x_pos, y_dot, s=36, color=legend_colours[i], zorder=6, clip_on=False)
        ax_series.text(x_pos, y_label, f"$k_{{{i+1}}}$", fontsize=8, ha="center", va="top",
                        color="#333333", clip_on=False)

    # --- right: activations as a bar "race", winners highlighted ---
    order = np.argsort(activations)[::-1]
    colours = []
    for idx in order:
        if idx == max_idx:
            colours.append(METHOD_COLOURS["ehydra"])
        elif idx == min_idx:
            colours.append("#D65F5F")
        else:
            colours.append(kernel_colours[idx])
    labels = [f"$k_{{{idx+1}}}$" for idx in order]
    # match each bar's opacity to its line's opacity in panel (a): max winner
    # line is fully opaque, min winner line is alpha=0.9, other lines alpha=0.35
    alphas = [1.0 if idx == max_idx else (0.9 if idx == min_idx else 0.35) for idx in order]
    bars = ax_bars.bar(labels, activations[order], color=colours, width=0.6, edgecolor="white", linewidth=0.8)
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    # explicit y-limits leave clear room below the min-winner bar's tip for its
    # label, so the label sits in the gap above the x-axis tick labels rather
    # than overlapping either the bar or the ticks
    ylim_top = activations[max_idx] + 0.18
    ylim_bottom = activations[min_idx] - 0.30
    ax_bars.set_ylim(ylim_bottom, ylim_top)

    ax_bars.text(np.where(order == max_idx)[0][0], activations[max_idx] + 0.05, "max winner",
                 ha="center", fontsize=8, color=METHOD_COLOURS["ehydra"], fontweight="bold")
    ax_bars.text(np.where(order == min_idx)[0][0], activations[min_idx] - 0.06, "min winner",
                 ha="center", va="top", fontsize=8, color="#D65F5F", fontweight="bold")

    ax_bars.axhline(0, color="#999999", linewidth=0.8)
    ax_bars.set_title("(b) Activation at this position", fontsize=10)
    ax_bars.grid(False)
    ax_bars.set_yticks([])
    for side in ("left", "top", "right"):
        ax_bars.spines[side].set_visible(False)

    fig.suptitle("Kernel competition within a group, at one convolution position", fontsize=11)
    fig.text(0.01, -0.03,
              "Illustrative, not measured data. The max winner's activation is accumulated (soft counting); "
              "the min winner's count is incremented without its magnitude (hard counting).",
              fontsize=7.5, style="italic", ha="left", color="#444444")

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")  # vector version for print
    print(f"-> {out_path}")
    print(f"-> {out_path.with_suffix('.pdf')}")
    plt.close(fig)


def plot_group_kernel_structure(out_path: Path, seed: int = 5):
    r''' Captures the two things plot_kernel_competition_mechanism leaves out:
        (a) HYDRA's actual g-groups-of-k-kernels hierarchy (default g=64,
        k=8), and (b) that "counting" means a running tally accumulated
        across every timepoint as the kernels slide over the whole series,
        not a single instant -- i.e. the two structural ideas behind the
        original paper's Figure 3 (groups/kernels organisation, and the
        final per-kernel count array), re-expressed with an original visual
        language: a group/kernel grid, a per-timepoint winner track, and bar
        tallies rather than their colour-coded traces + digit array.
        Illustrative, not measured data.
    '''
    rng = np.random.RandomState(seed)
    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.3], hspace=0.55)
    ax_grid = fig.add_subplot(gs[0])
    ax_track = fig.add_subplot(gs[1])

    # === Panel (a): g groups x k kernels per group ===
    n_groups_shown, n_kernels_shown = 4, 6
    highlight_group = 1  # 0-indexed row shown "zoomed into" in panel (b)
    cell_w, cell_h = 0.9, 0.9
    kernel_colours = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    for g in range(n_groups_shown):
        for k in range(n_kernels_shown):
            x0, y0 = k * cell_w, (n_groups_shown - 1 - g) * cell_h
            face = kernel_colours[k] if g == highlight_group else "#DDDDDD"
            edge = "#333333" if g == highlight_group else "#BBBBBB"
            ax_grid.add_patch(plt.Rectangle((x0, y0), cell_w * 0.85, cell_h * 0.75,
                                             facecolor=face, edgecolor=edge, linewidth=1.2,
                                             alpha=0.9 if g == highlight_group else 0.5))
        ax_grid.text(-0.5, (n_groups_shown - 1 - g) * cell_h + cell_h * 0.35,
                     f"group {g+1}" if g != highlight_group else f"group {g+1} (zoomed in (b))",
                     fontsize=8, ha="right", va="center",
                     color="#333333" if g == highlight_group else "#888888",
                     fontweight="bold" if g == highlight_group else "normal")
    # per-kernel identity labels ($k_1$..$k_6$) under the highlighted group only --
    # these are the same labels reused in panel (b)'s winner track, so a colour
    # seen in either panel can be read back to a specific kernel identity.
    highlight_y0 = (n_groups_shown - 1 - highlight_group) * cell_h
    for k in range(n_kernels_shown):
        ax_grid.text(k * cell_w + cell_w * 0.42, highlight_y0 - 0.22, f"$k_{{{k+1}}}$",
                     fontsize=8, ha="center", va="center", color="#333333")

    ax_grid.text(-0.5, (n_groups_shown) * cell_h - 0.1, "$\\vdots$", fontsize=11, ha="right", va="center", color="#888888")
    ax_grid.text(n_kernels_shown * cell_w / 2, n_groups_shown * cell_h + 0.15,
                 f"$k$ kernels per group (default $k{{=}}8$)", fontsize=9, ha="center", color="#333333")
    ax_grid.text(n_kernels_shown * cell_w + 0.3, (n_groups_shown - 1) * cell_h / 2,
                 f"$g$ groups\n(default\n$g{{=}}64$)", fontsize=9, ha="left", va="center", color="#333333")
    ax_grid.text(n_kernels_shown * cell_w * 0.5, -0.85, "$\\cdots$", fontsize=13, ha="center", color="#888888")

    ax_grid.set_xlim(-2.0, n_kernels_shown * cell_w + 1.6)
    ax_grid.set_ylim(-1.2, n_groups_shown * cell_h + 0.55)
    ax_grid.set_aspect("equal")
    ax_grid.axis("off")
    ax_grid.set_title("(a) Kernels are organised into $g$ independent groups of $k$ kernels each", fontsize=10.5)

    # === Panel (b): one group's winners tracked across several timepoints, accumulating into counts ===
    n_t = 9
    t_positions = np.arange(n_t)
    # simulate which kernel wins max / min at each timepoint (illustrative)
    max_winners = rng.choice(n_kernels_shown, size=n_t, p=[0.38, 0.1, 0.1, 0.1, 0.12, 0.2])
    min_winners = rng.choice(n_kernels_shown, size=n_t, p=[0.05, 0.05, 0.45, 0.1, 0.1, 0.25])
    max_activation_vals = rng.uniform(0.5, 1.0, size=n_t)

    row_max_y, row_min_y = 1.0, 0.0
    for i in range(n_t):
        ax_track.scatter(i, row_max_y, s=420, color=kernel_colours[max_winners[i]], zorder=3, marker="s")
        ax_track.scatter(i, row_min_y, s=420, color=kernel_colours[min_winners[i]], zorder=3, marker="s")
        ax_track.text(i, row_min_y - 0.45, f"$t{{=}}{i+1}$", fontsize=7, ha="center", va="center", color="#888888")
    ax_track.text(-1.1, row_max_y, "max\nwinner", fontsize=8, ha="right", va="center", fontweight="bold")
    ax_track.text(-1.1, row_min_y, "min\nwinner", fontsize=8, ha="right", va="center", fontweight="bold")
    ax_track.text((n_t - 1) / 2, 1.55, "one group, tracked across every convolution position $t$", fontsize=9, ha="center", color="#333333")
    ax_track.set_xlim(-2.2, n_t + 3.6)
    ax_track.set_ylim(-1.05, 2.0)
    ax_track.axis("off")

    # running per-kernel tallies as small bar charts to the right, updated conceptually "after all timepoints"
    max_counts = np.array([max_activation_vals[max_winners == k].sum() for k in range(n_kernels_shown)])
    min_counts = np.array([(min_winners == k).sum() for k in range(n_kernels_shown)])

    bar_x0 = n_t + 0.8
    bar_w = 0.42
    max_bar_scale = 0.55 / max(max_counts.max(), 1e-6)
    min_bar_scale = 0.55 / max(min_counts.max(), 1e-6)
    for k in range(n_kernels_shown):
        ax_track.add_patch(plt.Rectangle((bar_x0 + k * 0.5, row_max_y - 0.25), bar_w, max_counts[k] * max_bar_scale,
                                          facecolor=kernel_colours[k], alpha=0.9))
        ax_track.add_patch(plt.Rectangle((bar_x0 + k * 0.5, row_min_y - 0.25), bar_w, min_counts[k] * min_bar_scale,
                                          facecolor=kernel_colours[k], alpha=0.9))
    ax_track.text(bar_x0 + (n_kernels_shown - 1) * 0.5 / 2, 1.55,
                  "accumulated count\nper kernel, this group", fontsize=8, ha="center", color="#333333")
    ax_track.axvline(n_t - 0.3, color="#CCCCCC", linewidth=1, linestyle="--")

    ax_track.set_title("(b) Max feature = accumulated activation; min feature = occurrence count, per kernel", fontsize=10.5, y=0.98)

    fig.text(0.01, 0.0,
              "Illustrative, not measured data. Panel (a) shows the group/kernel hierarchy (Section~\\ref{sec:hydra_background}); "
              "panel (b) shows one group's max/min winners at each position accumulating into the per-kernel max feature "
              "(activation sum) and min feature (occurrence count) used to build $z(x)$.",
              fontsize=7.5, style="italic", ha="left", color="#444444", linespacing=1.4)

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")  # vector version for print
    print(f"-> {out_path}")
    print(f"-> {out_path.with_suffix('.pdf')}")
    plt.close(fig)


def plot_signed_vs_absolute_saliency(out_dir: Path, seed: int = 3):
    r""" Illustrates the signed-to-absolute conversion described just before
        Equation I_t^{(c)}(x) = |S_t^{(c)}(x)| in Section~\ref{sec:saliency_projection},
        as TWO standalone PNGs (no PDF), so they can be placed as separate
        figures or as LaTeX subfigures -- panel letters therefore come from the
        subfigure captions, not from the images themselves:
          signed_saliency.png      -- an illustrative signed saliency profile, with a
                                      region supporting the predicted class (positive)
                                      and a region opposing it (negative) shaded distinctly
          absolute_importance.png  -- the resulting absolute-importance profile, showing
                                      both regions become equally salient once direction
                                      is discarded for window-selection purposes
        Illustrative, not measured data.
    """
    out_dir = Path(out_dir)
    if out_dir.suffix:  # tolerate the old call style (a file path): use its directory
        out_dir = out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed)
    t = np.linspace(0, 20, 400)
    signal = (1.1 * np.exp(-0.5 * ((t - 6) / 1.3) ** 2)
              - 0.9 * np.exp(-0.5 * ((t - 14) / 1.6) ** 2)
              + 0.12 * np.sin(t * 1.3))
    S = signal + rng.normal(0, 0.02, size=t.shape)
    I = np.abs(S)

    figsize = (6.4, 3.1)
    xticks = list(range(0, 21, 2))

    # ---------------- signed saliency ----------------
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, color="#999999", linewidth=0.9, zorder=1)
    ax.plot(t, S, color="#333333", linewidth=1.6, zorder=3)
    ax.fill_between(t, S, 0, where=(S >= 0), color=METHOD_COLOURS["ehydra"], alpha=0.35, interpolate=True)
    ax.fill_between(t, S, 0, where=(S < 0), color="#D65F5F", alpha=0.35, interpolate=True)
    ax.annotate("positive: supports\npredicted class", xy=(6, 0.75), xytext=(2.4, 1.45),
                fontsize=8, color=METHOD_COLOURS["ehydra"], ha="center",
                arrowprops=dict(arrowstyle="->", color=METHOD_COLOURS["ehydra"], lw=0.9))
    ax.annotate("negative: opposes\npredicted class", xy=(14, -0.65), xytext=(18.2, -1.3),
                fontsize=8, color="#D65F5F", ha="center",
                arrowprops=dict(arrowstyle="->", color="#D65F5F", lw=0.9))
    ax.set_title("Signed saliency $S_t^{(c)}(x)$", fontsize=10.5, pad=10)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-1.5, 1.75)
    ax.set_yticks([0])
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Time step $t$", fontsize=9.5)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    signed_path = out_dir / "signed_saliency.png"
    fig.savefig(signed_path, bbox_inches="tight", dpi=300)
    print(f"-> {signed_path}")
    plt.close(fig)

    # ---------------- absolute importance ----------------
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, I, color=METHOD_COLOURS["ehydra"], linewidth=1.8, zorder=3)
    ax.fill_between(t, I, 0, color=METHOD_COLOURS["ehydra"], alpha=0.25)
    ax.annotate("was positive", xy=(6, I[np.argmin(np.abs(t - 6))]), xytext=(2.3, 1.3),
                fontsize=8, color=METHOD_COLOURS["ehydra"], ha="center",
                arrowprops=dict(arrowstyle="->", color=METHOD_COLOURS["ehydra"], lw=0.9))
    ax.annotate("was negative", xy=(14, I[np.argmin(np.abs(t - 14))]), xytext=(17.7, 1.05),
                fontsize=8, color="#D65F5F", ha="center",
                arrowprops=dict(arrowstyle="->", color="#D65F5F", lw=0.9))
    ax.text(10, 1.35, "both now equally 'important',\nregardless of original sign", fontsize=8,
            ha="center", color="#333333", style="italic")
    ax.set_title("Absolute importance $I_t^{(c)}(x) = |S_t^{(c)}(x)|$", fontsize=10.5, pad=10)
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(0, 1.6)
    ax.set_yticks([0])
    ax.set_xticks(xticks)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("Time step $t$", fontsize=9.5)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    abs_path = out_dir / "absolute_importance.png"
    fig.savefig(abs_path, bbox_inches="tight", dpi=300)
    print(f"-> {abs_path}")
    plt.close(fig)


def plot_window_selection_mechanism(out_path: Path, seed: int = 4, w: int = 9):
    r''' Illustrates the sliding-window cumulative-importance mechanism
        (Equations for w, C(t), t*, t_*) that underlies every top/random/
        bottom perturbation result in this paper: (a) an importance profile
        with the top-saliency, bottom-saliency and one random window marked
        directly on the series; (b) the cumulative importance C(t) computed
        by sliding a length-w window across I(t), with the argmax (top) and
        argmin (bottom) window starts marked. Illustrative, not measured
        data. w=9 deliberately matches the 9-point receptive field R(u)
        convention used elsewhere in this section, for visual continuity.
    '''
    rng = np.random.RandomState(seed)
    L = 60
    t = np.arange(L)
    I = (0.9 * np.exp(-0.5 * ((t - 15) / 4.0) ** 2)
         + 0.18 * np.exp(-0.5 * ((t - 42) / 6.0) ** 2)
         + 0.06 + rng.uniform(0, 0.05, size=L))
    I[26:35] *= 0.12  # force a clear, unambiguous low-importance trough

    C = np.array([I[i:i + w].sum() for i in range(L - w + 1)])
    t_star = int(np.argmax(C))
    t_star_bottom = int(np.argmin(C))
    t_random = int(np.random.RandomState(seed + 1).randint(0, L - w + 1))
    # keep the random window visually distinct from both selected windows
    while abs(t_random - t_star) < w or abs(t_random - t_star_bottom) < w:
        t_random = int(np.random.RandomState(seed + 2).randint(0, L - w + 1))

    fig, (ax_imp, ax_cum) = plt.subplots(2, 1, figsize=(8.5, 6.0), gridspec_kw={"hspace": 0.5})

    # --- panel (a): importance profile with the three masking windows marked ---
    ax_imp.plot(t, I, color="#333333", linewidth=1.6, zorder=4)
    ax_imp.fill_between(t, I, 0, color="#DDDDDD", alpha=0.5, zorder=1)
    ax_imp.axvspan(t_star, t_star + w, color="#F5C518", alpha=0.4, zorder=2, label="top-saliency window")
    ax_imp.axvspan(t_star_bottom, t_star_bottom + w, color=METHOD_COLOURS["ehydra"], alpha=0.3, zorder=2,
                    label="bottom-saliency window")
    ax_imp.axvspan(t_random, t_random + w, facecolor="none", edgecolor="#888888", hatch="//",
                    linewidth=1.2, zorder=3, label="random window")
    ax_imp.set_title("(a) Importance profile $I_t^{(c)}(x)$ and the three candidate masking windows", fontsize=10.5)
    ax_imp.legend(loc="upper right", fontsize=7.5, frameon=False, ncol=1)
    ax_imp.set_xlim(0, L - 1)
    ax_imp.set_ylim(0, max(I) * 1.35)
    ax_imp.set_yticks([])
    ax_imp.set_xlabel("Time step $t$", fontsize=9.5)
    ax_imp.grid(False)
    for side in ("top", "right", "left"):
        ax_imp.spines[side].set_visible(False)

    # --- panel (b): cumulative importance C(t), argmax/argmin marked ---
    c_t = np.arange(len(C))
    ax_cum.plot(c_t, C, color=METHOD_COLOURS["ehydra"], linewidth=1.8, zorder=3)
    ax_cum.scatter([t_star], [C[t_star]], color="#D9A400", zorder=5, s=70)
    # NOTE: C[t_star] == max(C) by definition (argmax), so the annotation offset
    # must leave real headroom below ylim_top -- an offset that lands ON
    # ylim_top puts the label right at the axes' top edge, colliding with the
    # title, which sits just outside that edge in figure (not data) space.
    ylim_top = max(C) * 1.55
    ax_cum.annotate("$t^{*} = \\arg\\max_t C(t)$\n(top-saliency start)", xy=(t_star, C[t_star]),
                     xytext=(t_star - 2, max(C) * 1.22), fontsize=8.5, color="#8a6d00", ha="center",
                     arrowprops=dict(arrowstyle="->", color="#8a6d00", lw=1))
    ax_cum.scatter([t_star_bottom], [C[t_star_bottom]], color=METHOD_COLOURS["ehydra"], zorder=5, s=70)
    ax_cum.annotate("$t_{*} = \\arg\\min_t C(t)$\n(bottom-saliency start)", xy=(t_star_bottom, C[t_star_bottom]),
                     xytext=(t_star_bottom + 2, max(C) * 0.55), fontsize=8.5,
                     color=METHOD_COLOURS["ehydra"], ha="center",
                     arrowprops=dict(arrowstyle="->", color=METHOD_COLOURS["ehydra"], lw=1))
    ax_cum.set_title(f"(b) Cumulative importance $C(t) = \\sum_{{i=t}}^{{t+w-1}} I_i^{{(c)}}(x)$, window length $w={w}$",
                      fontsize=10.5, pad=16)
    ax_cum.set_xlabel("Window start position $t$", fontsize=9.5)
    ax_cum.set_xlim(0, len(C) - 1)
    ax_cum.set_ylim(0, ylim_top)
    ax_cum.set_yticks([])
    ax_cum.grid(False)
    for side in ("top", "right", "left"):
        ax_cum.spines[side].set_visible(False)

    fig.suptitle("Selecting the top, bottom and random masking windows", fontsize=12, y=0.99)
    fig.text(0.01, -0.02,
              "Illustrative, not measured data. The random window is resampled independently per evaluation "
              "(Section~\\ref{sec:saliency_projection}) rather than fixed as shown; $w{=}9$ here for visual continuity "
              "with the receptive field $R(u)$ (Equation~\\ref{eq:receptive_field}), not because window length equals 9 in general.",
              fontsize=7.5, style="italic", ha="left", color="#444444", linespacing=1.4)

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"-> {out_path}")
    print(f"-> {out_path.with_suffix('.pdf')}")
    plt.close(fig)


# ======================================================================================
# eHYDRA step-by-step figure: four panels that can be exported individually (for LaTeX
# subfigures) and/or as one combined 2x2 figure. Journal styling (sans-serif, layout) is applied
# locally via rc_context, so the thesis-style figures elsewhere in this file are unaffected.
#   (a) winners at every convolution position   (b) weight spread over the dilated R(u)
#   (c) all winners add up to the signed S_t    (d) |S_t| and the top-saliency window
# Colours: --palette original (default; the muted blue/green/red/purple + yellow highlight)
#          --palette journal  (neutral ink/grey + colour-blind-safe Okabe-Ito kernels)
# --hatch adds a pattern per kernel as a second, colour-independent cue (black-and-white print).
# Illustrative schematic, not measured data (say so in the LaTeX caption).
# ======================================================================================
INK, MID, LIGHT, WINDOW = "#222222", "#6B6B6B", "#C8C8C8", "#DCE6F2"
STEP_HATCH = ["", "////", "....", "xxxx"]
STEP_PALETTES = {
    "original": dict(kernels=["#4C72B0", "#55A868", "#C44E52", "#8172B2"],
                     series=METHOD_COLOURS["ehydra"], series_lw=1.5, tap=METHOD_COLOURS["ehydra"],
                     stem=METHOD_COLOURS["ehydra"], stem_lw=0.9, stem_alpha=0.8,
                     shade="#F5C518", shade_alpha_b=0.14, shade_alpha_d=0.28,
                     imp_line=METHOD_COLOURS["ehydra"], imp_fill=METHOD_COLOURS["ehydra"], imp_fill_alpha=0.30, imp_lw=1.5,
                     max_text="#4C72B0", min_text="#C44E52", note="#8a6d00", formula_weight="bold"),
    "journal": dict(kernels=["#0072B2", "#E69F00", "#009E73", "#CC79A7"],
                    series=INK, series_lw=1.1, tap=INK, stem=MID, stem_lw=0.6, stem_alpha=1.0,
                    shade=WINDOW, shade_alpha_b=1.0, shade_alpha_d=1.0,
                    imp_line=INK, imp_fill=LIGHT, imp_fill_alpha=0.8, imp_lw=1.1,
                    max_text=INK, min_text=INK, note=INK, formula_weight="normal"),
}
_STEP_STYLE = {"palette": "original", "hatch": False}


def _pal():
    return STEP_PALETTES[_STEP_STYLE["palette"]]


def _kh(k):
    return STEP_HATCH[k] if _STEP_STYLE["hatch"] else ""


JOURNAL_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 7.0,
    "axes.linewidth": 0.6, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.1, "hatch.linewidth": 0.45, "xtick.major.width": 0.6, "xtick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "savefig.bbox": "standard", "savefig.pad_inches": 0.0,   # fixed canvas: the thesis style crops tightly, which would un-align subfigures
}

# (key, output file stem, row) -- row decides the canvas size so subfigures in a LaTeX row align exactly
STEP_PANELS = [("winners", "ehydra_step_1_winners", 0), ("receptive_field", "ehydra_step_2_receptive_field", 0),
               ("accumulate", "ehydra_step_3_accumulate", 1), ("window", "ehydra_step_4_window", 1)]


def _step_data(seed: int = 7):
    """One shared data set, so the individual panels and the combined figure are identical."""
    rng = np.random.RandomState(seed)
    T, u_star, d = 30, 14, 2
    max_w = rng.choice(4, T, p=[0.34, 0.22, 0.14, 0.30]); min_w = rng.choice(4, T, p=[0.10, 0.20, 0.48, 0.22])
    max_w[u_star], min_w[u_star] = 0, 2
    events = [(14, 2, 0, MAX_CONTRIBUTION), (14, 2, 2, MIN_CONTRIBUTION), (15, 2, 1, 0.016), (15, 2, 0, 0.009),
              (17, 1, 0, 0.010), (19, 1, 1, 0.008), (10, 1, 3, -0.007), (9, 2, 2, -0.004), (10, 2, 3, -0.004),
              (23, 1, 3, -0.004), (18, 1, 2, 0.007), (16, 1, 3, -0.004), (12, 1, 1, 0.005)]
    pos, neg, bars = np.zeros(T), np.zeros(T), []
    for (u, dd, k, c) in events:
        for tp in u + (np.arange(9) - 4) * dd:
            if 0 <= tp < T:
                base = pos if c >= 0 else neg
                bars.append((int(tp), c, k, base[tp])); base[tp] += c
    S = pos + neg; imp = np.abs(S); w = 7
    ts = int(np.argmax(np.convolve(imp, np.ones(w), mode="valid")))
    return dict(T=T, u=u_star, d=d, t=np.arange(T), tt=np.linspace(0, T - 1, 400), max_w=max_w, min_w=min_w,
                bars=bars, pos=pos, neg=neg, S=S, imp=imp, w=w, ts=ts)


_STEP_SCALE = [1.0]


def _fs(x):
    """Font size, scaled so that standalone panels (shown at ~0.48 of the text width) land at ~8 pt."""
    return x * _STEP_SCALE[0]


def _step_axes_clean(ax):
    ax.set_yticks([]); ax.spines["left"].set_visible(False)


def _draw_step_winners(ax, D):
    from matplotlib.patches import Rectangle
    P = _pal(); _step_axes_clean(ax); u, T = D["u"], D["T"]
    ax.plot(D["tt"], 2.15 + 0.55 * toy_series(D["tt"]), color=P["series"], linewidth=P["series_lw"])
    for arr, y in ((D["max_w"], 1.0), (D["min_w"], 0.25)):
        for i in range(T):
            ax.add_patch(Rectangle((i - 0.5, y - 0.2), 1.0, 0.4, facecolor=P["kernels"][arr[i]], edgecolor="white", linewidth=0.25, zorder=3))
    for y in (0.8, 0.05):
        ax.add_patch(Rectangle((u - 0.5, y), 1.0, 0.4, fill=False, edgecolor="black", linewidth=1.1, zorder=5))
    ax.text(-1.2, 1.0, "max", ha="right", va="center", fontsize=_fs(7), fontweight="bold")
    ax.text(-1.2, 0.25, "min", ha="right", va="center", fontsize=_fs(7), fontweight="bold")
    ax.plot([u, u], [-0.1, 2.9], color=MID, linewidth=0.6, linestyle="--", zorder=1)
    ax.text(u, 3.0, "$u$", ha="center", va="bottom", fontsize=_fs(7.5))
    ax.set_xlim(-6.5, T); ax.set_ylim(-0.3, 3.4); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)


def _draw_step_receptive_field(ax, D):
    P = _pal(); _step_axes_clean(ax); u, d, T = D["u"], D["d"], D["T"]
    taps = u + (np.arange(9) - 4) * d; yu = toy_series(np.array([u]))[0]
    ax.plot(D["tt"], toy_series(D["tt"]), color=P["series"], linewidth=P["series_lw"], zorder=2)
    ax.axvspan(taps.min() - 0.6, taps.max() + 0.6, ymin=0.40, ymax=1.0, color=P["shade"], alpha=P["shade_alpha_b"], zorder=0)
    for tp in taps:
        ax.plot([tp, tp], [-1.25, toy_series(np.array([tp]))[0]], color=P["stem"], linewidth=P["stem_lw"], alpha=P["stem_alpha"], zorder=1)
    ax.scatter(taps, toy_series(taps), color=P["tap"], s=13, zorder=4)
    ax.scatter([u], [yu], facecolors="white", edgecolors=P["tap"], s=32, linewidths=1.2, zorder=5)
    ax.text(u + 0.6, yu + 0.30, "$u$", fontsize=_fs(7.5), ha="left", color=P["tap"], fontweight=P["formula_weight"])
    ax.text(u, 1.62, f"$R(u)$: 9 taps, $d{{=}}{d}$", ha="center", fontsize=_fs(7), color=P["note"])
    ax.text(0.2, -1.75, "added to every tap of $R(u)$:", fontsize=_fs(6.9), color=INK)
    ax.text(0.2, -2.22, f"max:  $a\\,\\tilde w$ = {ACTIVATION} $\\times$ {ADJUSTED_MAX_WEIGHT} = {MAX_CONTRIBUTION:.4f}",
            fontsize=_fs(6.6), color=P["max_text"], fontweight=P["formula_weight"])
    ax.text(0.2, -2.69, f"min:  $\\tilde w$ = {ADJUSTED_MIN_WEIGHT}  (no activation)",
            fontsize=_fs(6.6), color=P["min_text"], fontweight=P["formula_weight"])
    ax.set_xlim(0, T - 1); ax.set_ylim(-3.0, 1.95); ax.spines["bottom"].set_position(("data", -1.25)); ax.set_xticks([])


def _draw_step_accumulate(ax, D):
    P = _pal(); _step_axes_clean(ax); T, pos, neg, S = D["T"], D["pos"], D["neg"], D["S"]
    for (tp, c, k, base) in D["bars"]:
        ax.bar(tp, c, bottom=base, width=0.8, facecolor=P["kernels"][k], edgecolor="white", hatch=_kh(k), linewidth=0.25, zorder=2)
    ax.plot(D["t"], S, color="black", linewidth=1.0, marker="o", markersize=2.0, zorder=5)
    ax.axhline(0, color=MID, linewidth=0.6, zorder=1)
    ax.text(T - 0.5, S.max() * 1.02, "$S_t$", ha="right", va="top", fontsize=_fs(8))
    ax.text(0.3, pos.max() * 0.98, "supports class", fontsize=_fs(6.6), color=MID, va="top")
    ax.text(T - 0.3, neg.min() * 1.08, "opposes class", fontsize=_fs(6.6), color=MID, va="top", ha="right")
    ax.set_xlim(-0.8, T); ax.set_ylim(neg.min() * 1.7, pos.max() * 1.12)
    ax.set_xlabel("time step $t$", fontsize=_fs(7), labelpad=2); ax.tick_params(axis="x", labelsize=_fs(6.8))


def _draw_step_window(ax, D):
    P = _pal(); _step_axes_clean(ax); T, imp, w, ts = D["T"], D["imp"], D["w"], D["ts"]
    ax.fill_between(D["t"], 0, imp, color=P["imp_fill"], alpha=P["imp_fill_alpha"], linewidth=0)
    ax.plot(D["t"], imp, color=P["imp_line"], linewidth=P["imp_lw"])
    ax.axvspan(ts - 0.5, ts + w - 0.5, color=P["shade"], alpha=P["shade_alpha_d"], zorder=0)
    ax.text(ts + (w - 1) / 2, imp.max() * 1.10, f"top window ($w{{=}}{w}$)", ha="center", va="bottom", fontsize=_fs(7), color=P["note"])
    ax.text(0.3, imp.max() * 0.92, "window is masked\nin the evaluation", ha="left", va="top", fontsize=_fs(6.6), color=MID)
    ax.set_xlim(-0.8, T); ax.set_ylim(0, imp.max() * 1.32)
    ax.set_xlabel("time step $t$", fontsize=_fs(7), labelpad=2); ax.tick_params(axis="x", labelsize=_fs(6.8))


_STEP_DRAW = {"winners": _draw_step_winners, "receptive_field": _draw_step_receptive_field,
              "accumulate": _draw_step_accumulate, "window": _draw_step_window}


def _step_legend(fig, y=0.0):
    from matplotlib.patches import Patch
    kc = _pal()["kernels"]
    fig.legend(handles=[Patch(facecolor=kc[i], edgecolor="white", hatch=_kh(i), label=f"$k_{{{i + 1}}}$") for i in range(4)],
               loc="lower center", ncol=4, fontsize=_fs(7), frameon=False, bbox_to_anchor=(0.5, y), handlelength=1.5, columnspacing=1.4)


def _save_both(fig, out_path: Path, tight: bool):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight") if tight else dict(bbox_inches=None)   # fixed canvas keeps subfigures aligned
    fig.savefig(out_path, dpi=300, **kw)
    fig.savefig(out_path.with_suffix(".pdf"), **kw)
    print(f"-> {out_path}  (+ .pdf)")
    plt.close(fig)


def plot_ehydra_steps(out_dir: Path, individual: bool = True, combined: bool = True, seed: int = 7,
                      palette: str = "original", hatch: bool = False):
    r""" Writes the four step panels as separate, title-free figures (individual=True) and/or one combined
        2x2 figure with panel letters (combined=True). Compose the individual panels in LaTeX with subfigures;
        titles belong in the \subcaption, and (c) carries the kernel legend. Same data for every output.
    """
    assert palette in STEP_PALETTES, f"palette must be one of {list(STEP_PALETTES)}"
    _STEP_STYLE.update(palette=palette, hatch=hatch)
    D = _step_data(seed)
    with plt.rc_context(JOURNAL_RC):
        if individual:
            _STEP_SCALE[0] = 1.18   # standalone panels are shrunk to ~0.95x in a two-column subfigure row
            for key, stem, row in STEP_PANELS:
                if row == 0:       # top row: no axis furniture needed
                    fig = plt.figure(figsize=(2.6, 2.0)); ax = fig.add_axes([0.03, 0.04, 0.96, 0.92])
                else:              # bottom row: room for tick labels, axis label and (in c) the kernel legend
                    fig = plt.figure(figsize=(2.6, 2.4)); ax = fig.add_axes([0.05, 0.31, 0.88, 0.66])
                _STEP_DRAW[key](ax, D)
                if key == "accumulate":
                    _step_legend(fig, y=0.0)
                _save_both(fig, out_dir / f"{stem}.png", tight=False)
        if combined:
            _STEP_SCALE[0] = 1.0
            fig = plt.figure(figsize=(5.0, 3.55))
            gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.12, height_ratios=[0.74, 1.0])
            for (key, _, _), letter, title, g in zip(STEP_PANELS, "abcd",
                    ["winners at every position $u$", "weight spread over $R(u)$", "winners add up to $S_t$", "$|S_t|$ and window selection"],
                    [gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1]]):
                ax = fig.add_subplot(g); _STEP_DRAW[key](ax, D)
                ax.set_title(rf"$\mathbf{{({letter})}}$  {title}", loc="left", fontsize=7.6, pad=4)
            _step_legend(fig, y=-0.06)
            _save_both(fig, out_dir / "ehydra_step_by_step.png", tight=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--palette", choices=["original", "journal"], default="original",
                        help="step figure colours: original (muted blue/green/red/purple + yellow) or journal (neutral + colour-blind-safe)")
    parser.add_argument("--hatch", action="store_true", help="add a hatch pattern per kernel (black-and-white-safe identity cue)")
    parser.add_argument("--steps", choices=["both", "individual", "combined"], default="both",
                        help="eHYDRA step figure: four standalone title-free panels (for LaTeX subfigures), one combined 2x2, or both")
    args = parser.parse_args()

    apply_thesis_style()
    out_dir = Path(args.out_dir)

    plot_receptive_field_contribution(out_dir / "receptive_field_contribution.png")
    plot_saliency_map_assembly(out_dir / "saliency_map_assembly.png")
    plot_kernel_competition_mechanism(out_dir / "kernel_competition_mechanism.png")
    plot_group_kernel_structure(out_dir / "group_kernel_structure.png")
    plot_signed_vs_absolute_saliency(out_dir)
    plot_window_selection_mechanism(out_dir / "window_selection_mechanism.png")
    plot_ehydra_steps(out_dir, individual=args.steps in ("both", "individual"), combined=args.steps in ("both", "combined"),
                      palette=args.palette, hatch=args.hatch)


if __name__ == "__main__":
    main()