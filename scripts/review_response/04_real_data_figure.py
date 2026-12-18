''' 04_real_data_figure.py -- Point 4: a real-data eHYDRA saliency figure for the MAIN text (the paper currently has none; GunPoint lives in the appendix).

For each chosen dataset it takes one correctly classified test series and draws
    row 1  the series coloured by |saliency| (dark = important), the top-10% window shaded, and the series after masking that window (dashed),
    row 2  the SIGNED saliency, oriented so that positive = evidence for the predicted class (red) and negative = evidence against it (blue).
No in-figure title (journal rule); the dataset and the prediction change are small in-axes annotations that you can switch off with --no-annotations.

Default datasets: one per morphology cluster -- ACSF1 (high-frequency), GunPoint (smooth), ItalyPowerDemand (short/rough), PickupGestureWiimoteZ (spiky).
By default the series is the first correct test series of the most common class; use --sample-index to choose, or --pick-flip to prefer a series
whose prediction FLIPS when the top window is masked (more instructive, but say in the caption that it was chosen that way).

OUTPUT  outputs/review_response/04_figure/  real_data_saliency.pdf / .png, caption_suggestion.txt, chosen_samples.csv

Usage:  python scripts/review_response/04_real_data_figure.py
        python scripts/review_response/04_real_data_figure.py --datasets GunPoint Coffee --fraction 0.10 --pick-flip
'''
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import add_common_args, banner, cluster_map, fit_hydra, get_device, out_dir, save_text  # noqa: E402

DEFAULT = ["ACSF1", "GunPoint", "ItalyPowerDemand", "PickupGestureWiimoteZ"]
CLUSTER = {0: "high-frequency", 1: "smooth", 2: "short/rough", 3: "spiky"}


def choose(model, X, y, preds, frac, sample_index, pick_flip, explain_batch, select_window, mean_perturb):
    correct = np.where(preds == y)[0]
    if sample_index is not None:
        return int(sample_index)
    if len(correct) == 0:
        raise RuntimeError("no correctly classified series")
    classes, counts = np.unique(y[correct], return_counts=True)
    major = classes[counts.argmax()]
    pool = [i for i in correct if y[i] == major] or list(correct)
    if not pick_flip:
        return int(pool[0])
    from classes.fast_eval import FastScorer
    sc = FastScorer(model)
    for i in pool[:40]:
        S = explain_batch(model, X[i][None])[0]
        m = select_window(np.abs(S), frac, "top")
        if int(sc.predict(mean_perturb(X[i], m)[None])[0]) != int(preds[i]):
            return int(i)
    return int(pool[0])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    sal_cmap = LinearSegmentedColormap.from_list("saliency", ["#c9c9c9", "#7b5ea7", "#1b0f5c"])   # grey (unimportant) -> deep purple (important); visible on white
    from classes.fast_eval import FastScorer
    from classes.fast_projection import explain_batch
    from utils.explainability import select_contiguous_window
    from utils.perturbation import get_perturbation

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, "outputs/review_response/04_figure")
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--sample-index", type=int, default=None)
    ap.add_argument("--pick-flip", action="store_true")
    ap.add_argument("--no-annotations", action="store_true")
    ap.add_argument("--width-per-panel", type=float, default=3.0)
    args = ap.parse_args()
    device = get_device(args); od = out_dir(args); clusters = cluster_map(args)
    datasets = args.datasets or DEFAULT
    banner(f"04 real-data figure | {datasets} | device {device}")
    mean_perturb = get_perturbation("global_mean")
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False})
    n = len(datasets)
    fig, axes = plt.subplots(2, n, figsize=(args.width_per_panel * n, 4.2), squeeze=False)
    chosen, notes = [], []
    for j, ds in enumerate(datasets):
        model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
        sc = FastScorer(model); preds = sc.predict(xte)
        i = choose(model, xte, yte, preds, args.fraction, args.sample_index, args.pick_flip, explain_batch, select_contiguous_window, mean_perturb)
        x = xte[i].astype(np.float32); L = len(x)
        S = explain_batch(model, x[None])[0]
        binary = len(np.asarray(model.classifier.classes_)) == 2
        orient = (1.0 if preds[i] == 1 else -1.0) if binary else 1.0
        S_or = S * orient
        mask = select_contiguous_window(np.abs(S), args.fraction, "top")
        xm = mean_perturb(x, mask); pm = int(sc.predict(xm[None])[0])
        t = np.arange(L)
        a0, a1 = axes[0, j], axes[1, j]
        imp = np.abs(S); imp = (imp - imp.min()) / (imp.max() - imp.min() + 1e-12)
        pts = np.array([t, x]).T.reshape(-1, 1, 2); segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=sal_cmap, array=0.5 * (imp[:-1] + imp[1:]), linewidth=1.6); a0.add_collection(lc)
        a0.plot(t, xm, color="0.6", lw=0.9, ls="--"); a0.set_xlim(0, L - 1); a0.set_ylim(min(x.min(), xm.min()) - 0.1 * np.ptp(x), max(x.max(), xm.max()) + 0.1 * np.ptp(x))
        w = np.where(mask)[0]; a0.axvspan(w[0], w[-1], color="#f4c542", alpha=0.25, lw=0); a1.axvspan(w[0], w[-1], color="#f4c542", alpha=0.25, lw=0)
        a1.fill_between(t, 0, S_or, where=S_or >= 0, color="#c0392b", lw=0, alpha=0.85); a1.fill_between(t, 0, S_or, where=S_or < 0, color="#2c6fbb", lw=0, alpha=0.85)
        a1.axhline(0, color="k", lw=0.5); a1.set_xlim(0, L - 1); a0.set_xticks([]); a1.set_xlabel("time step")
        if j == 0:
            a0.set_ylabel("value"); a1.set_ylabel("signed saliency")
        letter = chr(ord("a") + j)
        a0.text(-0.02, 1.04, f"({letter})", transform=a0.transAxes, fontweight="bold", va="bottom")
        if not args.no_annotations:
            cname = CLUSTER.get(clusters.get(ds, -1), "")
            a0.text(0.99, 0.97, f"{ds}" + (f" ({cname})" if cname else "") + f"\npred {int(preds[i])} -> {pm} when masked", transform=a0.transAxes, ha="right", va="top", fontsize=6.5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.8", alpha=0.85))
        chosen.append({"dataset": ds, "sample_index": i, "true_label": int(yte[i]), "pred": int(preds[i]), "pred_after_top_mask": pm, "flipped": int(pm != preds[i]), "length": L})
        notes.append(f"({letter}) {ds}")
        print(f"  {ds}: series {i}, pred {int(preds[i])} -> {pm} after masking the top {int(100 * args.fraction)}% window")
    fig.subplots_adjust(left=0.06, right=0.925, top=0.93, bottom=0.12, wspace=0.28, hspace=0.12)
    cax = fig.add_axes([0.94, 0.55, 0.012, 0.33]); cb = fig.colorbar(lc, cax=cax); cb.set_label("|saliency| (normalised)")
    fig.savefig(od / "real_data_saliency.pdf"); fig.savefig(od / "real_data_saliency.png", dpi=220); plt.close(fig)
    pd.DataFrame(chosen).to_csv(od / "chosen_samples.csv", index=False)
    pick = "chosen so that masking changes the prediction" if args.pick_flip else "the first correctly classified series of the most frequent class"
    cap = (f"eHYDRA saliency on real data. Each panel shows one correctly classified test series ({pick}) from a different morphology cluster: " + "; ".join(notes) + ". "
           f"Top: the series coloured by |saliency| (dark = more important), the top-{int(100 * args.fraction)}\\% window shaded, and the series with that window replaced by the series mean (dashed). "
           "Bottom: signed saliency, positive (red) supporting and negative (blue) opposing the predicted class.")
    save_text(od / "caption_suggestion.txt", cap + "\n")
    print(f"\nFigure: {od / 'real_data_saliency.pdf'}\nIn LaTeX:  \\includegraphics[width=\\linewidth]{{real_data_saliency.pdf}}   (flatten the path before upload)")


if __name__ == "__main__":
    main()
