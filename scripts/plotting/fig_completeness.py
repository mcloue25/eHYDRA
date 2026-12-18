''' Figure: completeness. Sum of each map against (decision score - intercept) for held-out series, one point per series, over several UCR datasets.
eHYDRA-exact lies on the identity line (relative error ~1e-7); eHYDRA-lin does not (it ignores the scaler's square root and zero mask).

Run from the repo root:   python scripts/figures/fig_completeness.py [--datasets-per-cluster 3] [--max-samples-per-dataset 20]
Writes outputs/figures/fig_completeness.{pdf,png} and outputs/figures/fig_completeness.csv. Uses the same dataset selection flags as the review_response scripts.
'''
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts/review_response'); sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import *
from _common import add_common_args, fit_hydra, get_device, resolve_datasets
from classes.design_space import Spec, explain_specs

ap = argparse.ArgumentParser(); add_common_args(ap, 'outputs/figures', max_samples=20); ap.set_defaults(datasets_per_cluster=3)
args = ap.parse_args()
device = get_device(args)
datasets = resolve_datasets(args)
sp_x, sp_l = Spec(weight='contrib', edge='renorm'), Spec()
rows = []
for k, ds in enumerate(datasets, 1):
    try:
        model, (xtr, ytr, xte, yte) = fit_hydra(ds, args.seed, device)
        xte = np.asarray(xte, dtype=np.float32).reshape(len(xte), -1)
        n = min(args.max_samples_per_dataset, len(xte))
        _, info = explain_specs(model, xte[:n], [sp_x, sp_l], seed=args.seed, return_target=True)
        for name, sp in (('exact', sp_x), ('lin', sp_l)):
            for tot, tg in zip(info['total'][sp], info['target']):
                rows.append(dict(dataset=ds, method=name, total=float(tot), target=float(tg)))
        print(f'[{k}/{len(datasets)}] {ds}', flush=True)
    except Exception as e:                                                                # noqa: BLE001
        print(f'[{k}/{len(datasets)}] {ds}: skipped ({e})')
df = pd.DataFrame(rows); Path(args.output_dir).mkdir(parents=True, exist_ok=True); df.to_csv(f'{args.output_dir}/fig_completeness.csv', index=False)

fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.1), gridspec_kw={'wspace': 0.28})
for ax, (name, col, lab) in zip(axs, [('exact', BLUE, 'eHYDRA-exact'), ('lin', VIOLET, 'eHYDRA-lin')]):
    d = df[df.method == name]
    lim = max(np.abs(d.target).max(), np.abs(d.total).max()) * 1.08        # per-panel limits so no point is clipped
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.scatter(d.target, d.total, s=7, color=col, alpha=0.55, lw=0, zorder=2)
    r = np.corrcoef(d.total, d.target)[0, 1]; rel = np.median(np.abs(d.total - d.target) / (np.abs(d.target) + 1e-6))
    ax.text(0.04, 0.96, f'$r$ = {r:.3f}\nmedian rel. error = {rel:.1e}', transform=ax.transAxes, va='top', fontsize=7.5, color=INK2)
    ax.set_title(lab, loc='left', fontsize=8.5); ax.set_xlabel('decision score $-$ intercept'); ax.set_aspect('equal')
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
axs[0].set_ylabel('sum of the map, $\\Sigma_t\\, S_t$'); panel(axs[0], '(a)'); panel(axs[1], '(b)')
save(fig, 'fig_completeness', args.output_dir)
