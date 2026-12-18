''' Figure: eHYDRA-exact versus eHYDRA-lin on the same series (ArrowHead with an injected, class-dependent burst).

Rows: the series; the exact map; the linear map; the running sum of each map against the quantity the exact map must reach (decision score - intercept).
The exact map's running sum ends on the dashed line (completeness); the linear map's does not.

Run from the repo root:   python scripts/figures/fig_exact_vs_lin.py [--seed 811] [--dataset ArrowHead]
Writes outputs/figures/fig_exact_vs_lin.{pdf,png}. Needs classes/design_space.py and scripts/review_response/18_groundtruth_real_and_second_model.py.
'''
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, torch
import matplotlib.pyplot as plt
sys.path.insert(0, '.'); sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import *
from classes.models.hydra_explainable import HydraModelExplainable
from classes.design_space import Spec, explain_specs

ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='ArrowHead'); ap.add_argument('--seed', type=int, default=811); ap.add_argument('--device', default='cpu')
a = ap.parse_args()
spec = importlib.util.spec_from_file_location('g18', 'scripts/review_response/18_groundtruth_real_and_second_model.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

pool = g.load_pool(a.dataset)
X, y, Phi = g.inject_real(pool, 300, a.seed, 0.2, 2.0, 2.0, 6.0)
Xtr, ytr, Xte, yte, Pte = g.split(X, y, Phi, a.seed)
m = HydraModelExplainable(input_dim=X.shape[1], seed=a.seed, device=torch.device(a.device)); m.fit(Xtr, ytr)
pred = m.predict(Xte); ok = np.where(pred == yte)[0]
idx = [[i for i in ok if yte[i] == 1][3], [i for i in ok if yte[i] == 0][3]]          # one series per class
sp_x, sp_l = Spec(weight='contrib', edge='renorm'), Spec()
maps, info = explain_specs(m, Xte[idx], [sp_x, sp_l], seed=a.seed, return_target=True)
target = info['target']                                                                  # decision score - intercept, predicted class
t = np.arange(Xte.shape[1])

fig, axs = plt.subplots(4, 2, figsize=(7.1, 5.6), sharex=True, gridspec_kw={'height_ratios': [1.2, 1, 1, 1.25], 'hspace': 0.4, 'wspace': 0.2})
titles = ['Class 1: six-cycle burst', 'Class 0: two-cycle burst']
for c, i in enumerate(idx):
    band = np.where(Pte[i] != 0)[0]
    ax = axs[0, c]; ax.plot(t, Xte[i], color=INK, lw=0.9); ax.axvspan(band[0], band[-1], color=BLUE, alpha=0.12, lw=0); ax.set_yticks([]); ax.set_title(titles[c], fontsize=8.5, loc='left')
    for r, (name, sp, col) in enumerate([('eHYDRA-exact', sp_x, BLUE), ('eHYDRA-lin', sp_l, VIOLET)], 1):
        s = maps[sp][c]; sc = np.abs(s).max() + 1e-12; ax = axs[r, c]
        ax.axvspan(band[0], band[-1], color=BLUE, alpha=0.12, lw=0); ax.axhline(0, color=INK2, lw=0.4)
        ax.fill_between(t, 0, np.clip(s, 0, None) / sc, color=col, lw=0); ax.fill_between(t, 0, np.clip(s, None, 0) / sc, color=col, lw=0, alpha=0.55)
        ax.set_yticks([]); ax.set_ylim(-1.12, 1.12)
        ax.text(0.01, 0.95, f'sum of map = {s.sum():.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color=INK2)
        if c == 0: ax.set_ylabel(name, rotation=0, ha='right', va='center', labelpad=4, fontsize=7.5)
    ax = axs[3, c]
    ax.axhline(target[c], color=INK, lw=0.8, ls=(0, (4, 3))); ax.axhline(0, color=INK2, lw=0.4)
    ax.plot(t, np.cumsum(maps[sp_x][c]), color=BLUE, lw=1.4, label='eHYDRA-exact'); ax.plot(t, np.cumsum(maps[sp_l][c]), color=VIOLET, lw=1.4, label='eHYDRA-lin')
    ax.text(0.30, target[c], 'score $-$ intercept', transform=ax.get_yaxis_transform(), fontsize=7, color=INK, ha='left', va='bottom')
    ax.set_xlabel('time step')
    if c == 0:
        ax.set_ylabel('running sum', rotation=0, ha='right', va='center', labelpad=4, fontsize=7.5); ax.legend(frameon=False, loc='upper left', fontsize=7)
axs[0, 0].set_ylabel('series', rotation=0, ha='right', va='center', labelpad=4, fontsize=7.5)
fig.text(0.5, 0.005, 'Shaded band: injected burst. Maps are signed and scaled per row. The dashed line is the decision score minus the intercept; only the exact map reaches it.',
         ha='center', fontsize=7, color=INK2)
save(fig, 'fig_exact_vs_lin')
