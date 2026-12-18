''' Shared plotting style for the paper figures (validated palette, vector PDF + PNG). '''
import matplotlib as mpl
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7,
                     'ytick.major.width': 0.7, 'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b', 'xtick.color': '#52514e',
                     'ytick.color': '#52514e', 'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff', 'pdf.fonttype': 42, 'savefig.dpi': 300, 'axes.grid': False})
BLUE, ORANGE, VIOLET, GREY, INK, INK2 = '#2a78d6', '#eb6834', '#6250d6', '#8b8a84', '#0b0b0b', '#52514e'


def panel(ax, t):
    ax.text(-0.02, 1.06, t, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='right')


def save(fig, stem, outdir='outputs/figures'):
    import os
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f'{outdir}/{stem}.pdf', bbox_inches='tight'); fig.savefig(f'{outdir}/{stem}.png', bbox_inches='tight')
    print(f'wrote {outdir}/{stem}.pdf and .png')
