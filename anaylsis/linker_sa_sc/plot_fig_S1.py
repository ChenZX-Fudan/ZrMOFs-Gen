"""Figure S1: SAscore and SCscore histograms for the 318 linkers.

Style matches Fig_S2_linker_vs_CoreMOF2019_318 (Arial, 9 pt base, 10 pt bold axis
labels, 1 pt spines, 11 pt bold panel labels).
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.labelweight': 'bold',
    'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'axes.linewidth': 1.0,
    'axes.edgecolor': 'black',
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 600,
    'figure.dpi': 150,
})

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("ZRMOFS_GEN_SA_SC_CSV", HERE / "ligand_sa_sc.csv"))
OUT = HERE / "figures" / "Fig_S1_SA_SC"
OUT.parent.mkdir(parents=True, exist_ok=True)

BLUE = '#0e7490'
TEAL = '#5b7185'
ORANGE = '#b45309'

sa = pd.read_csv(SRC)
d = sa[sa.status.astype(str).str.lower().str.startswith('ok')].reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.45))

specs = [
    ('sa_score', 'SAscore', 'Synthetic accessibility', BLUE, np.arange(1.0, 4.61, 0.2)),
    ('sc_score', 'SCscore', 'Synthetic complexity', TEAL, np.arange(1.4, 4.81, 0.2)),
]

for ax, (col, xlabel, title, color, bins) in zip(axes, specs):
    v = d[col].values
    ax.hist(v, bins=bins, color=color, edgecolor='white', linewidth=0.6, alpha=0.95)
    med = float(np.median(v))
    ax.axvline(med, color=ORANGE, linestyle=(0, (4, 3)), linewidth=1.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.set_title(title, pad=5)
    ax.set_xlim(bins[0], bins[-1])
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.06)
    ax.annotate('median %.2f' % med, xy=(med, top * 1.01), xytext=(5, 0),
                textcoords='offset points', color=ORANGE, fontsize=8.5,
                va='top', ha='left')
    ax.grid(axis='y', alpha=0.3, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
        sp.set_color('black')

fig.tight_layout(pad=0.5)
fig.subplots_adjust(wspace=0.30, top=0.90)

fig.canvas.draw()
for a, lab in zip(axes, ['(a)', '(b)']):
    bb = a.yaxis.label.get_window_extent()
    x_lab = a.transAxes.inverted().transform((bb.x0, bb.y0))[0]
    a.text(x_lab, 1.035, lab, transform=a.transAxes, fontsize=11, fontweight='bold',
           ha='left', va='bottom')

for ext in ('png', 'pdf'):
    fig.savefig(f'{OUT}.{ext}', bbox_inches='tight')

print('n =', len(d))
print('SA  mean %.3f  sd %.3f  median %.3f  min %.2f  max %.2f'
      % (d.sa_score.mean(), d.sa_score.std(ddof=1), d.sa_score.median(),
         d.sa_score.min(), d.sa_score.max()))
print('SC  mean %.3f  sd %.3f  median %.3f  min %.2f  max %.2f'
      % (d.sc_score.mean(), d.sc_score.std(ddof=1), d.sc_score.median(),
         d.sc_score.min(), d.sc_score.max()))
