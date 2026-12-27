# -*- coding: utf-8 -*-
"""Canonical synthetic additive-target figure (Table S8): v(im) and v(ex) only.

Reads 04_synthetic/runs/equal_weight_ablation_summary.csv (300 epochs, seeds
42/43/44) and writes Fig4_additive_target.{pdf,png,svg,eps} to figures/.
"""
import csv
import os

import matplotlib as mpl
mpl.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, '04_synthetic', 'runs',
                    'equal_weight_ablation_summary.csv')
OUT = HERE

C_IM, C_EX = '#1f6fb4', '#c94a4a'
C_GRID, C_FILL = '#cccccc', '#eef2f7'

mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.labelsize': 7, 'legend.fontsize': 6.0, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})

rows = list(csv.DictReader(open(BASE, encoding='utf-8')))
by = {}
for r in rows:
    by.setdefault(r['model'], {})[int(r['K'])] = (float(r['mean']), float(r['sd']))
K = sorted(by['v(im)'])
im = np.array([by['v(im)'][k][0] for k in K])
im_sd = np.array([by['v(im)'][k][1] for k in K])
ex = np.array([by['v(ex)'][k][0] for k in K])
ex_sd = np.array([by['v(ex)'][k][1] for k in K])

fig, ax = plt.subplots(figsize=(3.35, 2.55))
x = np.arange(len(K))
ax.fill_between(x, ex, im, color=C_FILL, zorder=0, label='_nolegend_')
ax.errorbar(x, im, yerr=im_sd, color=C_IM, marker='o', ms=3.4, lw=1.2,
            capsize=1.6, elinewidth=0.6, zorder=3, label='v(im)')
ax.errorbar(x, ex, yerr=ex_sd, color=C_EX, marker='s', ms=3.2, lw=1.2,
            mfc='white', mew=0.9, capsize=1.6, elinewidth=0.6, zorder=3,
            label='v(ex)')
ax.axhline(0, color='#bbbbbb', lw=0.5, ls=':', zorder=1)

for i in range(len(K)):
    ax.annotate('%.4f' % im[i], (x[i], im[i]), xytext=(0, 5),
                textcoords='offset points', fontsize=5.4, color=C_IM,
                ha='center', va='bottom', zorder=5,
                path_effects=[pe.withStroke(linewidth=2.0, foreground='white')])
    ax.annotate('%.4f' % ex[i], (x[i], ex[i]), xytext=(0, -9),
                textcoords='offset points', fontsize=5.4, color=C_EX,
                ha='center', va='top', zorder=5,
                path_effects=[pe.withStroke(linewidth=2.0, foreground='white')])

ax.set_xticks(x)
ax.set_xticklabels([str(k) for k in K])
ax.set_xlabel('components in the test mixture, $K$')
ax.set_ylabel('$R^2$ (exactly additive target)')
ax.set_ylim(0.70, 1.045)
ax.set_xlim(-0.35, len(K) - 0.65)
ax.yaxis.set_major_locator(MultipleLocator(0.05))
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color=C_GRID, lw=0.4, ls=':', zorder=0)
ax.set_axisbelow(True)
ax.legend(loc='lower left', handletextpad=0.5, labelspacing=0.25,
          handlelength=1.8, borderaxespad=0.3)
os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'svg', 'eps'):
    fig.savefig(os.path.join(OUT, 'Fig4_additive_target.%s' % ext))
fig.savefig(os.path.join(OUT, 'Fig4_additive_target.png'), dpi=400)
plt.close(fig)
print('wrote', os.path.join(OUT, 'Fig4_additive_target.{pdf,png,svg,eps}'))
