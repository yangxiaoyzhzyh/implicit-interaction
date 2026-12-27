# -*- coding: utf-8 -*-
"""Figure: per-K deviation of v(ex) CLS attention weights from mole fractions.

Synthetic exactly-additive target (add_pair, lambda=0), same protocol as
04_synthetic/scripts/synth_routes.py: 5000 training mixtures (K in {1,2}),
2000 test mixtures per K in {3,5,10,20}, 300 epochs, Adam lr 1e-3, batch 256,
3 seeds (42,43,44). Effective weights alpha_i are the normalized last-layer
CLS attention paid to each component token (average over heads, then
renormalized over active component tokens to sum to one).

For each K we plot alpha_i - w_i against w_i (hexbin density + quantile-binned
mean with s.e.m.) and report the mean total-variation deviation
TV = 1/2 * sum_i |alpha_i - w_i| (mean +/- sample s.d. across seeds).
"""
import csv
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, '04_synthetic', 'scripts'))
from synth_routes import DIM, TEST_KS, TRAIN_KS, Generator, Vw, r2  # noqa: E402

SEEDS = [42, 43, 44]
EPOCHS = 300
N_TRAIN = 5000
N_TEST = 2000
BATCH = 256


def train_vw(seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = Generator('add_pair', seed=1000 + seed)
    Xtr, Wtr, Mtr, ytr = gen.sample(N_TRAIN, TRAIN_KS, 0.0)
    ym, ys = ytr.mean(), ytr.std()
    ytr_n = (ytr - ym) / ys
    torch.manual_seed(seed)
    model = Vw().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = len(Xtr)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            Xb = Xtr[idx].to(device)
            Wb = Wtr[idx].to(device)
            Mb = Mtr[idx].to(device)
            yb = ytr_n[idx].to(device)
            opt.zero_grad()
            loss = F.mse_loss(model(Xb, Wb, Mb), yb)
            loss.backward()
            opt.step()
    te = {k: gen.sample(N_TEST, (k,), 0.0) for k in TEST_KS}
    return model, te, ym, ys


def attn_weights(model, X, W, M):
    """Normalized CLS -> component attention, average over heads (one layer)."""
    n = X.shape[0]
    tok = torch.cat([X, W.unsqueeze(-1)], dim=-1)
    h = model.emb(tok)
    h = torch.cat([model.cls.expand(n, -1, -1), h], dim=1)
    pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=X.device), ~M],
                    dim=1)
    layer = model.enc.layers[0]
    _, aw = layer.self_attn(h, h, h, key_padding_mask=pad,
                            need_weights=True, average_attn_weights=True)
    alpha = aw[:, 0, 1:]                       # [n, Kmax]; padded are zero
    alpha = alpha / alpha.sum(1, keepdim=True).clamp_min(1e-9)
    return alpha


def bin_stats(w, r, n_bins=12):
    """Quantile-binned mean residual and standard error; returns (x, mean, sem)."""
    q = np.quantile(w, np.linspace(0, 1, n_bins + 1))
    q = np.unique(q)
    xs, ms, es = [], [], []
    for a, b in zip(q[:-1], q[1:]):
        mask = (w >= a) & (w <= b if b == q[-1] else w < b)
        if mask.sum() < 5:
            continue
        rr = r[mask]
        xs.append(float(w[mask].mean()))
        ms.append(float(rr.mean()))
        es.append(float(rr.std(ddof=1) / np.sqrt(len(rr))))
    return np.array(xs), np.array(ms), np.array(es)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(8)
    print(f'device={device} seeds={SEEDS} epochs={EPOCHS}', flush=True)
    data = {k: {'w': [], 'r': [], 'tv': []} for k in TEST_KS}
    t0 = time.time()
    for seed in SEEDS:
        model, te, ym, ys = train_vw(seed, device)
        model.eval()
        line = []
        with torch.no_grad():
            for k in TEST_KS:
                X, W, M, y = te[k]
                X = X.to(device); W = W.to(device); M = M.to(device)
                alpha = attn_weights(model, X, W, M).cpu().numpy()
                w = W.cpu().numpy()
                m = M.cpu().numpy()
                r = alpha - w
                # total variation per mixture, over active components only
                tv = 0.5 * (np.abs(r) * m).sum(1)
                data[k]['w'].append(w[m])
                data[k]['r'].append(r[m])
                data[k]['tv'].append(tv)
                line.append(f'K={k}:TV={tv.mean():.3f}')
        print(f'  seed {seed}: ' + '  '.join(line) + f'  [{time.time()-t0:.0f}s]',
              flush=True)

    # save underlying summary for inspection (not shown in figure)
    with open(os.path.join(ROOT, '04_synthetic', 'runs',
                           'attention_deviation_stats.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['K', 'seed', 'tv_mean', 'tv_sd_over_mixtures', 'alpha_mean', 'w_mean'])
        for k in TEST_KS:
            for s, tv in zip(SEEDS, data[k]['tv']):
                w.writerow([k, s, f'{tv.mean():.5f}', f'{tv.std(ddof=1):.5f}',
                            '', ''])

    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8.0, 'axes.linewidth': 0.6,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.labelsize': 8.0,
    })
    fig, axes = plt.subplots(2, 2, figsize=(5.1, 3.95), sharex=True, sharey=True)
    axes = axes.ravel()
    all_r = np.concatenate([np.concatenate(data[k]['r']) for k in TEST_KS])
    lo, hi = np.quantile(all_r, [0.005, 0.995])
    pad = 0.05 * (hi - lo)
    ylim = (lo - pad, hi + pad)

    for ax, k in zip(axes, TEST_KS):
        w = np.concatenate(data[k]['w'])
        r = np.concatenate(data[k]['r'])
        tv = np.array([x.mean() for x in data[k]['tv']])
        tv_sd = float(tv.std(ddof=1))
        hb = ax.hexbin(w, r, gridsize=42, extent=(0, 1, ylim[0], ylim[1]),
                       cmap='Blues', bins='log', mincnt=1, linewidths=0, alpha=0.9)
        bx, by, be = bin_stats(w, r, n_bins=12)
        ax.errorbar(bx, by, yerr=be, fmt='o-', color='#b03a2e', ms=2.3, lw=0.9,
                    elinewidth=0.8, capsize=0, zorder=4,
                    label='binned mean $\\pm$ s.e.m.')
        ax.axhline(0, color='0.15', ls='--', lw=0.9)
        ax.set_title(f'$K={k}$   TV $= {tv.mean():.3f} \\pm {tv_sd:.3f}$', pad=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.18, lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(loc='upper right', fontsize=6.2, frameon=False, handlelength=1.6,
                  borderaxespad=0.3)
    axes[2].set_xlabel('mole fraction $w_i$')
    axes[3].set_xlabel('mole fraction $w_i$')
    axes[0].set_ylabel('$\\alpha_i - w_i$')
    axes[2].set_ylabel('$\\alpha_i - w_i$')
    fig.tight_layout(pad=0.25)
    png = os.path.join(HERE, 'Fig_attention_deviation.png')
    pdf = os.path.join(HERE, 'Fig_attention_deviation.pdf')
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    print(f'saved {png}\nsaved {pdf}', flush=True)


if __name__ == '__main__':
    main()
