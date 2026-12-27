# -*- coding: utf-8 -*-
"""Synthetic test: fixed first-order aggregation + learnable extra weights.

Target: add_pair, lambda=0 (purely additive); optional Gaussian noise is added
to training labels only (test labels stay clean). Train K in {1, 2}; test K in
{3, 5, 10, 20}; 5 seeds (42..46); 300 epochs, Adam lr 1e-3, batch 256,
n_train=5000, n_test=2000 per K. Same protocol as synth_routes.py / the
equal-weight ablation.

Models:
  fixed          : z = sum_i w_i * v_i                         (original v(im))
  extra_add      : z = sum_i (w_i + scale * score_i) * v_i    (unnormalised residual)
  extra_mulnorm  : alpha_i proportional to w_i * exp(scale * score_i), sum_i alpha_i = 1
The score MLP consumes [v_i, w_i]; extra scale is initialised to exactly 0.

Writes the per-seed rows (noises 0.0, 0.1, 0.2 by default) to
runs/fixed_extra_weights.csv and the mean/s.d./range summaries to
runs/fixed_extra_weights_summary.csv; paper Table S10, bottom rows.

Also records deviation of effective weights from w:
  delta_l1       = mean_over_mixtures sum_i |alpha_i - w_i|
  delta_mean_abs = mean_over_active_components |alpha_i - w_i|
  alpha_sum_mean = mean_over_mixtures sum_i alpha_i
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from synth_routes import Generator, Vp, r2, n_params, DIM, TRAIN_KS, TEST_KS

HERE = os.path.dirname(os.path.abspath(__file__))


class FixedPlusExtra(nn.Module):
    def __init__(self, d=DIM, hid=120, score_hid=64, mode='add'):
        super().__init__()
        self.mode = mode
        self.E = nn.Sequential(nn.Linear(d, hid), nn.ReLU(),
                               nn.Linear(hid, hid), nn.ReLU())
        self.score = nn.Sequential(
            nn.Linear(hid + 1, score_hid), nn.ReLU(),
            nn.Linear(score_hid, 1))
        self.scale = nn.Parameter(torch.zeros(1))
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(),
                                  nn.Linear(hid, 1))

    def weights(self, W, V, M):
        m = M.float()
        raw = self.score(torch.cat([V, W.unsqueeze(-1)], dim=-1)).squeeze(-1)
        delta = self.scale * raw * m
        if self.mode == 'add':
            alpha = (W + delta) * m
        elif self.mode == 'mulnorm':
            alpha = W * torch.exp(delta) * m
            alpha = alpha / alpha.sum(1, keepdim=True).clamp_min(1e-9)
        else:
            raise ValueError(self.mode)
        return alpha

    def forward(self, X, W, M, return_stats=False):
        V = self.E(X)
        alpha = self.weights(W, V, M)
        z = (alpha.unsqueeze(-1) * V).sum(1)
        y = self.head(z).squeeze(-1)
        if not return_stats:
            return y
        m = M.float()
        diff = (alpha - W).abs() * m
        l1 = diff.sum(1)                      # sum_i |alpha_i - w_i| per mixture
        mean_abs = diff.sum() / m.sum().clamp_min(1)
        asum = alpha.sum(1)
        return y, l1, mean_abs, asum


def run_seed(seed, noise, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = Generator('add_pair', seed=1000 + seed)
    Xtr, Wtr, Mtr, ytr = gen.sample(args.n_train, TRAIN_KS, 0.0)
    te = {k: gen.sample(args.n_test, (k,), 0.0) for k in TEST_KS}
    ym, ys = ytr.mean(), ytr.std()
    ytr_n = (ytr - ym) / ys
    if noise > 0:
        g = torch.Generator().manual_seed(seed + 7)
        ytr_n = ytr_n + noise * torch.randn(len(ytr_n), generator=g)
    te_n = {k: ((t[3] - ym) / ys, t) for k, t in te.items()}

    arm_builders = {
        'fixed': lambda: Vp(),
        'extra_add': lambda: FixedPlusExtra(mode='add'),
        'extra_mulnorm': lambda: FixedPlusExtra(mode='mulnorm'),
    }
    out = {}
    for name, build in arm_builders.items():
        torch.manual_seed(seed)
        model = build().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        n = Xtr.shape[0]
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                Xb = Xtr[idx].to(device)
                Wb = Wtr[idx].to(device)
                Mb = Mtr[idx].to(device)
                yb = ytr_n[idx].to(device)
                opt.zero_grad()
                loss = F.mse_loss(model(Xb, Wb, Mb), yb)
                loss.backward()
                opt.step()
        model.eval()
        res = {}
        with torch.no_grad():
            for k in TEST_KS:
                yn, (X, W, M, _) = te_n[k]
                X, W, M = X.to(device), W.to(device), M.to(device)
                if name == 'fixed':
                    p = model(X, W, M)
                    l1 = torch.zeros(len(X), device=device)
                    mean_abs = torch.tensor(0.0, device=device)
                    asum = W.sum(1)
                else:
                    p, l1, mean_abs, asum = model(X, W, M, return_stats=True)
                res[k] = dict(
                    R2=float(r2(p.cpu(), yn)),
                    delta_l1=float(l1.mean().cpu()),
                    delta_mean_abs=float(mean_abs.cpu()),
                    alpha_sum_mean=float(asum.mean().cpu()),
                )
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    ap.add_argument('--noises', type=float, nargs='+', default=[0.0, 0.1, 0.2])
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--n-train', type=int, default=5000)
    ap.add_argument('--n-test', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'runs', 'fixed_extra_weights.csv'))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={dev} | seeds={args.seeds} | noises={args.noises} | epochs={args.epochs} | '
          f'n_train={args.n_train} n_test={args.n_test} batch={args.batch} | '
          f'trainK={TRAIN_KS} testK={TEST_KS}', flush=True)
    print('params fixed/extra:', n_params(Vp()), n_params(FixedPlusExtra()), flush=True)
    t0 = time.time()
    rows = []
    for noise in args.noises:
        for s in args.seeds:
            ts = time.time()
            res = run_seed(s, noise, args, dev)
            for model, per_k in res.items():
                for k in TEST_KS:
                    d = per_k[k]
                    rows.append(dict(noise=noise, seed=s, model=model, K=k, **d))
            msg = ' | '.join(
                f'{m}: ' + ','.join(f'{k}:{res[m][k]["R2"]:.4f}' for k in TEST_KS)
                for m in ('fixed', 'extra_add', 'extra_mulnorm'))
            print(f'[noise {noise:.2f} seed {s}] {msg} | {time.time() - ts:.1f}s', flush=True)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_rows = []
    for noise in args.noises:
        for model in ('fixed', 'extra_add', 'extra_mulnorm'):
            for k in TEST_KS:
                rs = [r for r in rows if r['noise'] == noise and r['model'] == model and r['K'] == k]
                for key in ('R2', 'delta_l1', 'delta_mean_abs', 'alpha_sum_mean'):
                    a = np.array([r[key] for r in rs], dtype=float)
                    summary_rows.append(dict(
                        noise=noise, model=model, K=k, metric=key,
                        mean=float(a.mean()), sd=float(a.std(ddof=1)),
                        min=float(a.min()), max=float(a.max()),
                        per_seed=';'.join(f'{v:.4f}' for v in a)))
    summ = os.path.splitext(out)[0] + '_summary.csv'
    with open(summ, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v)
                        for k, v in r.items()})

    for noise in args.noises:
        print(f'\n=== noise={noise:.2f} | test R2 (mean +/- sd, [min,max]) ===')
        print(f'{"K":>4}{"fixed":>24}{"extra_add":>24}{"extra_mulnorm":>24}')
        for k in TEST_KS:
            vals = []
            for m in ('fixed', 'extra_add', 'extra_mulnorm'):
                rs = [r for r in rows if r['noise'] == noise and r['model'] == m and r['K'] == k]
                a = np.array([r['R2'] for r in rs])
                vals.append(f'{a.mean():.4f}±{a.std(ddof=1):.4f}[{a.min():.3f},{a.max():.3f}]')
            print(f'{k:>4}' + ''.join(f'{v:>24}' for v in vals))

        print(f'\n=== noise={noise:.2f} | delta_l1 = mean sum_i |alpha_i - w_i| ===')
        print(f'{"K":>4}{"extra_add":>26}{"extra_mulnorm":>26}')
        for k in TEST_KS:
            vals = []
            for m in ('extra_add', 'extra_mulnorm'):
                rs = [r for r in rows if r['noise'] == noise and r['model'] == m and r['K'] == k]
                a = np.array([r['delta_l1'] for r in rs])
                vals.append(f'{a.mean():.4f}±{a.std(ddof=1):.4f}[{a.min():.3f},{a.max():.3f}]')
            print(f'{k:>4}' + ''.join(f'{v:>26}' for v in vals))
    print(f'\nsaved {out}\nsaved {summ}\nelapsed {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
