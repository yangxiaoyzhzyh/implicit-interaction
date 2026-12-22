# -*- coding: utf-8 -*-
"""等权 sum 聚合消融：权重放在聚合里 vs. 摩尔分数作为组分输入特征

在 `synth_routes.py` 完全相同的合成协议上比较三个模型：

    v(im)                y = head( Σ_i w_i · E(x_i) )          （原 v(im)）
    v(im)-unweighted     y = head( Σ_i E([x_i, w_i]) )          （masked，无权重 sum）
    v(ex)                CLS 注意力读出                           （原 v(ex)）

其中 v(im)-unweighted 把摩尔分数 w_i 拼到组分输入上（输入 8→9 维），
聚合改为等权 sum；因为 padding 位置 W=0 而 E([0,0]) 有 bias，必须乘 mask。

与仓库 `synth_routes.py` 一致：add_pair λ=0，seeds 42/43/44，300 epochs，
n_train=5000，n_test=2000，Adam lr=1e-3，batch 256，无 weight decay，
训练 K∈{1,2}，测试 K∈{3,5,10,20}，隐藏宽度 120（v(im)/v(im)-unweighted）。

用法（在 `04_synthetic/scripts` 下）：
    python synth_equal_weight.py
    python synth_equal_weight.py --out ../runs/equal_weight_ablation.csv
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from synth_routes import Generator, Vp, Vw, r2, n_params, DIM, TRAIN_KS, TEST_KS

HERE = os.path.dirname(os.path.abspath(__file__))


class VimUnweighted(nn.Module):
    """v(im)-unweighted：E([x_i, w_i]) 后做 masked 等权 sum → MLP head。"""

    def __init__(self, d=DIM, hid=120):
        super().__init__()
        self.E = nn.Sequential(nn.Linear(d + 1, hid), nn.ReLU(),
                               nn.Linear(hid, hid), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(),
                                  nn.Linear(hid, 1))

    def forward(self, X, W, M):
        h = self.E(torch.cat([X, W.unsqueeze(-1)], dim=-1))
        # raw unweighted sum, mask out padding slots
        z = (h * M.unsqueeze(-1).to(h.dtype)).sum(1)
        return self.head(z).squeeze(-1)


MODELS = {
    'v(im)': Vp,
    'v(im)-unweighted': VimUnweighted,
    'v(ex)': Vw,
}


def run_one(family, lam, seed, epochs, n_train, n_test, device, train_ks=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = Generator(family, seed=1000 + seed)
    Xtr, Wtr, Mtr, ytr = gen.sample(n_train, train_ks or TRAIN_KS, lam)
    te = {k: gen.sample(n_test, (k,), lam) for k in TEST_KS}
    ym, ys = ytr.mean(), ytr.std()
    ytr_n = (ytr - ym) / ys
    te_n = {k: ((t[3] - ym) / ys, t) for k, t in te.items()}

    out = {}
    for name, build in MODELS.items():
        torch.manual_seed(seed)
        model = build().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        n = Xtr.shape[0]
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                Xb, Wb, Mb, yb = Xtr[idx], Wtr[idx], Mtr[idx], ytr_n[idx]
                Xb, Wb, Mb, yb = Xb.to(device), Wb.to(device), Mb.to(device), yb.to(device)
                opt.zero_grad()
                loss = F.mse_loss(model(Xb, Wb, Mb), yb)
                loss.backward()
                opt.step()
        model.eval()
        res = {}
        with torch.no_grad():
            for k in TEST_KS:
                yn, t = te_n[k]
                X, W, M, _ = t
                p = model(X.to(device), W.to(device), M.to(device)).cpu()
                res[k] = r2(p, yn)
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--n-train', type=int, default=5000)
    ap.add_argument('--n-test', type=int, default=2000)
    ap.add_argument('--family', default='add_pair')
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'runs',
                                                   'equal_weight_ablation.csv'))
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={dev} | family={args.family} | lam={args.lam} | '
          f'seeds={args.seeds} | epochs={args.epochs} | n_train={args.n_train} | '
          f'n_test={args.n_test} | train_ks={TRAIN_KS} | test_ks={TEST_KS}',
          flush=True)
    print('params:', {name: n_params(build()) for name, build in MODELS.items()},
          flush=True)

    t0 = time.time()
    rows = []
    acc = {name: {k: [] for k in TEST_KS} for name in MODELS}
    for s in args.seeds:
        ts = time.time()
        r = run_one(args.family, args.lam, s, args.epochs, args.n_train,
                    args.n_test, dev)
        for name in MODELS:
            for k in TEST_KS:
                acc[name][k].append(r[name][k])
                rows.append((args.family, args.lam, s, name, k, r[name][k]))
        print(f'[seed={s}] ' + ' | '.join(
            f'{name}: ' + ','.join(f'{k}:{r[name][k]:.4f}' for k in TEST_KS)
            for name in MODELS) + f' | {time.time() - ts:.1f}s', flush=True)

    print(f'\n=== {args.family} λ={args.lam} ===')
    print(f'{"K":>4}' + ''.join(f'{name:>20}' for name in MODELS))
    for k in TEST_KS:
        line = f'{k:>4}'
        for name in MODELS:
            a = np.array(acc[name][k])
            line += f'{a.mean():>13.4f}±{a.std(ddof=1):.4f}'
        print(line)
    print(flush=True)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['family', 'lambda', 'seed', 'model', 'K', 'R2'])
        for fam, lam, s, name, k, v in rows:
            w.writerow([fam, lam, s, name, k, f'{v:.6f}'])

    summary = os.path.splitext(out)[0] + '_summary.csv'
    with open(summary, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'K', 'mean', 'sd'])
        for name in MODELS:
            for k in TEST_KS:
                a = np.array(acc[name][k])
                w.writerow([name, k, f'{a.mean():.4f}', f'{a.std(ddof=1):.4f}'])
    print(f'saved {out}')
    print(f'saved {summary} | elapsed {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
