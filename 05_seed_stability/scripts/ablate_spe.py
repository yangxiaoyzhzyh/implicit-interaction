# -*- coding: utf-8 -*-
"""Drop the attention-leading component vs a random component on SPE v(ex)."""
import csv
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = '/root/autodl-tmp/spe_attnfix'
DATA = '/root/autodl-fs/chemixhub/datasets'
sys.path.insert(0, os.path.join(ROOT, 'common'))
import engine as E  # noqa: E402
from spec import load_records, mole_fractions, spec_of  # noqa: E402

torch.set_num_threads(4)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TASK = 'spe'
tk = spec_of(TASK)
df, rows, comps = load_records(TASK, DATA)
pos = {int(r): i for i, r in enumerate(rows)}
comp = pd.read_csv(os.path.join(DATA, tk['dir'], 'processed_data', 'compounds.csv'))
smi = {int(r['compound_id']): r.get('smiles') for _, r in comp.iterrows()}

meta = []
for i, r in enumerate(rows):
    row = df.loc[r]
    k = len(comps[i])
    if tk['kind'] == 'drug' or 'cmp_mole_fractions' in df.columns:
        mf = [float(v) for v in mole_fractions(row, tk['kind'])]
    else:
        mf = [1.0 / k] * k
    mf = (mf + [0.0] * k)[:k]
    tot = sum(mf)
    mfs = [w / tot for w in mf] if tot > 0 else [1.0 / k] * k
    meta.append({'cids': comps[i], 'mfs': mfs, 'cond': None})

conds = np.array([[pd.to_numeric(df.loc[r].get(c), errors='coerce')
                   for c in tk['conds']] for r in rows],
                 dtype=np.float64).reshape(len(rows), -1)
sp = np.load(os.path.join(ROOT, 'splits', 'spe_composition.npz'), allow_pickle=True)
tr_pos = [pos[int(r)] for r in sp['train_idx']]
te_pos = [pos[int(r)] for r in sp['test_idx']]
if conds.shape[1]:
    cm, cs = np.nanmean(conds[tr_pos], 0), np.nanstd(conds[tr_pos], 0)
    cs[cs == 0] = 1.0
    conds = (np.where(np.isnan(conds), cm, conds) - cm) / cs
for i in range(len(meta)):
    meta[i]['cond'] = conds[i]
ncond = conds.shape[1]

all_cids = {c for m in meta for c in m['cids']}
graphs = {}
for cid in all_cids:
    g = E.mol_to_graph(smi.get(cid))
    if g is None:
        graphs[cid] = None
        continue
    x = torch.tensor(g[0])
    graphs[cid] = (torch.cat([x, torch.ones(x.size(0), 1)], 1), torch.tensor(g[1]))

missing = sum(1 for c in all_cids if graphs[c] is None)
print('DEV', DEV, 'rows', len(rows), 'test mixtures', len(te_pos), 'missing graphs', missing, flush=True)


def forward(model, i, drop=None):
    m = meta[i]
    cids, mfs = list(m['cids']), list(m['mfs'])
    if drop is not None:
        cids.pop(drop)
        mfs.pop(drop)
        s = sum(mfs)
        mfs = [w / s for w in mfs]
    gs = [graphs[c] for c in cids if graphs.get(c) is not None]
    if not gs:
        return None
    sizes = [g[0].size(0) for g in gs]
    xs = torch.cat([g[0] for g in gs]).to(DEV)
    offs = np.cumsum([0] + sizes[:-1]).tolist()
    ei = torch.cat([g[1] + o for g, o in zip(gs, offs)], 1).to(DEV)
    b = torch.cat([torch.full((s,), k, dtype=torch.long, device=DEV)
                   for k, s in enumerate(sizes)])
    z = model.enc(xs, ei, b)
    midx = torch.zeros(len(gs), dtype=torch.long, device=DEV)
    wts = torch.tensor(mfs, dtype=torch.float32, device=DEV)
    cond = torch.tensor(m['cond'], dtype=torch.float32, device=DEV).unsqueeze(0)
    model.capture_attn = True
    out = model(z, wts, midx, 1, cond)
    a = model.last_attn[-1][0, 0, 1:].detach().cpu().numpy()
    model.capture_attn = False
    return float(out[0].item()), a


outdir = os.path.join(ROOT, 'runs')
os.makedirs(outdir, exist_ok=True)
for seed in (42, 44):
    ckpt = os.path.join(ROOT, 'ckpt', 'spe_vex_composition_s%d.pt' % seed)
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    model = E.Vex(dim=256, nhead=4, ncond=ncond).to(DEV)
    model.load_state_dict(ck['state_dict'])
    model.eval()

    d_top, d_rand, y_all = [], [], []
    rows_out = []
    rng = np.random.RandomState(0)
    with torch.no_grad():
        for i in te_pos:
            r = forward(model, i)
            if r is None:
                continue
            y, a = r
            k = len(a)
            j = int(a.argmax())
            y_drop, _ = forward(model, i, drop=j)
            jr = int(rng.randint(k))
            y_rand, _ = forward(model, i, drop=jr)
            dt, dr = abs(y - y_drop), abs(y - y_rand)
            d_top.append(dt)
            d_rand.append(dr)
            y_all.append(y)
            rows_out.append((int(rows[i]), int(k), j, jr, y, y_drop, y_rand, dt, dr))

    d_top, d_rand = np.array(d_top), np.array(d_rand)
    print('seed %d | test mixtures %d' % (seed, len(d_top)))
    print('  drop top-attention: median %.4f mean %.4f' % (np.median(d_top), d_top.mean()))
    print('  drop random:        median %.4f mean %.4f' % (np.median(d_rand), d_rand.mean()))
    print('  ratio of means: %.3f' % (d_top.mean() / max(1e-9, d_rand.mean())))
    print('  ratio of medians: %.3f' % (np.median(d_top) / max(1e-9, np.median(d_rand))))
    print('  frac top>rand: %.3f' % float(np.mean(d_top > d_rand)))
    print('  pred corr with ckpt: %.4f' % np.corrcoef(y_all, ck['pred'])[0, 1])
    with open(os.path.join(outdir, 'spe_ablation_s%d.csv' % seed), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row', 'k', 'top_idx', 'rand_idx', 'y', 'y_drop_top', 'y_drop_rand',
                    'abs_delta_top', 'abs_delta_rand'])
        w.writerows(rows_out)
