# -*- coding: utf-8 -*-
"""pooled_encoder.py — 加载 06_transfer 的 8 个塑形编码器并算分子级向量

load_model / mol_vectors 复制自 06_transfer/scripts/leave_one_task_out.py；
路径改为仓库根：编码器代码在 06_transfer/scripts/，权重在 06_transfer/ckpt/。

依赖：torch, numpy, rdkit, torch_geometric（只在本机生成向量缓存时用到；
训练脚本只读 data/*.pt 里已经算好的向量）。
"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
ENC_DIR = os.path.join(REPO, '06_transfer', 'scripts')
sys.path.insert(0, ENC_DIR)

from train_task_permol import PerMolModel  # noqa: E402
from encoder import mol_to_graph  # noqa: E402

CKPT_DIR = os.path.join(REPO, '06_transfer', 'ckpt')
TASKS = ['density', 'heat_vap', 'he', 'ionic_cond', 'ionic_visc',
         'logv', 'mon', 'nist_logv']
DIM_PER_TASK = 256


def load_model(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    meta = ck if isinstance(ck, dict) else {}
    dim = meta.get('dim', 256)
    n_cond = max(0, sd['regressor.0.weight'].shape[1] - dim)
    m = PerMolModel(dim=dim, nhead=meta.get('nhead', 4),
                    n_layers=meta.get('n_layers', 2),
                    variant=meta.get('variant', 'full'),
                    combine=meta.get('combine', 'wmean'), n_cond=n_cond)
    m.load_state_dict(sd, strict=False)
    return m.to(dev).eval()


@torch.no_grad()
def mol_vectors(model, smiles, dev, bs=256):
    """每个 SMILES → (N, 256) 逐分子向量（逐分子路线：分子内 GIN+TFM，masked mean）。"""
    model.eval()
    out = []
    for i in range(0, len(smiles), bs):
        chunk = smiles[i:i + bs]
        xs, eis, bas, mids, amfs, ok = [], [], [], [], [], []
        off = 0
        for j, s in enumerate(chunk):
            g = mol_to_graph(s)
            if g is None:
                continue
            x = torch.tensor(g['x'], dtype=torch.float32)
            ei = torch.tensor(g['ei'], dtype=torch.long)
            x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
            n = x.shape[0]
            xs.append(x)
            eis.append(ei + off)
            bas.append(torch.full((n,), len(ok), dtype=torch.long))
            mids.append(torch.zeros(n, dtype=torch.long))
            amfs.append(torch.ones(n, dtype=torch.float32))
            off += n
            ok.append(j)
        if not xs:
            out.append(np.zeros((len(chunk), DIM_PER_TASK), np.float32))
            continue
        x = torch.cat(xs).to(dev)
        ei = torch.cat(eis, 1).to(dev)
        ba = torch.cat(bas).to(dev)
        mi = torch.cat(mids).to(dev)
        am = torch.cat(amfs).to(dev)
        h = model.pad(x)
        if model.variant != 'tfm_only':
            for c in model.convs:
                h = c(h, ei)
        h = model.proj(h)
        v, _, _ = model._mol_vectors(h, ba, mi, am)
        v = v.cpu().numpy()
        full = np.zeros((len(chunk), v.shape[1]), np.float32)
        for k, j in enumerate(ok):
            full[j] = v[k]
        out.append(full)
    return np.concatenate(out, 0)


def pooled_vectors(smiles, dev=None, verbose=True):
    """smiles 列表 → (N, 2048) 拼接向量（8 任务 × 256，任务顺序同 TASKS）。"""
    if dev is None:
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    smiles = list(smiles)
    parts = []
    for t in TASKS:
        path = os.path.join(CKPT_DIR, 'permol_%s_full_all.pt' % t)
        if not os.path.exists(path):
            raise SystemExit('missing checkpoint: ' + path)
        m = load_model(path, dev)
        v = mol_vectors(m, smiles, dev).astype(np.float32)
        assert v.shape == (len(smiles), DIM_PER_TASK), v.shape
        parts.append(v)
        if verbose:
            print('  encoder %-11s %s' % (t, v.shape), flush=True)
    return np.concatenate(parts, axis=1)
