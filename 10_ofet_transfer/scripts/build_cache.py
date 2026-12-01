# -*- coding: utf-8 -*-
"""build_cache.py —— 一次性把 8 个编码器对 OFETnow 全部分子的池化向量存盘

产物 cache/ofet_enc.npz：
    smiles         (N,)      唯一 SMILES，顺序即行序
    <task>         (N, 256)  该任务的池化向量（float32）
    __meta__       JSON 字符串：数据源、检查点、维度、生成时间、分子数

缓存已存在且 smiles 一致时直接复用，不重新编码。
用法：
    python build_cache.py --csv ../../../_deliver/ofetnow.csv
    python build_cache.py --csv ... --force     # 强制重建
"""
import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
CKPT_DIR = os.path.join(REPO, '06_transfer', 'ckpt')
TASKS = ['density', 'heat_vap', 'he', 'ionic_cond', 'ionic_visc', 'logv', 'mon', 'nist_logv']
DIM = 256


def build(csv_path, cache_path, force=False):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    smiles = pd.unique(df['Smiles'].dropna()).tolist()

    if os.path.exists(cache_path) and not force:
        z = np.load(cache_path, allow_pickle=True)
        if list(z['smiles']) == smiles and all(t in z.files for t in TASKS):
            print('复用已有缓存：%d 个分子 × %d 个编码器' % (len(smiles), len(TASKS)))
            return cache_path

    import torch
    sys.path.insert(0, os.path.join(REPO, '06_transfer', 'scripts'))
    sys.path.insert(0, os.path.join(REPO, 'common'))
    from leave_one_task_out import load_model, mol_vectors  # noqa: E402

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = {}
    used = {}
    for t in TASKS:
        path = os.path.join(CKPT_DIR, 'permol_%s_full_all.pt' % t)
        if not os.path.exists(path):
            raise SystemExit('missing checkpoint: ' + path)
        m = load_model(path, dev)
        v = mol_vectors(m, smiles, dev).astype(np.float32)
        assert v.shape == (len(smiles), DIM), v.shape
        out[t] = v
        used[t] = os.path.basename(path)
        print('  %-10s %s' % (t, v.shape), flush=True)

    meta = {
        'source_csv': os.path.abspath(csv_path),
        'n_molecules': len(smiles),
        'dim': DIM,
        'tasks': TASKS,
        'checkpoints': used,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'pooling': 'mean over atoms of the intra-molecular transformer output',
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.savez_compressed(cache_path,
                        smiles=np.array(smiles, dtype=object),
                        __meta__=np.array(json.dumps(meta, ensure_ascii=False)),
                        **out)
    print('written %s' % os.path.abspath(cache_path))
    return cache_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(HERE, '..', 'data', 'ofetnow_export.csv'))
    ap.add_argument('--cache', default=os.path.join(HERE, '..', 'cache', 'ofet_enc.npz'))
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    build(args.csv, args.cache, args.force)


if __name__ == '__main__':
    main()
