# -*- coding: utf-8 -*-
"""build_data.py — 一次性数据预处理（不改动 GraphDTA 仓库）

输入：GraphDTA 官方仓库（github.com/thinng/GraphDTA）的 data/<ds>/：
    ligands_can.txt, proteins.txt, Y, folds/train_fold_setting1.txt,
    folds/test_fold_setting1.txt
    用环境变量 GRAPHDTA_ROOT 指向该仓库根目录，或把它克隆到
    11_dta_transfer/GraphDTA/（或仓库根目录同级的 GraphDTA/）。

输出 data/<ds>.pt：
    - pairs：Douglas/Hazen 同款官方划分（train = 5 个 fold 合并；test = 固定 1/6）
    - 蛋白序列 → 1000 长 token（字母表/截断/编码与 create_data.py 完全一致）
    - 药物图 → GraphDTA 原版 78 维原子特征 + 有向边（与 create_data.py 完全一致）
    - 药物聚合向量 → 8 个塑形编码器逐分子向量拼接（8×256=2048），
      用训练集出现过的药物的均值/标准差做标准化（无标签信息）
    - 药物键 / 蛋白列顺序与 Y 矩阵行列一一对应

说明：
    - 图的构图代码（atom_features / smile_to_graph / seq_cat）复制自
      GraphDTA create_data.py（引用见 README）。
    - 服务器端训练脚本只读本文件，不需要重新构图或重新算编码器向量。
"""
import argparse
import os
import pickle
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import networkx as nx
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))


def _find_graphdta():
    cands = [os.environ.get('GRAPHDTA_ROOT'),
             os.path.join(ROOT, 'GraphDTA'),
             os.path.abspath(os.path.join(ROOT, '..', 'GraphDTA'))]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, 'data', 'davis')):
            return os.path.abspath(c)
    return os.path.abspath(os.path.join(ROOT, 'GraphDTA'))


REF = _find_graphdta()
DATA_OUT = os.path.join(ROOT, 'data')
MAX_SEQ_LEN = 1000
SEQ_VOC = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
SEQ_DICT = {v: (i + 1) for i, v in enumerate(SEQ_VOC)}

# ---------- 以下 3 个函数与 GraphDTA create_data.py 一致 ----------
_SYMBOLS = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
            'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn',
            'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au',
            'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown']


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), _SYMBOLS) +
        one_of_k_encoding_unk(atom.GetDegree(), list(range(11))) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(11))) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), list(range(11))) +
        [atom.GetIsAromatic()])


def smile_to_graph(smile):
    mol = Chem.MolFromSmiles(smile)
    c_size = mol.GetNumAtoms()
    features = []
    for atom in mol.GetAtoms():
        feature = atom_features(atom)
        features.append(feature / sum(feature))
    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    g = nx.Graph(edges).to_directed()
    edge_index = [[e1, e2] for e1, e2 in g.edges]
    return c_size, np.asarray(features, dtype=np.float32), edge_index


def seq_cat(prot):
    x = np.zeros(MAX_SEQ_LEN)
    for i, ch in enumerate(prot[:MAX_SEQ_LEN]):
        x[i] = SEQ_DICT.get(ch, 0)
    return x
# ---------------------------------------------------------------------------


def load_dataset(ds):
    fpath = os.path.join(REF, 'data', ds)
    import json
    train_fold = json.load(open(os.path.join(
        fpath, 'folds', 'train_fold_setting1.txt')))
    train_idx = [ee for e in train_fold for ee in e]
    test_idx = json.load(open(os.path.join(
        fpath, 'folds', 'test_fold_setting1.txt')))
    ligands = json.load(open(os.path.join(fpath, 'ligands_can.txt')),
                        object_pairs_hook=OrderedDict)
    proteins = json.load(open(os.path.join(fpath, 'proteins.txt')),
                         object_pairs_hook=OrderedDict)
    affinity = pickle.load(open(os.path.join(fpath, 'Y'), 'rb'),
                           encoding='latin1')
    drugs = [Chem.MolToSmiles(Chem.MolFromSmiles(ligands[d]),
                              isomericSmiles=True) for d in ligands.keys()]
    prots = [proteins[t] for t in proteins.keys()]
    if ds == 'davis':
        affinity = [-np.log10(y / 1e9) for y in affinity]
    affinity = np.asarray(affinity, dtype=np.float64)
    rows, cols = np.where(np.isnan(affinity) == False)  # noqa: E712
    y = affinity[rows, cols].astype(np.float32)
    tr_i = np.asarray(train_idx, dtype=np.int64)
    te_i = np.asarray(test_idx, dtype=np.int64)
    assert len(set(tr_i.tolist()) | set(te_i.tolist())) == len(y), (
        'train/test folds do not partition the non-nan pairs')
    assert not (set(tr_i.tolist()) & set(te_i.tolist()))
    tr = dict(drug=rows[tr_i].astype(np.int64),
              prot=cols[tr_i].astype(np.int64), y=y[tr_i])
    te = dict(drug=rows[te_i].astype(np.int64),
              prot=cols[te_i].astype(np.int64), y=y[te_i])
    return drugs, prots, tr, te


def build(ds, use_pooled=True, force=False):
    out_path = os.path.join(DATA_OUT, ds + '.pt')
    if os.path.exists(out_path) and not force:
        print('[skip] exists:', out_path)
        return
    print('=== dataset', ds, '===')
    drugs, prots, tr, te = load_dataset(ds)
    n_drug, n_prot = len(drugs), len(prots)
    print('unique drugs %d | proteins %d | train pairs %d | test pairs %d'
          % (n_drug, n_prot, len(tr['y']), len(te['y'])))
    print('label range train [%.3f, %.3f] test [%.3f, %.3f]'
          % (tr['y'].min(), tr['y'].max(), te['y'].min(), te['y'].max()))

    # 蛋白 token
    prot_tokens = torch.tensor(np.stack([seq_cat(p) for p in prots]),
                               dtype=torch.long)
    print('prot_tokens', tuple(prot_tokens.shape))

    # 药物图（GraphDTA 原版 78 维）
    graphs = []
    for s in drugs:
        try:
            c_size, x, ei = smile_to_graph(s)
        except Exception as e:  # pragma: no cover
            raise RuntimeError('graph build failed for %s: %s' % (s, e))
        if len(ei) == 0:
            ei = [[0, 0]]
        graphs.append(dict(x=torch.from_numpy(x.astype(np.float32)),
                           edge_index=torch.tensor(ei, dtype=torch.long).t().contiguous()))
    n_atoms = [int(g['x'].shape[0]) for g in graphs]
    print('graphs built | atoms mean %.1f max %d' % (np.mean(n_atoms), max(n_atoms)))

    # 聚合编码器向量
    lig_vec = torch.zeros(n_drug, 2048)
    lig_mean = torch.zeros(2048)
    lig_std = torch.ones(2048)
    if use_pooled:
        sys.path.insert(0, HERE)
        from pooled_encoder import pooled_vectors
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        raw = pooled_vectors(drugs, dev)
        assert raw.shape == (n_drug, 2048), raw.shape
        seen_tr = np.unique(tr['drug'])
        mu = raw[seen_tr].mean(0)
        sd = raw[seen_tr].std(0) + 1e-6
        lig_vec = torch.from_numpy(((raw - mu) / sd).astype(np.float32))
        lig_mean = torch.from_numpy(mu.astype(np.float32))
        lig_std = torch.from_numpy(sd.astype(np.float32))
        print('pooled vectors: %s (standardized on %d train drugs)'
              % (tuple(lig_vec.shape), len(seen_tr)))

    payload = dict(
        dataset=ds,
        drug_smiles=drugs,
        prot_names=list(load_names(ds, 'proteins')),
        drug_keys=list(load_names(ds, 'ligands')),
        graphs=graphs,
        prot_tokens=prot_tokens,
        lig_vec=lig_vec, lig_mean=lig_mean, lig_std=lig_std,
        train={k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
               for k, v in tr.items()},
        test={k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
              for k, v in te.items()},
        max_seq_len=MAX_SEQ_LEN,
        source='GraphDTA official data/%s (official fold setting1)' % ds,
    )
    os.makedirs(DATA_OUT, exist_ok=True)
    torch.save(payload, out_path)
    print('saved %s (%.1f MB)' % (out_path, os.path.getsize(out_path) / 1e6))


def load_names(ds, which):
    import json
    fpath = os.path.join(REF, 'data', ds)
    fn = 'proteins.txt' if which == 'proteins' else 'ligands_can.txt'
    return list(json.load(open(os.path.join(fpath, fn)),
                          object_pairs_hook=OrderedDict).keys())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['davis', 'kiba'])
    ap.add_argument('--no-pooled', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    for ds in args.datasets:
        build(ds, use_pooled=not args.no_pooled, force=args.force)
