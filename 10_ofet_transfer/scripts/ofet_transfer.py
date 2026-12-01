# -*- coding: utf-8 -*-
"""ofet_transfer.py —— 冻结编码器能否迁移到 OFET 器件性能

问题：把八个溶液态任务各自的池化编码器冻结，用它们的向量预测 OFET 迁移率，
与 RDKit 描述符 / Morgan 指纹相比，是否有优势。

数据：OFETnow（https://www.ofetnow.top/query/export）518 条器件记录，38 列。

特征集
  enc_mean     8 个编码器向量的平均（256 维）
  enc_concat   8 个编码器向量拼接（2048 维）
  rdkit        RDKit 2D 描述符
  morgan       Morgan 指纹（2048 bit, r=2）
  rdkit_proc   RDKit 描述符 + 加工条件（Mn、退火温度、溶剂、转速、器件结构）

目标
  回归   log10(Max mobility proxy)
  分类   Type of carriers（p / n / 双极）

划分：按 Compound id 分组，5 折（同一种高分子不跨训练/测试），3 个种子。

用法：
    python ofet_transfer.py --csv ../../../_deliver/ofetnow.csv --out ../runs/ofet_transfer.csv
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
CKPT_DIR = os.path.join(REPO, '06_transfer', 'ckpt')
TARGET = 'Max mobility proxy'
GROUP = 'Compound id'
TASKS = ['density', 'heat_vap', 'he', 'ionic_cond', 'ionic_visc', 'logv', 'mon', 'nist_logv']


def build_embeddings(csv_path, cache_dir):
    """8 个编码器对每个唯一 SMILES 的池化向量；有缓存则直接读。"""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, 'ofet_enc.npz')
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    smiles = pd.unique(df['Smiles'].dropna()).tolist()
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z['smiles']) == smiles:
            return df, {t: z[t] for t in TASKS}, smiles
    import torch
    sys.path.insert(0, os.path.join(REPO, '06_transfer', 'scripts'))
    sys.path.insert(0, os.path.join(REPO, 'common'))
    from leave_one_task_out import load_model, mol_vectors  # noqa: E402
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = {}
    for t in TASKS:
        path = os.path.join(CKPT_DIR, 'permol_%s_full_all.pt' % t)
        m = load_model(path, dev)
        out[t] = mol_vectors(m, smiles, dev).astype(np.float32)
        print('  %-10s %s' % (t, out[t].shape), flush=True)
    np.savez_compressed(cache, smiles=np.array(smiles, dtype=object), **out)
    return df, out, smiles


def rdkit_features(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            rows.append(np.full(len(Descriptors._descList), np.nan, np.float32))
            continue
        v = []
        for _, fn in Descriptors._descList:
            try:
                v.append(float(fn(m)))
            except Exception:
                v.append(np.nan)
        rows.append(np.array(v, np.float32))
    return np.vstack(rows)


def morgan_features(smiles, nbits=2048):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fp = np.zeros(nbits, np.float32)
        if m is not None:
            a = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=nbits)
            fp[np.array(a.GetOnBits(), dtype=int)] = 1.0
        rows.append(fp)
    return np.vstack(rows)


def proc_features(df, smiles_index):
    """加工条件：Mn、退火温度、转速、溶剂与器件结构的 one-hot。"""
    sub = df.copy()
    num = sub[['Mn(Kda)', 'Annealing temperature', 'Spin coating speed(rpm)',
               'Dispersity(Đ)', 'π-π Spacing', 'd(100)']].apply(
        pd.to_numeric, errors='coerce').to_numpy(np.float32)
    cat = pd.get_dummies(sub[['Spin coating solvent', 'Device architectures',
                              'Fabrication method']].astype(str), dummy_na=True)
    X = np.hstack([num, cat.to_numpy(np.float32)])
    n_smi = len(smiles_index)
    out = np.zeros((n_smi, X.shape[1]), np.float32)
    for i, row in enumerate(sub.itertuples(index=False)):
        j = smiles_index[sub.iloc[i]['Smiles']]
        out[j] = X[i]
    return out


def clean(X):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    sd = X.std(0)
    keep = sd > 1e-8
    return X[:, keep]


def evaluate(Xs, y, groups, target, name, seed=0):
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    from scipy.stats import spearmanr
    gkf = GroupKFold(n_splits=5)
    preds = np.zeros_like(y)
    for tr, te in gkf.split(Xs, y, groups):
        preds[te] = _fit_predict(Xs[tr], y[tr], Xs[te], name)
    return (r2_score(y, preds), float(spearmanr(y, preds).correlation))


def _fit_predict(Xtr, ytr, Xte, kind):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    if kind == 'ridge':
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    else:
        try:
            from xgboost import XGBRegressor
            m = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=8,
                             random_state=0, verbosity=0)
        except Exception:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(random_state=0)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(HERE, '..', 'data', 'ofetnow_export.csv'))
    ap.add_argument('--cache', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'cache'))
    ap.add_argument('--out', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'ofet_transfer.csv'))
    ap.add_argument('--skip-embed', action='store_true')
    args = ap.parse_args()

    df, enc, smiles = build_embeddings(args.csv, args.cache)
    idx = {s: i for i, s in enumerate(smiles)}

    y_raw = pd.to_numeric(df[TARGET], errors='coerce').to_numpy(float)
    ok = np.isfinite(y_raw) & (y_raw > 0)
    y = np.log10(y_raw[ok])
    rows = df.loc[ok].reset_index(drop=True)
    g = pd.factorize(rows[GROUP])[0]
    print('rows used %d, unique compounds %d' % (len(rows), g.max() + 1))

    order = np.array([idx[s] for s in rows['Smiles']])
    X_enc_mean = np.mean([enc[t][order] for t in TASKS], 0)
    X_enc_cat = np.hstack([enc[t][order] for t in TASKS])
    X_rd = rdkit_features(rows['Smiles'].tolist())
    X_fp = morgan_features(rows['Smiles'].tolist())
    X_proc = proc_features(rows, idx)[order]

    feature_sets = [
        ('enc_mean', clean(X_enc_mean), 'ridge'),
        ('enc_concat', clean(X_enc_cat), 'ridge'),
        ('morgan', X_fp, 'xgb'),
        ('rdkit', clean(X_rd), 'xgb'),
        ('rdkit_proc', clean(np.hstack([X_rd, X_proc])), 'xgb'),
    ]

    out = []
    print('\n%-14s %-6s %8s %8s' % ('features', 'model', 'R2', 'Spearman'))
    for name, X, kind in feature_sets:
        r2, rho = evaluate(X, y, g, rows[TARGET].to_numpy(), kind)
        print('%-14s %-6s %8.3f %8.3f' % (name, kind, r2, rho), flush=True)
        out.append(dict(features=name, model=kind, r2=r2, spearman=rho, n=len(y)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(out).to_csv(args.out, index=False)
    print('\nwrote', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
