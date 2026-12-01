# -*- coding: utf-8 -*-
"""ofet_repro.py —— 尝试复现论文的 intrinsic-only 迁移率分类（macro-F1 0.444）

设置取自 SI：
  分子特征   Morgan 2048 bit, r = 8；RDKit 描述符删去非零 < 10 的列
  迁移率模型 n_estimators 139, max_depth 8, learning_rate 0.0887,
             subsample 0.6405, colsample_bytree 0.6943
  评估       分层 10 折 × 10 个种子，macro-F1 与 accuracy 的均值±标准差
行集：全部 518 条 / 按纳入标准（六项齐全）筛后
阈值：> 0.5（SI 原文）与 >= 0.5（我们此前的写法）
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import clean, rdkit_features  # noqa: E402

CSV = os.path.abspath(os.path.join(HERE, '..', 'data', 'ofetnow_export.csv'))
NEED = ['Fabrication method', 'Spin coating solvent', 'Device architectures',
        'Annealing temperature', 'Mn(Kda)', 'Max mobility proxy']
SEEDS = 10
HP = dict(n_estimators=139, max_depth=8, learning_rate=0.0887,
          subsample=0.6405, colsample_bytree=0.6943,
          tree_method='hist', n_jobs=8, verbosity=0)


def morgan_r8(smiles, nbits=2048, radius=8):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        v = np.zeros(nbits, np.float32)
        if m is not None:
            a = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
            v[np.array(a.GetOnBits(), dtype=int)] = 1.0
        rows.append(v)
    return np.vstack(rows)


def desc_filtered(smiles, min_nonzero=10):
    X = clean(rdkit_features(smiles))
    return X[:, (X != 0).sum(0) >= min_nonzero]


def run(X, y, seeds=SEEDS):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier
    f1s, accs = [], []
    for s in range(seeds):
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=s).split(X, y):
            m = XGBClassifier(random_state=s, **HP).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1s.append(f1_score(y, pred, average='macro'))
        accs.append(accuracy_score(y, pred))
    return np.mean(f1s), np.std(f1s), np.mean(accs), np.std(accs)


df_all = pd.read_csv(CSV, encoding='utf-8-sig')
sets = {'all-518': df_all,
        'inclusion-415': df_all.loc[df_all[NEED].notna().all(axis=1)].reset_index(drop=True)}

for tag, df in sets.items():
    fp = np.hstack([morgan_r8(df['Smiles'].tolist()),
                    desc_filtered(df['Smiles'].tolist())])
    mob = pd.to_numeric(df['Max mobility proxy'], errors='coerce').to_numpy(float)
    for thr_name, y in (('> 0.5', (mob > 0.5).astype(int)),
                        ('>= 0.5', (mob >= 0.5).astype(int))):
        hi = int(y.sum())
        f1, f1sd, acc, accsd = run(fp, y)
        print('%-14s %-7s n=%3d high=%3d (%.1f%%)  macro-F1 %.3f±%.3f  acc %.3f±%.3f'
              % (tag, thr_name, len(y), hi, 100.0 * hi / len(y), f1, f1sd, acc, accsd),
              flush=True)

print('\ntarget: intrinsic-only macro-F1 0.444, acc 0.533 (paper)')
