# -*- coding: utf-8 -*-
"""ofet_classify_fp.py —— 内部对照：分子指纹 vs 编码器，同一协议

协议：阈值 0.5、分层 10 折 × 10 种子、XGBoost(200 棵, depth 4, lr 0.06)
特征 A：Morgan 指纹 2048 + RDKit 2D 描述符（论文所用的分子特征类型）
特征 B：8 个池化编码器向量 2048（本项目的特征）
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import TASKS, clean, morgan_features, rdkit_features  # noqa: E402

CSV = os.path.abspath(os.path.join(HERE, '..', 'data', 'ofetnow_export.csv'))
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
SEEDS = 10


def run(X, y, seeds=SEEDS):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier
    f1s, accs = [], []
    n_cls = len(np.unique(y))
    for s in range(seeds):
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=s).split(X, y):
            kw = dict(n_estimators=200, max_depth=4, learning_rate=0.06,
                      subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                      n_jobs=8, random_state=s, verbosity=0)
            if n_cls > 2:
                kw.update(objective='multi:softprob', num_class=n_cls)
            m = XGBClassifier(**kw).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1s.append(f1_score(y, pred, average='macro'))
        accs.append(accuracy_score(y, pred))
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(accs)), float(np.std(accs))


z = np.load(CACHE, allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
df = pd.read_csv(CSV, encoding='utf-8-sig')
order = np.array([idx[s] for s in df['Smiles']])

def morgan_r8(smiles, nbits=2048, radius=8):
    """论文的指纹设定：Morgan / 2048 bit / r = 8 (ECFP16-like)."""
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
    """论文的描述符处理：全量 RDKit 描述符，删去非零少于 10 个的列。"""
    X = clean(rdkit_features(smiles))
    keep = (X != 0).sum(0) >= min_nonzero
    return X[:, keep]


fp = np.hstack([morgan_r8(df['Smiles'].tolist()),
                desc_filtered(df['Smiles'].tolist())])
mob = pd.to_numeric(df['Max mobility proxy'], errors='coerce').to_numpy(float)
ct = df['Type of carriers'].astype(str).str.strip().str.lower()
tasks = {'mobility': (mob >= 0.5).astype(int),
         'carrier': ct.map({'p': 0, 'n': 1, 'ambipolar': 2}).astype(int).to_numpy()}

print('rows %d | fp dims %d' % (len(df), fp.shape[1]))
print('\n%-12s %-6s %16s' % ('task', 'feat', 'macro-F1      acc'))
for name, y in tasks.items():
    f1, f1sd, acc, accsd = run(fp, y)
    print('%-12s %-6s %6.3f±%.3f  %6.3f±%.3f' % (name, 'fp', f1, f1sd, acc, accsd), flush=True)
