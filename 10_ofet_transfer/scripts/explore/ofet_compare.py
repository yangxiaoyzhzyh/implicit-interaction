# -*- coding: utf-8 -*-
"""ofet_compare.py —— 同一学习器下比较特征集，并单列每个编码器

复用 ofet_transfer.py 的缓存（cache/ofet_enc.npz）。
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ofet_transfer import (TASKS, TARGET, GROUP, clean, morgan_features,  # noqa: E402
                           proc_features, rdkit_features)

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')


def fit_predict(Xtr, ytr, Xte, kind):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == 'ridge':
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    else:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=8,
                         random_state=0, verbosity=0)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def cv(X, y, g):
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold
    from scipy.stats import spearmanr
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        pred[te] = fit_predict(X[tr], y[tr], X[te], KIND)
    return r2_score(y, pred), float(spearmanr(y, pred).correlation)


z = np.load(CACHE, allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
df = pd.read_csv(CSV, encoding='utf-8-sig')
y_raw = pd.to_numeric(df[TARGET], errors='coerce').to_numpy(float)
ok = np.isfinite(y_raw) & (y_raw > 0)
rows = df.loc[ok].reset_index(drop=True)
y = np.log10(y_raw[ok])
g = pd.factorize(rows[GROUP])[0]
order = np.array([idx[s] for s in rows['Smiles']])
print('n=%d, compounds=%d' % (len(y), g.max() + 1))

X_rd = clean(rdkit_features(rows['Smiles'].tolist()))
X_fp = morgan_features(rows['Smiles'].tolist())
X_proc = proc_features(rows, idx)[order]

sets = {
    'morgan': X_fp,
    'rdkit': X_rd,
    'rdkit_proc': clean(np.hstack([X_rd, X_proc])),
    'enc_mean': clean(np.mean([z[t][order] for t in TASKS], 0)),
    'enc_concat': clean(np.hstack([z[t][order] for t in TASKS])),
    'process_only': clean(X_proc),
}

print('\n%-14s %-6s %7s %8s' % ('features', 'learner', 'R2', 'Spearman'))
best = {}
for name, X in sets.items():
    for KIND in ('ridge', 'xgb'):
        r2, rho = cv(X, y, g)
        print('%-14s %-6s %7.3f %8.3f' % (name, KIND, r2, rho), flush=True)
        best[(name, KIND)] = (r2, rho)

print('\n--- 单个编码器（ridge）---')
for t in TASKS:
    KIND = 'ridge'
    r2, rho = cv(clean(z[t][order]), y, g)
    print('%-12s %7.3f %8.3f' % (t, r2, rho), flush=True)
