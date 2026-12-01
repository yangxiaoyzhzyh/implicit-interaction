# -*- coding: utf-8 -*-
"""ofet_compare3.py —— 重复分组划分下的均值±标准差，判断差异是否超出噪声

特征集：morgan、rdkit_proc、enc_mean、enc_mean+proc、enc_concat
学习器：ridge、xgb
划分：GroupShuffleSplit(5 折) × 5 次重复（每次不同随机种子）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import (GROUP, TARGET, TASKS, clean, morgan_features,  # noqa: E402
                           proc_features, rdkit_features)

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')


def fit_kind(Xtr, ytr, Xte, kind):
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


def repeated(X, y, g, kind, n_rep=5):
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupShuffleSplit
    out = []
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=rep)
        for tr, te in gss.split(X, y, g):
            pred[te] = fit_kind(X[tr], y[tr], X[te], kind)
        m = np.isfinite(pred)
        out.append(r2_score(y[m], pred[m]))
    return float(np.mean(out)), float(np.std(out))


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

X_rd = clean(rdkit_features(rows['Smiles'].tolist()))
X_proc = proc_features(rows, idx)[order]
enc_mean = np.mean([z[t][order] for t in TASKS], 0)
enc_cat = np.hstack([z[t][order] for t in TASKS])

sets = {
    'morgan': morgan_features(rows['Smiles'].tolist()),
    'rdkit_proc': clean(np.hstack([X_rd, X_proc])),
    'enc_mean': clean(enc_mean),
    'enc_mean+proc': clean(np.hstack([enc_mean, X_proc])),
    'enc_concat': clean(enc_cat),
}

print('n=%d, compounds=%d' % (len(y), g.max() + 1))
print('\n%-15s %-6s %14s' % ('features', 'learner', 'R2 (mean±sd)'))
for name, X in sets.items():
    for kind in ('ridge', 'xgb'):
        mu, sd = repeated(X, y, g, kind)
        print('%-15s %-6s %8.3f ± %.3f' % (name, kind, mu, sd), flush=True)
