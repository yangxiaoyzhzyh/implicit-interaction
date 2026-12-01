# -*- coding: utf-8 -*-
"""ofet_homo.py —— 同一套特征预测分子层面的 HOMO / LUMO，作为“器件级 vs 分子级”的对照"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import (GROUP, TASKS, clean, morgan_features,  # noqa: E402
                           rdkit_features)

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


def repeated(X, y, g, kind, n_rep=5):
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupShuffleSplit
    out = []
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        for tr, te in GroupShuffleSplit(n_splits=5, test_size=0.2,
                                        random_state=rep).split(X, y, g):
            pred[te] = fit_predict(X[tr], y[tr], X[te], kind)
        m = np.isfinite(pred)
        out.append(r2_score(y[m], pred[m]))
    return float(np.mean(out)), float(np.std(out))


z = np.load(CACHE, allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
df = pd.read_csv(CSV, encoding='utf-8-sig')

for target in ('HOMO (eV)', 'LUMO (eV)'):
    yv = pd.to_numeric(df[target], errors='coerce').to_numpy(float)
    ok = np.isfinite(yv)
    rows = df.loc[ok].reset_index(drop=True)
    y = yv[ok]
    g = pd.factorize(rows[GROUP])[0]
    order = np.array([idx[s] for s in rows['Smiles']])
    enc_mean = clean(np.mean([z[t][order] for t in TASKS], 0))
    enc_cat = clean(np.hstack([z[t][order] for t in TASKS]))
    sets = {
        'morgan': morgan_features(rows['Smiles'].tolist()),
        'rdkit': clean(rdkit_features(rows['Smiles'].tolist())),
        'enc_mean': enc_mean,
        'enc_concat': enc_cat,
    }
    print('\n== %s ==  n=%d, compounds=%d' % (target, len(y), g.max() + 1))
    print('%-12s %-6s %14s' % ('features', 'learner', 'R2 (mean±sd)'))
    for name, X in sets.items():
        for kind in ('ridge', 'xgb'):
            mu, sd = repeated(X, y, g, kind)
            print('%-12s %-6s %8.3f ± %.3f' % (name, kind, mu, sd), flush=True)
