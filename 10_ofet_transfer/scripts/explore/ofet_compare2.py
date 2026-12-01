# -*- coding: utf-8 -*-
"""ofet_compare2.py —— 同学习器下比较特征集；可选 PCA（折内拟合）与 MLP 头

学习器
  ridge   StandardScaler → [PCA] → RidgeCV
  mlp     StandardScaler → [PCA] → MLP(128)  （early stopping）
  xgb     XGBoost

PCA 在每一折内部只对训练折拟合（sklearn Pipeline），不会泄漏。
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


def make(kind, pca=None):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    steps = [('sc', StandardScaler())]
    if pca:
        steps.append(('pca', PCA(n_components=pca, random_state=0)))
    if kind == 'ridge':
        steps.append(('m', RidgeCV(alphas=np.logspace(-2, 3, 20))))
    elif kind == 'mlp':
        steps.append(('m', MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-3,
                                        learning_rate_init=1e-3, max_iter=1200,
                                        early_stopping=True, validation_fraction=0.2,
                                        n_iter_no_change=30, random_state=0)))
    return Pipeline(steps)


def cv(X, y, g, kind, pca=None):
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        if kind == 'xgb':
            from xgboost import XGBRegressor
            m = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=8,
                             random_state=0, verbosity=0)
        else:
            m = make(kind, pca)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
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
print('n=%d, compounds=%d, features per encoder=256' % (len(y), g.max() + 1))

X_rd = clean(rdkit_features(rows['Smiles'].tolist()))
X_fp = morgan_features(rows['Smiles'].tolist())
X_proc = proc_features(rows, idx)[order]

sets = {
    'morgan': X_fp,
    'rdkit': X_rd,
    'rdkit_proc': clean(np.hstack([X_rd, X_proc])),
    'enc_mean': clean(np.mean([z[t][order] for t in TASKS], 0)),
    'enc_concat': clean(np.hstack([z[t][order] for t in TASKS])),
}

print('\n%-13s %-6s %-6s %7s %8s' % ('features', 'learner', 'pca', 'R2', 'Spearman'))
for name, X in sets.items():
    for kind, pca in (('ridge', None), ('ridge', 128), ('mlp', None), ('mlp', 128),
                      ('xgb', None)):
        r2, rho = cv(X, y, g, kind, pca)
        print('%-13s %-6s %-6s %7.3f %8.3f'
              % (name, kind, '-' if not pca else pca, r2, rho), flush=True)
