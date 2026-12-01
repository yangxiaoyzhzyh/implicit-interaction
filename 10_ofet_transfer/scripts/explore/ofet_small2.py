# -*- coding: utf-8 -*-
"""ofet_small2.py —— 低标签量下：指纹+XGB 与 编码器+MLP

10%、20% 训练比例；测试集不变；分层 10 折 × 10 种子；指标 macro-F1。
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import TASKS, clean, rdkit_features  # noqa: E402

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
SEEDS = 10
FRACS = (0.1, 0.2)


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


def make_xgb(n_cls, seed):
    from xgboost import XGBClassifier
    kw = dict(n_estimators=200, max_depth=4, learning_rate=0.06,
              subsample=0.8, colsample_bytree=0.8, tree_method='hist',
              n_jobs=8, random_state=seed, verbosity=0)
    if n_cls > 2:
        kw.update(objective='multi:softprob', num_class=n_cls)
    return XGBClassifier(**kw)


def make_mlp(n_cls, seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=600,
                      early_stopping=True, validation_fraction=0.2,
                      n_iter_no_change=25, random_state=seed))


def run(X, y, frac, learner, seeds=SEEDS):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    f1s = []
    n_cls = len(np.unique(y))
    for s in range(seeds):
        rng = np.random.default_rng(s)
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=s).split(X, y):
            if frac < 1.0:
                keep = []
                for c in np.unique(y[tr]):
                    idx = tr[y[tr] == c]
                    k = max(2, int(round(len(idx) * frac)))
                    keep.append(rng.choice(idx, size=k, replace=False))
                tr = np.concatenate(keep)
            m = (make_xgb(n_cls, s) if learner == 'xgb' else make_mlp(n_cls, s))
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1s.append(f1_score(y, pred, average='macro'))
    return float(np.mean(f1s)), float(np.std(f1s))


z = np.load(CACHE, allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
df = pd.read_csv(CSV, encoding='utf-8-sig')
order = np.array([idx[s] for s in df['Smiles']])

enc = clean(np.hstack([z[t][order] for t in TASKS]))
fp = np.hstack([morgan_r8(df['Smiles'].tolist()),
                desc_filtered(df['Smiles'].tolist())])

mob = pd.to_numeric(df['Max mobility proxy'], errors='coerce').to_numpy(float)
ct = df['Type of carriers'].astype(str).str.strip().str.lower()
tasks = {'mobility': (mob >= 0.5).astype(int),
         'carrier': ct.map({'p': 0, 'n': 1, 'ambipolar': 2}).astype(int).to_numpy()}

print('n=%d' % len(df))
print('\n%-10s %-6s %-14s %16s' % ('task', 'frac', 'arm', 'macro-F1'))
for task, y in tasks.items():
    for frac in FRACS:
        for name, X, learner in (('fp+xgb', fp, 'xgb'), ('enc+xgb', enc, 'xgb'),
                                 ('enc+mlp', enc, 'mlp')):
            mu, sd = run(X, y, frac, learner)
            print('%-10s %-6.0f%% %-14s %6.3f±%.3f' % (task, 100 * frac, name, mu, sd),
                  flush=True)
