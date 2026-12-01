# -*- coding: utf-8 -*-
"""ofet_stack.py —— 表征侧的两种加强（学习器仍只用 ridge / MLP）

1) block stacking：八个编码器各自 ridge，把它们的样本外预测交给一层非负最小二乘，
   学出每个任务的权重；权重在训练折内部用嵌套 K 折产生 OOF 预测，避免泄漏。
2) MLP：在拼接特征上用内部 GroupKFold 选（隐层、alpha、是否 PCA），再在测试折评估。
   用于检验“编码器在 MLP 上更好”在 OFET 迁移上是否成立。

对照：等权平均（ensblk）与拼接 + ridge。
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import GROUP, TARGET, TASKS  # noqa: E402

from scipy.optimize import nnls  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, GroupShuffleSplit  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
ALPHAS = np.logspace(-2, 3, 20)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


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
blocks = [z[t][order].astype(np.float64) for t in TASKS]
print('n=%d, compounds=%d' % (len(y), g.max() + 1))


def oof_block_preds(tr):
    """训练折内部的嵌套 OOF 预测，形状 (len(tr), 8)。"""
    P = np.zeros((len(tr), len(blocks)))
    for itr, ite in GroupKFold(n_splits=3).split(blocks[0][tr], y[tr], g[tr]):
        a, b = tr[itr], tr[ite]
        for j, B in enumerate(blocks):
            P[ite, j] = ridge().fit(B[a], y[a]).predict(B[b])
    return P


def run_stack(n_rep=5):
    r2s, W = [], []
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        for tr, te in GroupShuffleSplit(n_splits=5, test_size=0.2,
                                        random_state=rep).split(blocks[0], y, g):
            Ptr = oof_block_preds(tr)
            w, _ = nnls(Ptr, y[tr])
            if w.sum() == 0:
                w = np.ones(len(blocks))
            w = w / w.sum()
            W.append(w)
            Pte = np.column_stack([ridge().fit(B[tr], y[tr]).predict(B[te])
                                   for B in blocks])
            pred[te] = Pte @ w
        m = np.isfinite(pred)
        r2s.append(r2_score(y[m], pred[m]))
    return float(np.mean(r2s)), float(np.std(r2s)), np.mean(W, 0)


def run_ens(n_rep=5):
    r2s = []
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        for tr, te in GroupShuffleSplit(n_splits=5, test_size=0.2,
                                        random_state=rep).split(blocks[0], y, g):
            Pte = np.column_stack([ridge().fit(B[tr], y[tr]).predict(B[te])
                                   for B in blocks])
            pred[te] = Pte.mean(1)
        m = np.isfinite(pred)
        r2s.append(r2_score(y[m], pred[m]))
    return float(np.mean(r2s)), float(np.std(r2s))


def run_mlp(n_rep=3):
    """内部 GroupKFold 选超参；网格刻意小，保证跑得完。"""
    grid = [(h, a, p) for h in [(256,), (512,)]
            for a in [1e-4, 1e-3]
            for p in [None, 128]]
    r2s = []
    X = np.hstack(blocks)
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        for tr, te in GroupShuffleSplit(n_splits=5, test_size=0.2,
                                        random_state=rep).split(X, y, g):
            best, best_s = None, -9
            for h, a, p in grid:
                sc = []
                for itr, iva in GroupKFold(n_splits=3).split(X[tr], y[tr], g[tr]):
                    steps = [('sc', StandardScaler())]
                    if p:
                        steps.append(('pca', PCA(n_components=p, random_state=0)))
                    steps.append(('m', MLPRegressor(hidden_layer_sizes=h, alpha=a,
                                                    max_iter=600, early_stopping=True,
                                                    validation_fraction=0.2,
                                                    n_iter_no_change=20,
                                                    random_state=0)))
                    m = Pipeline(steps).fit(X[tr][itr], y[tr][itr])
                    sc.append(r2_score(y[tr][iva], m.predict(X[tr][iva])))
                s = float(np.mean(sc))
                if s > best_s:
                    best_s, best = s, (h, a, p)
            h, a, p = best
            steps = [('sc', StandardScaler())]
            if p:
                steps.append(('pca', PCA(n_components=p, random_state=0)))
            steps.append(('m', MLPRegressor(hidden_layer_sizes=h, alpha=a, max_iter=600,
                                            early_stopping=True, validation_fraction=0.2,
                                            n_iter_no_change=20, random_state=0)))
            m = Pipeline(steps).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        m_ok = np.isfinite(pred)
        r2s.append(r2_score(y[m_ok], pred[m_ok]))
        print('   mlp rep %d: %.3f' % (rep, r2s[-1]), flush=True)
    return float(np.mean(r2s)), float(np.std(r2s))


import os as _os
if _os.environ.get('SKIP_STACK') == '1':
    mu, sd, w = 0.0, 0.0, [1.0] * len(TASKS)
else:
    mu, sd, w = run_stack()
print('\nstack (nnls)   %.3f ± %.3f' % (mu, sd))
print('weights:')
for t, wi in sorted(zip(TASKS, w), key=lambda x: -x[1]):
    print('   %-11s %.3f' % (t, wi))

mu2, sd2 = run_ens()
print('\nequal avg      %.3f ± %.3f' % (mu2, sd2))

mu3, sd3 = run_mlp()
print('\nmlp (tuned)    %.3f ± %.3f' % (mu3, sd3))
