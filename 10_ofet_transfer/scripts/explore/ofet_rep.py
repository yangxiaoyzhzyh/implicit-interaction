# -*- coding: utf-8 -*-
"""ofet_rep.py —— 只比较表征，学习器固定为 ridge

五种表征（8 个编码器 × 256 维）：
  raw      直接拼接 2048
  zblock   每块在训练折内 z-score 后拼接
  l2block  每行每块先 L2 归一后拼接（无拟合，无泄漏）
  ensblk   每块单独 ridge，预测取平均
  pca128   标准化 + PCA(128) + ridge（对照）

划分：按 Compound id 分组的 5 折 × 5 次重复。
目标：log10(Max mobility proxy)。
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import GROUP, TARGET, TASKS  # noqa: E402

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')

from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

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
print('n=%d, compounds=%d, blocks=%d x %d' % (len(y), g.max() + 1, len(blocks), blocks[0].shape[1]))


def run(mode, n_rep=5):
    out = []
    for rep in range(n_rep):
        pred = np.full_like(y, np.nan)
        for tr, te in GroupShuffleSplit(n_splits=5, test_size=0.2,
                                        random_state=rep).split(blocks[0], y, g):
            Btr = [b[tr] for b in blocks]
            Bte = [b[te] for b in blocks]
            if mode == 'raw':
                m = ridge().fit(np.hstack(Btr), y[tr])
                pred[te] = m.predict(np.hstack(Bte))
            elif mode == 'zblock':
                parts_tr, parts_te = [], []
                for a, b in zip(Btr, Bte):
                    mu, sd = a.mean(0), a.std(0) + 1e-8
                    parts_tr.append((a - mu) / sd)
                    parts_te.append((b - mu) / sd)
                m = ridge().fit(np.hstack(parts_tr), y[tr])
                pred[te] = m.predict(np.hstack(parts_te))
            elif mode == 'l2block':
                parts_tr = [a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8) for a in Btr]
                parts_te = [b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8) for b in Bte]
                m = ridge().fit(np.hstack(parts_tr), y[tr])
                pred[te] = m.predict(np.hstack(parts_te))
            elif mode == 'ensblk':
                ps = []
                for a, b in zip(Btr, Bte):
                    ps.append(ridge().fit(a, y[tr]).predict(b))
                pred[te] = np.mean(ps, 0)
            elif mode == 'pca128':
                m = make_pipeline(StandardScaler(), PCA(n_components=128, random_state=0),
                                  RidgeCV(alphas=ALPHAS)).fit(np.hstack(Btr), y[tr])
                pred[te] = m.predict(np.hstack(Bte))
        m_ok = np.isfinite(pred)
        out.append(r2_score(y[m_ok], pred[m_ok]))
    return float(np.mean(out)), float(np.std(out))


print('\n%-10s %16s' % ('representation', 'R2 (mean±sd)'))
for mode in ('raw', 'zblock', 'l2block', 'ensblk', 'pca128'):
    mu, sd = run(mode)
    print('%-10s %8.3f ± %.3f' % (mode, mu, sd), flush=True)
