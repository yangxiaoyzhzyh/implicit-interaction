# -*- coding: utf-8 -*-
"""ofet_prune.py —— 对聚合编码器的 2048 维做重要性剪枝，看无关维度去掉后性能如何

协议：官方 OFETnow-ML 管线（512→510 行、他们的 10 个 CV 种子、XGBoost、
     迁移率指标 = High 类 F1；载流子 = macro-F1）。
剪枝：每折内部用训练部分拟合 XGB 取 gain 重要性，取 top-k 维重训后测试；
     加工/器件的 45 维始终保留（不参与剪枝）。
k：不剪 / 1024 / 512 / 256 / 128 / 64 / 32
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import TASKS, clean  # noqa: E402

ML = os.path.join(HERE, '..', '..', 'ofetnow_ml')
SEEDS = [int(x) for x in open(os.path.join(ML, 'models', 'cv_random_seeds.txt'),
                              encoding='utf-8').read().split()]
KS = [1024, 512, 256, 128, 64, 32]
HP_MOB = dict(n_estimators=139, max_depth=8, learning_rate=0.08869121921442981,
              subsample=0.6404672548436904, colsample_bytree=0.6943386448447411,
              eval_metric='logloss')
HP_TYPE = dict(n_estimators=200, max_depth=9, learning_rate=0.1807997402055997,
               subsample=0.7792221958558263, colsample_bytree=0.5316261237102475,
               objective='multi:softprob', num_class=3, eval_metric='mlogloss')


def make_xgb(y, kind, seed):
    from xgboost import XGBClassifier
    kw = dict(HP_MOB if kind == 'mobility' else HP_TYPE, random_state=seed)
    return XGBClassifier(**kw)


def cv_pruned(X_enc, X_proc, y, kind, ks):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    X = np.hstack([X_proc, X_enc])          # 前 45 列是加工/器件，永不剪
    n_proc = X_proc.shape[1]
    res = {k: [] for k in ks}
    res['none'] = []
    for s in SEEDS:
        pred = {k: np.zeros_like(y) for k in ks}
        pred['none'] = np.zeros_like(y)
        for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=s).split(X, y):
            rank_m = make_xgb(y, kind, s).fit(X[tr], y[tr])
            pred['none'][te] = rank_m.predict(X[te])
            imp = rank_m.feature_importances_[n_proc:]     # 只对编码器维排序
            order = np.argsort(-imp)
            for k in ks:
                sel = order[:k]
                Xtr = np.hstack([X_proc[tr], X_enc[tr][:, sel]])
                Xte = np.hstack([X_proc[te], X_enc[te][:, sel]])
                m = make_xgb(y, kind, s).fit(Xtr, y[tr])
                pred[k][te] = m.predict(Xte)
        for k in ks + ['none']:
            res[k].append(f1_score(y, pred[k], average='macro'
                                   if kind == 'carrier' else 'binary',
                                   pos_label=1 if kind == 'mobility' else None))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}


z = np.load(os.path.join(HERE, '..', 'cache', 'ofet_enc.npz'), allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
MLDIR = os.path.join(ML, 'data')
Xf = pd.read_csv(os.path.join(MLDIR, 'training_features.csv'))
yf = pd.read_csv(os.path.join(MLDIR, 'training_targets.csv'))
exp = pd.read_csv(os.path.join(ML, 'data', 'ofetnow_export_fulldata_updated.csv'),
                  encoding='utf-8-sig')

# 指纹对齐（与 ofet_swap 相同）
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402
RDLogger.DisableLog('rdApp.*')


def fp8(s):
    m = Chem.MolFromSmiles(s)
    v = np.zeros(2048, np.uint8)
    if m is not None:
        a = AllChem.GetMorganFingerprintAsBitVect(m, 8, nBits=2048)
        v[np.array(a.GetOnBits(), dtype=int)] = 1
    return v.tobytes()


key = {}
for i, s in enumerate(exp['Smiles'].tolist()):
    key.setdefault(fp8(s), []).append(i)
mcols = [c for c in Xf.columns if c.startswith('Morgan_')]
mapping = []
for i in range(len(Xf)):
    b = Xf.iloc[i][mcols].to_numpy(np.uint8).tobytes()
    cands = key.get(b, [])
    mapping.append(cands[0] if cands else -1)
mapping = np.array(mapping)
keep = mapping >= 0
Xf = Xf.loc[keep].reset_index(drop=True)
yf = yf.loc[keep].reset_index(drop=True)
row_idx = mapping[keep]

enc_all = np.stack([z[t][[idx[exp['Smiles'].iloc[j]] for j in row_idx]] for t in TASKS])
enc = clean(enc_all.mean(0))
proc_cols = [c for c in Xf.columns if not c.startswith('Morgan_')
             and not c.startswith('RDKitDesc_')]
PROC = Xf[proc_cols].to_numpy(float)
print('rows %d | enc %s | proc %s' % (len(Xf), enc.shape, PROC.shape))

y_mob = yf['labels1'].to_numpy()
y_typ = yf['labels2'].to_numpy()
print('\n迁移率（High 类 F1）')
r = cv_pruned(enc, PROC, y_mob, 'mobility', KS)
for k in ['none'] + KS:
    mu, sd = r[k]
    print('  %-6s %6.3f ± %.3f' % (k, mu, sd), flush=True)

print('\n载流子（macro-F1）')
r = cv_pruned(enc, PROC, y_typ, 'carrier', KS)
for k in ['none'] + KS:
    mu, sd = r[k]
    print('  %-6s %6.3f ± %.3f' % (k, mu, sd), flush=True)
