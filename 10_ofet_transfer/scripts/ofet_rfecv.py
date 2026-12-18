# -*- coding: utf-8 -*-
"""ofet_rfecv.py —— 按论文的三阶段协议对编码器维度做 RFECV，再用存档种子评估

阶段 1  RFECV：粗步长 100（>500 时），细步长 20（<=500 时，论文为 1，此处为省时）；
        内层打分 3 折分层；准则 = High 类 F1（迁移率）/ macro-F1（载流子）。
阶段 2  取 CV 曲线最优的维度数 k*，保留当时的剩余特征集。
阶段 3  用官方 cv_random_seeds.txt 的 10 个种子做分层 10 折，报告均值±标准差。
加工/器件的 45 维与 2048 维编码器向量拼接后一起参与 RFECV，并不固定保留全部 45 维
（本次运行 mobility 保留 15 个、carrier 保留 12 个加工/器件特征）。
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

ML = os.environ.get('OFETNOW_ML', os.path.abspath(os.path.join(HERE, '..', 'ofetnow_ml')))
SEEDS = [int(x) for x in open(os.path.join(ML, 'models', 'cv_random_seeds.txt'),
                              encoding='utf-8').read().split()]
HP = {'mobility': dict(n_estimators=139, max_depth=8, learning_rate=0.08869121921442981,
                       subsample=0.6404672548436904, colsample_bytree=0.6943386448447411,
                       eval_metric='logloss'),
      'carrier': dict(n_estimators=200, max_depth=9, learning_rate=0.1807997402055997,
                      subsample=0.7792221958558263, colsample_bytree=0.5316261237102475,
                      objective='multi:softprob', num_class=3, eval_metric='mlogloss')}
RFECV_KW = {'mobility': dict(n_estimators=100, max_depth=6, learning_rate=0.1,
                             tree_method='hist', n_jobs=8, random_state=0, verbosity=0),
            'carrier': dict(n_estimators=100, max_depth=6, learning_rate=0.1,
                            objective='multi:softprob', num_class=3,
                            tree_method='hist', n_jobs=8, random_state=0, verbosity=0)}


def cv_score(X, y, kind, seed):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier
    f1s = []
    n_cls = len(np.unique(y))
    for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                  random_state=seed).split(X, y):
        kw = dict(HP[kind], random_state=seed)
        if n_cls > 2:
            kw.update(objective='multi:softprob', num_class=n_cls)
        m = XGBClassifier(**kw).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        if kind == 'mobility':
            f1s.append(f1_score(y[te], pred, pos_label=1))
        else:
            f1s.append(f1_score(y[te], pred, average='macro'))
    return float(np.mean(f1s))


def rfecv_curve(X, y, kind, seed0=0):
    from xgboost import XGBClassifier
    n = X.shape[1]
    remaining = list(range(n))
    best = {'score': -1, 'k': n, 'keep': remaining.copy()}
    trace = []

    def score(sub):
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold
        f1s = []
        for tr, te in StratifiedKFold(n_splits=3, shuffle=True,
                                      random_state=seed0).split(X[:, sub], y):
            kw = dict(RFECV_KW[kind])
            if kind == 'carrier':
                kw.update(objective='multi:softprob', num_class=len(np.unique(y)))
            m = XGBClassifier(**kw).fit(X[tr][:, sub], y[tr])
            p = m.predict(X[te][:, sub])
            if kind == 'mobility':
                from sklearn.metrics import f1_score
                f1s.append(f1_score(y[te], p, pos_label=1))
            else:
                from sklearn.metrics import f1_score
                f1s.append(f1_score(y[te], p, average='macro'))
        return float(np.mean(f1s))

    step = 100
    while len(remaining) > 20:
        m = XGBClassifier(**RFECV_KW[kind]).fit(X[:, remaining], y)
        imp = m.feature_importances_
        if len(remaining) <= 500:
            step = 20
        s = score(remaining)
        trace.append((len(remaining), s))
        if s > best['score']:
            best = {'score': s, 'k': len(remaining), 'keep': remaining.copy()}
        drop = np.argsort(imp)[:step]
        remaining = [remaining[i] for i in sorted(set(range(len(remaining))) - set(drop))]
        print('   k=%4d  cvF1=%.4f (best %.4f @ %d)' % (len(remaining), s,
                                                        best['score'], best['k']),
              flush=True)
    return best, trace


def final_eval(X, y, keep, kind):
    Xs = X[:, keep]
    f1s, accs = [], []
    for s in SEEDS:
        f1, _, acc, _ = 0, 0, 0, 0
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import StratifiedKFold
        from xgboost import XGBClassifier
        pred = np.zeros_like(y)
        n_cls = len(np.unique(y))
        for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                      random_state=s).split(Xs, y):
            kw = dict(HP[kind], random_state=s)
            if n_cls > 2:
                kw.update(objective='multi:softprob', num_class=n_cls)
            m = XGBClassifier(**kw).fit(Xs[tr], y[tr])
            pred[te] = m.predict(Xs[te])
        if kind == 'mobility':
            f1s.append(f1_score(y, pred, pos_label=1))
        else:
            f1s.append(f1_score(y, pred, average='macro'))
        accs.append(accuracy_score(y, pred))
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(accs)), float(np.std(accs))


z = np.load(os.path.join(HERE, '..', 'cache', 'ofet_enc.npz'), allow_pickle=True)
smiles = list(z['smiles'])
idx = {s: i for i, s in enumerate(smiles)}
Xf = pd.read_csv(os.path.join(ML, 'data', 'training_features.csv'))
yf = pd.read_csv(os.path.join(ML, 'data', 'training_targets.csv'))
exp = pd.read_csv(os.path.join(ML, 'data', 'ofetnow_export_fulldata_updated.csv'),
                  encoding='utf-8-sig')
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
enc = clean(np.hstack([z[t][[idx[exp['Smiles'].iloc[j]] for j in row_idx]]
                       for t in TASKS]))
proc_cols = [c for c in Xf.columns if not c.startswith('Morgan_')
             and not c.startswith('RDKitDesc_')]
PROC = Xf[proc_cols].to_numpy(float)
X = np.hstack([PROC, enc])
print('X %s (proc %d + enc %d)' % (X.shape, PROC.shape[1], enc.shape[1]))

for kind, y in (('mobility', yf['labels1'].to_numpy()),
                ('carrier', yf['labels2'].to_numpy())):
    print('\n===== RFECV: %s =====' % kind)
    best, trace = rfecv_curve(X, y, kind)
    print('best: k=%d  cvF1=%.4f' % (best['k'], best['score']))
    keep_cols = best['keep']
    f1, f1sd, acc, accsd = final_eval(X, y, keep_cols, kind)
    print('final (10 seeds): F1 %.3f±%.3f  acc %.3f±%.3f  (k=%d)'
          % (f1, f1sd, acc, accsd, len(keep_cols)), flush=True)
