# -*- coding: utf-8 -*-
"""ofet_classify.py —— 沿用 OFETnow 的协议，只替换分子特征

协议（对齐 JACS 2026, 148, 46677）：
    迁移率二分类，阈值 0.5 cm2/Vs；载流子类型三分类（p / ambipolar / n）
    分层 10 折 × N 个随机种子，报告 macro-F1 与 accuracy 的均值±标准差
    模型统一为 XGBoost

两种划分：
    row    按行随机分层（论文的做法；同一高分子的多条器件记录可能分居训练/测试）
    group  按 Compound id 分组（同一高分子的记录只出现在一侧，无泄漏）

特征组：enc（8 个池化编码器向量，2048 维）与 enc+proc（再加器件与加工参数）

对照基准（论文原文）：
    mobility macro-F1：intrinsic-only 0.444，full 0.689（acc 0.767）
    carrier type macro-F1：intrinsic-only 0.537，full 0.666（acc 0.767）
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ofet_transfer import TASKS, clean, proc_features  # noqa: E402

CSV = os.path.abspath(os.path.join(HERE, '..', 'data', 'ofetnow_export.csv'))
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
THRESH = 0.5
SEEDS = 10


def build():
    z = np.load(CACHE, allow_pickle=True)
    smiles = list(z['smiles'])
    idx = {s: i for i, s in enumerate(smiles)}
    df = pd.read_csv(CSV, encoding='utf-8-sig')
    order = np.array([idx[s] for s in df['Smiles']])
    enc = clean(np.hstack([z[t][order] for t in TASKS]))
    proc = clean(proc_features(df, idx)[order])
    grp = pd.factorize(df['Compound id'])[0]

    mob = pd.to_numeric(df['Max mobility proxy'], errors='coerce').to_numpy(float)
    y_mob = (mob >= THRESH).astype(int)

    ct = df['Type of carriers'].astype(str).str.strip().str.lower()
    y_ct = ct.map({'p': 0, 'n': 1, 'ambipolar': 2}).astype(int)

    print('rows %d | mobility high %d / low %d | carrier: %s'
          % (len(df), int(y_mob.sum()), int((1 - y_mob).sum()), ct.value_counts().to_dict()))
    return dict(mobility=(y_mob, enc, proc, grp),
                carrier=(y_ct.to_numpy(), enc, proc, grp))


def run(X, y, g, mode, seeds=SEEDS):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from xgboost import XGBClassifier
    f1s, accs = [], []
    n_cls = len(np.unique(y))
    for s in range(seeds):
        pred = np.zeros_like(y)
        if mode == 'row':
            splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=s).split(X, y)
        else:
            splitter = StratifiedGroupKFold(n_splits=10, shuffle=True,
                                            random_state=s).split(X, y, g)
        for tr, te in splitter:
            kw = dict(n_estimators=200, max_depth=4, learning_rate=0.06,
                      subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                      n_jobs=8, random_state=s, verbosity=0)
            if n_cls > 2:
                kw.update(objective='multi:softprob', num_class=n_cls)
            m = XGBClassifier(**kw)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        f1s.append(f1_score(y, pred, average='macro'))
        accs.append(accuracy_score(y, pred))
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(accs)), float(np.std(accs))


def proc_rows(df):
    """逐行的加工特征（不再按唯一 SMILES 折叠）。"""
    num = df[['Mn(Kda)', 'Annealing temperature', 'Spin coating speed(rpm)',
              'Dispersity(Đ)', 'π-π Spacing', 'd(100)']].apply(
        pd.to_numeric, errors='coerce').to_numpy(np.float32)
    cat = pd.get_dummies(df[['Spin coating solvent', 'Device architectures',
                             'Fabrication method', 'Test environment']].astype(str),
                         dummy_na=True)
    return clean(np.hstack([num, cat.to_numpy(np.float32)]))


def proc_rows_full():
    df = pd.read_csv(CSV, encoding='utf-8-sig')
    return proc_rows(df)


data = build()
print('\n=== row-level splits (paper protocol); proc now per-row ===')
print('%-14s %-16s %16s' % ('task', 'features', 'macro-F1      acc'))
for task, (y, enc, proc0, g) in data.items():
    pr = proc_rows_full()
    for name, X in (('enc', enc), ('enc+proc(fixed)', np.hstack([enc, pr]))):
        f1, f1sd, acc, accsd = run(X, y, g, 'row')
        print('%-14s %-16s %6.3f±%.3f  %6.3f±%.3f'
              % (task, name, f1, f1sd, acc, accsd), flush=True)
