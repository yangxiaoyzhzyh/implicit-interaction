# -*- coding: utf-8 -*-
"""ofet_classify_inc.py —— 按 SI 的纳入标准筛行，再跑与论文同协议的分类

纳入标准（SI S1）：制备方法、溶剂、器件构型、退火温度、迁移率、分子量 六项齐全；
阈值 μ > 0.5 记为 High；分层 10 折 × 10 种子；XGBoost；特征只用 enc。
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

CSV = r'C:\Users\yangx\v3-mixture-token\atomformer_paper\paper_v3\_deliver\ofetnow.csv'
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
NEED = ['Fabrication method', 'Spin coating solvent', 'Device architectures',
        'Annealing temperature', 'Mn(Kda)', 'Max mobility proxy']
SEEDS = 10


def main():
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    z = np.load(CACHE, allow_pickle=True)
    smiles = list(z['smiles'])
    idx = {s: i for i, s in enumerate(smiles)}
    df = pd.read_csv(CSV, encoding='utf-8-sig')

    m = df[NEED].notna().all(axis=1)
    df = df.loc[m].reset_index(drop=True)

    order = np.array([idx[s] for s in df['Smiles']])
    enc = clean(np.hstack([z[t][order] for t in TASKS]))

    mob = pd.to_numeric(df['Max mobility proxy'], errors='coerce').to_numpy(float)
    ct = df['Type of carriers'].astype(str).str.strip().str.lower()
    tasks = {
        'mobility': (mob > 0.5).astype(int),
        'carrier': ct.map({'p': 0, 'n': 1, 'ambipolar': 2}).astype(int).to_numpy(),
    }
    print('rows after inclusion filter: %d' % len(df))
    print('mobility high %d / low %d | carrier %s'
          % (int(tasks['mobility'].sum()), int((1 - tasks['mobility']).sum()),
             ct.value_counts().to_dict()))

    print('\n%-12s %16s' % ('task', 'macro-F1      acc'))
    for name, y in tasks.items():
        f1s, accs = [], []
        n_cls = len(np.unique(y))
        for s in range(SEEDS):
            pred = np.zeros_like(y)
            for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                          random_state=s).split(enc, y):
                kw = dict(n_estimators=200, max_depth=4, learning_rate=0.06,
                          subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                          n_jobs=8, random_state=s, verbosity=0)
                if n_cls > 2:
                    kw.update(objective='multi:softprob', num_class=n_cls)
                model = XGBClassifier(**kw).fit(enc[tr], y[tr])
                pred[te] = model.predict(enc[te])
            f1s.append(f1_score(y, pred, average='macro'))
            accs.append(accuracy_score(y, pred))
        print('%-12s %6.3f±%.3f  %6.3f±%.3f'
              % (name, np.mean(f1s), np.std(f1s), np.mean(accs), np.std(accs)), flush=True)


if __name__ == '__main__':
    main()
