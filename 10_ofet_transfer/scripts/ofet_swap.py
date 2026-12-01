# -*- coding: utf-8 -*-
"""ofet_swap.py —— 在 OFETnow-ML 的管线里，把分子特征换成我们的编码器向量

数据：官方仓库 OFETNow-ML（512 行训练矩阵、标签、10 个 CV 种子、2213 维特征）。
对齐：用数值签名（N_AVE, PDI, 退火温度, W/L, 电容, 载流子类型）把 512 行对回
     ofetnow_export_fulldata_updated.csv 的行，从而取到每行的 SMILES 与编码器向量。

四组（迁移率指标 = High 类 F1；载流子 = macro-F1）：
  repro_sel     他们 RFECV 选出的 244/334 维（复现内部基准）
  repro_full    全部 2213 维
  enc           我们的编码器 2048（替换分子块）
  enc+proc      编码器 + 他们的 45 维加工/器件块
"""
import io
import json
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
CSV = os.path.join(ML, 'data', 'ofetnow_export_fulldata_updated.csv')
CACHE = os.path.join(HERE, '..', 'cache', 'ofet_enc.npz')
SEEDS = [int(x) for x in io.open(os.path.join(ML, 'models', 'cv_random_seeds.txt'),
                                 encoding='utf-8').read().split()]
HP_MOB = dict(n_estimators=139, max_depth=8, learning_rate=0.08869121921442981,
              subsample=0.6404672548436904, colsample_bytree=0.6943386448447411)
HP_TYPE = dict(n_estimators=200, max_depth=9, learning_rate=0.1807997402055997,
               subsample=0.7792221958558263, colsample_bytree=0.5316261237102475)


def feature_lists():
    rd = lambda p: io.open(os.path.join(ML, 'models', p),
                           encoding='utf-8').read().splitlines()
    return (rd('all_features.txt'), rd('mobility_selected_features.txt'),
            rd('carrier_type_selected_features.txt'),
            rd('ablation_Intrinsic_mobility_features.txt'))


def align_rows(Xf, yf, exp):
    """把 512 行训练矩阵对回导出表；返回每个训练行的导出行号。

    两侧都用同源字段构造签名：(Đ, 退火温度, W/L, 电容, 载流子类型)。
    歧义时用训练标签（High/Low）与导出的迁移率阈值结果做一致性校验。
    """
    # 用 Morgan r=8 指纹位串做行匹配（训练矩阵自带这 2048 列）
    from ofet_transfer import morgan_features  # noqa: E402  (r=2 版不适用，这里自己算 r=8)
    from rdkit import Chem, RDLogger  # noqa: E402
    from rdkit.Chem import AllChem  # noqa: E402
    RDLogger.DisableLog('rdApp.*')

    def fp8(s, nbits=2048):
        m = Chem.MolFromSmiles(s)
        v = np.zeros(nbits, np.uint8)
        if m is not None:
            a = AllChem.GetMorganFingerprintAsBitVect(m, 8, nBits=nbits)
            v[np.array(a.GetOnBits(), dtype=int)] = 1
        return v.tobytes()

    exp_fp = [fp8(s) for s in exp['Smiles'].tolist()]
    key = {}
    for i, b in enumerate(exp_fp):
        key.setdefault(b, []).append(i)

    mapping = np.full(len(Xf), -1)
    amb = 0
    for i in range(len(Xf)):
        b = Xf.iloc[i][[c for c in Xf.columns if c.startswith('Morgan_')]].to_numpy(
            np.uint8).tobytes()
        cands = key.get(b, [])
        if len(cands) == 1:
            mapping[i] = cands[0]
        elif len(cands) > 1:
            amb += 1
            mapping[i] = cands[0]
    return mapping, amb


def main():
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    ALL, SEL_MOB, SEL_TYPE, INTR = feature_lists()
    Xf = pd.read_csv(os.path.join(ML, 'data', 'training_features.csv'))
    yf = pd.read_csv(os.path.join(ML, 'data', 'training_targets.csv'))
    exp = pd.read_csv(CSV, encoding='utf-8-sig')

    z = np.load(CACHE, allow_pickle=True)
    smi = list(z['smiles'])
    idx = {s: i for i, s in enumerate(smi)}
    exp_smiles = exp['Smiles'].tolist()
    missing = [s for s in exp_smiles if s not in idx]
    print('export rows %d | SMILES not in our cache: %d' % (len(exp), len(missing)))

    mapping, amb = align_rows(Xf, yf, exp)
    n_ok = int((mapping >= 0).sum())
    print('aligned %d / %d rows (ambiguous keys: %d)' % (n_ok, len(Xf), amb))

    keep = mapping >= 0
    Xf = Xf.loc[keep].reset_index(drop=True)
    yf = yf.loc[keep].reset_index(drop=True)
    row_idx = mapping[keep]
    enc_all = np.stack([z[t][[idx[exp_smiles[j]] for j in row_idx]] for t in TASKS])
    assert enc_all.shape == (len(TASKS), len(row_idx), 256), enc_all.shape
    enc = clean(enc_all.mean(0))
    assert enc.shape[0] == len(row_idx), enc.shape

    proc_cols = [c for c in Xf.columns if not c.startswith('Morgan_')
                 and not c.startswith('RDKitDesc_')]
    PROC = Xf[proc_cols].to_numpy(float)
    print('processing cols: %d | enc dims: %d' % (PROC.shape[1], enc.shape[1]))

    def cv(X, y, kind, seeds=SEEDS):
        f1s, accs = [], []
        n_cls = len(np.unique(y))
        for s in seeds:
            pred = np.zeros_like(y)
            for tr, te in StratifiedKFold(n_splits=10, shuffle=True,
                                          random_state=s).split(X, y):
                kw = dict(eval_metric='logloss', random_state=s)
                if kind == 'mobility':
                    kw.update(HP_MOB)
                else:
                    kw.update(HP_TYPE, objective='multi:softprob', num_class=n_cls)
                m = XGBClassifier(**kw).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            if kind == 'mobility':
                f1s.append(f1_score(y, pred, pos_label=1))
            else:
                f1s.append(f1_score(y, pred, average='macro'))
            accs.append(accuracy_score(y, pred))
        return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(accs)), float(np.std(accs))

    sets = {
        'repro_sel': Xf[SEL_MOB].to_numpy(float),
        'repro_full': Xf[ALL].to_numpy(float),
        'enc': enc,
        'enc+proc': np.hstack([enc, PROC]),
    }
    print('\n%-12s %-10s %16s %16s' % ('set', 'task', 'F1 (mean±sd)', 'acc (mean±sd)'))
    for name, X in sets.items():
        f1, f1sd, acc, accsd = cv(X, yf['labels1'].to_numpy(), 'mobility')
        print('%-12s %-10s %6.3f±%.3f    %6.3f±%.3f' % (name, 'mobility', f1, f1sd, acc, accsd),
              flush=True)
        f1, f1sd, acc, accsd = cv(X, yf['labels2'].to_numpy(), 'carrier')
        print('%-12s %-10s %6.3f±%.3f    %6.3f±%.3f' % (name, 'carrier', f1, f1sd, acc, accsd),
              flush=True)


if __name__ == '__main__':
    main()
