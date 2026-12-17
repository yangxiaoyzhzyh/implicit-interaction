# -*- coding: utf-8 -*-
"""reduce_features.py — 三种监督式代理模型，对 2048 维聚合编码向量做降维

在官方 train 池内、固定划分（split-seed=42, val-frac=0.2）的**训练部分**上做，
不接触 val 与 test（`train_swap.py` 的划分公式与此一致，且跨 seed 固定同一划分）。

目标（药物级）：t_d = 药物 d 在 selection-train 各对上的 (y − 蛋白均值) 的平均，
蛋白均值也只用 selection-train 估计（去掉蛋白主效应后的配体信号）。
预测变量：X_d = lig_vec[d]（2048 维，标准化后）。

三种方法：
  1. ridge : Ridge 回归；按 |coef| 排序，k 用 5 折（按药物）CV 的 MSE 选；
             输出选中的维度索引。
  2. enet  : ElasticNetCV（L1/L2 稀疏，l1_ratio∈{0.3,0.7,1.0}、alpha 网格内 5 折药物级
             CV 选），选非零系数维度（按 |coef| 降序），输出维度索引。
  3. tree  : XGBoost(hist) 递归特征消除（OFETNow 的 RFECV 做法，回归版）：
             每轮用 feature_importances_ 剪掉 step 个最不重要维度
             （剩余>500 时 step=100，≤500 时 step=20，min_features=32），
             每轮用 3 折（按药物）CV MSE 打分，取 CV 最优的子集；输出维度索引。
  （早期版本的 pls 方法保留在文件里可复现，但默认运行不再包含它：成分数只有 2/16，效果差。）

产物：data/reduced/<ds>.pt 与 data/reduced/<ds>_summary.json
服务器端训练只读这些文件（不需要 xgboost / sklearn）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import Ridge, ElasticNetCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))


def selection_split(n_train, split_seed=42, val_frac=0.2):
    """与 train_swap.py 完全一致：从官方 train 池按对随机切 val。"""
    perm = np.random.RandomState(split_seed).permutation(n_train)
    n_val = max(1, int(round(val_frac * n_train)))
    return perm[n_val:], perm[:n_val]


def drug_level_target(tr, sel_rows, n_prot):
    drug = tr['drug'].numpy()[sel_rows]
    prot = tr['prot'].numpy()[sel_rows]
    y = tr['y'].numpy()[sel_rows].astype(np.float64)
    p_sum = np.bincount(prot, weights=y, minlength=n_prot)
    p_cnt = np.bincount(prot, minlength=n_prot)
    p_mean = p_sum / np.maximum(p_cnt, 1)
    y_res = y - p_mean[prot]
    uniq = np.unique(drug)
    t = np.array([y_res[drug == d].mean() for d in uniq], dtype=np.float64)
    w = np.array([(drug == d).sum() for d in uniq], dtype=np.float64)
    return uniq.astype(np.int64), t, w


def cv_mse(X, t, folds, fit_predict):
    mses = []
    for tr_i, va_i in folds:
        pred = fit_predict(X[tr_i], t[tr_i], X[va_i])
        mses.append(float(np.mean((pred - t[va_i]) ** 2)))
    return float(np.mean(mses))


def r2_of(mse, t):
    return float(1.0 - mse / np.var(t))


def run_ridge(X, t, n_drug, seed, n_jobs):
    t0 = time.time()
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(X))
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    alpha_mse = []
    for a in alphas:
        m = cv_mse(X, t, folds, lambda Xtr, ytr, Xva, a=a:
                   Ridge(alpha=a, solver='auto').fit(Xtr, ytr).predict(Xva))
        alpha_mse.append(m)
    best_alpha = alphas[int(np.argmin(alpha_mse))]
    print('  [ridge] alpha CV MSE:', ['%.4f' % v for v in alpha_mse],
          '-> alpha', best_alpha, flush=True)
    coef = Ridge(alpha=best_alpha, solver='auto').fit(X, t).coef_
    order = np.argsort(-np.abs(coef), kind='stable')
    p = X.shape[1]
    grid = [16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
    grid = [k for k in grid if k < p] + [p]
    curve = []
    for k in grid:
        idx = order[:k]
        m = cv_mse(X[:, idx], t, folds, lambda Xtr, ytr, Xva:
                   Ridge(alpha=best_alpha, solver='auto').fit(Xtr, ytr).predict(Xva))
        curve.append((int(k), m))
        print('    k=%4d cv_mse=%.4f (R2 %.4f)' % (k, m, r2_of(m, t)), flush=True)
    best_k, best_mse = min(curve, key=lambda r: (r[1], r[0]))
    idx = order[:best_k].astype(np.int64)
    out = dict(idx=torch.from_numpy(idx), k=int(best_k), alpha=float(best_alpha),
               cv_mse=float(best_mse), cv_r2=float(r2_of(best_mse, t)),
               curve=[dict(k=k, mse=m, r2=r2_of(m, t)) for k, m in curve],
               sec=round(time.time() - t0, 1))
    print('  [ridge] selected k=%d cv_mse=%.4f (%.1fs)'
          % (best_k, best_mse, out['sec']), flush=True)
    return out


def run_enet(X, t, seed):
    """ElasticNetCV：L1/L2 稀疏嵌入选择；l1_ratio/alpha 由 5 折药物级 CV 选。"""
    import warnings
    t0 = time.time()
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    alphas = np.logspace(-3, 0, 12)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = ElasticNetCV(l1_ratio=[0.3, 0.7, 1.0], alphas=alphas, cv=folds,
                         max_iter=5000, tol=1e-3, n_jobs=1,
                         random_state=seed).fit(X, t)
    coef = np.asarray(m.coef_).ravel()
    nz = np.flatnonzero(np.abs(coef) > 1e-8)
    # 若全为 0（极端情况）则至少保留 |coef| 最大的 16 个
    if len(nz) == 0:
        nz = np.argsort(-np.abs(coef))[:16]
    order = nz[np.argsort(-np.abs(coef[nz]), kind='stable')].astype(np.int64)
    mp = np.asarray(m.mse_path_)
    fold_axis = [i for i, s in enumerate(mp.shape) if s == 5][0]
    best_mse = float(mp.mean(axis=fold_axis).min())
    out = dict(idx=torch.from_numpy(order), k=int(len(order)),
               alpha=float(m.alpha_), l1_ratio=float(m.l1_ratio_),
               n_zero=int(len(coef) - len(order)),
               cv_mse=best_mse, cv_r2=float(r2_of(best_mse, t)),
               sec=round(time.time() - t0, 1))
    print('  [enet] alpha=%.5g l1_ratio=%.2f selected k=%d cv_mse=%.4f (R2 %.4f) (%.1fs)'
          % (out['alpha'], out['l1_ratio'], out['k'], out['cv_mse'],
             out['cv_r2'], out['sec']), flush=True)
    return out


def run_pls(X, t, lig_vec_all, seed):
    t0 = time.time()
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(X))
    n = X.shape[0]
    min_fold_train = n - int(np.ceil(n / 5.0))
    max_comp = min(64, min_fold_train - 1, X.shape[1])
    grid = [k for k in [2, 4, 8, 16, 24, 32, 48, 64] if k <= max_comp]
    curve = []
    for k in grid:
        m = cv_mse(X, t, folds, lambda Xtr, ytr, Xva, k=k:
                   PLSRegression(n_components=k, scale=False)
                   .fit(Xtr, ytr).predict(Xva).ravel())
        curve.append((int(k), m))
        print('    n_comp=%2d cv_mse=%.4f (R2 %.4f)' % (k, m, r2_of(m, t)), flush=True)
    best_k, best_mse = min(curve, key=lambda r: (r[1], r[0]))
    pls = PLSRegression(n_components=best_k, scale=False).fit(X, t)
    feats = pls.transform(lig_vec_all.astype(np.float64)).astype(np.float32)
    assert feats.shape == (lig_vec_all.shape[0], best_k), feats.shape
    assert np.isfinite(feats).all()
    out = dict(features=torch.from_numpy(feats), k=int(best_k),
               cv_mse=float(best_mse), cv_r2=float(r2_of(best_mse, t)),
               curve=[dict(k=k, mse=m, r2=r2_of(m, t)) for k, m in curve],
               sec=round(time.time() - t0, 1))
    print('  [pls] selected n_components=%d cv_mse=%.4f (%.1fs)'
          % (best_k, best_mse, out['sec']), flush=True)
    return out


def run_tree(X, t, seed, n_jobs, n_estimators=100, max_depth=6,
             lr=0.1, cv_folds=3, min_features=32, max_bin=64):
    import xgboost as xgb
    t0 = time.time()
    p = X.shape[1]
    folds = list(KFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(X))
    kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
              tree_method='hist', max_bin=max_bin, n_jobs=n_jobs,
              random_state=seed, verbosity=0)

    def cv_score(cols):
        mses = []
        for tr_i, va_i in folds:
            m = xgb.XGBRegressor(**kw)
            m.fit(X[tr_i][:, cols], t[tr_i])
            pred = m.predict(X[va_i][:, cols])
            mses.append(float(np.mean((pred - t[va_i]) ** 2)))
        return float(np.mean(mses))

    remaining = np.arange(p, dtype=np.int64)
    best = dict(mse=float('inf'), k=-1, keep=None)
    trace = []
    it = 0
    while True:
        it += 1
        m = xgb.XGBRegressor(**kw).fit(X[:, remaining], t)
        imp = m.feature_importances_
        score = cv_score(remaining)
        trace.append(dict(k=int(len(remaining)), mse=score, r2=r2_of(score, t)))
        improved = score < best['mse']
        if improved:
            best = dict(mse=score, k=int(len(remaining)), keep=remaining.copy())
        print('    iter %2d k=%4d cv_mse=%.4f (R2 %.4f)%s'
              % (it, len(remaining), score, r2_of(score, t), ' *' if improved else ''),
              flush=True)
        n = len(remaining)
        if n <= min_features:
            break
        step = 20 if n <= 500 else 100
        n_drop = min(step, n - min_features)
        order = np.argsort(imp, kind='stable')
        keep_pos = np.sort(order[n_drop:])
        remaining = remaining[keep_pos]

    idx = np.sort(best['keep']).astype(np.int64)
    out = dict(idx=torch.from_numpy(idx), k=int(best['k']),
               cv_mse=float(best['mse']), cv_r2=float(r2_of(best['mse'], t)),
               curve=trace, sec=round(time.time() - t0, 1),
               params=dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=lr, cv_folds=cv_folds,
                           max_bin=max_bin,
                           min_features=min_features, step='100/500->20'))
    print('  [tree] selected k=%d cv_mse=%.4f (%.1fs)'
          % (best['k'], best['mse'], out['sec']), flush=True)
    return out


def process(ds, args):
    t0 = time.time()
    payload = torch.load(os.path.join(args.data_dir, ds + '.pt'),
                         map_location='cpu', weights_only=False)
    tr = payload['train']
    lig_vec = payload['lig_vec'].numpy().astype(np.float64)   # [n_drugs, 2048]
    n_train = len(tr['y'])
    sel_rows, val_idx = selection_split(n_train, args.split_seed, args.val_frac)
    uniq, t, w = drug_level_target(tr, sel_rows, len(payload['prot_tokens']))
    X = lig_vec[uniq]
    mean_t = float(t.mean())
    t_centered = t - mean_t
    var_t = float(np.var(t_centered))
    print('=== %s: selection-train pairs %d | drugs %d | target std %.4f | lig %s'
          % (ds, len(sel_rows), len(uniq), np.sqrt(var_t), X.shape), flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_pt = os.path.join(args.out_dir, ds + '.pt')
    old_methods = {}
    if args.merge_existing and os.path.exists(out_pt):
        old = torch.load(out_pt, map_location='cpu', weights_only=False)
        old_methods = dict(old.get('methods', {}))
        print('  [merge] existing methods:', sorted(old_methods.keys()), flush=True)

    methods = {}
    if 'ridge' in args.methods:
        methods['ridge'] = run_ridge(X, t_centered, len(uniq), args.split_seed,
                                     args.n_jobs)
    if 'enet' in args.methods:
        methods['enet'] = run_enet(X, t_centered, args.split_seed)
    if 'pls' in args.methods:
        methods['pls'] = run_pls(X, t_centered, lig_vec, args.split_seed)
    if 'tree' in args.methods:
        methods['tree'] = run_tree(
            X, t_centered, args.split_seed, args.n_jobs,
            n_estimators=args.tree_trees, max_depth=args.tree_depth,
            lr=args.tree_lr, cv_folds=args.tree_cv_folds,
            min_features=args.tree_min_features, max_bin=args.tree_max_bin)

    all_methods = dict(old_methods)
    all_methods.update(methods)
    torch.save(dict(
        dataset=ds, split_seed=args.split_seed, val_frac=args.val_frac,
        val_idx=torch.from_numpy(val_idx.astype(np.int64)),
        train_idx=torch.from_numpy(sel_rows.astype(np.int64)),
        drugs_used=torch.from_numpy(uniq),
        target_mean=mean_t, target_var=var_t,
        target='drug-level mean of (y - protein mean over selection-train pairs)',
        methods={k: {kk: vv for kk, vv in v.items()}
                 for k, v in all_methods.items()},
    ), out_pt)
    summary_path = os.path.join(args.out_dir, ds + '_summary.json')
    old_summary = {}
    if os.path.exists(summary_path):
        try:
            old_summary = json.load(open(summary_path))
        except Exception:
            old_summary = {}
    summary = dict(
        dataset=ds, split_seed=args.split_seed, val_frac=args.val_frac,
        n_selection_pairs=int(len(sel_rows)), n_drugs=int(len(uniq)),
        target_var=var_t, elapsed_sec=round(time.time() - t0, 1),
        methods={},
    )
    if isinstance(old_summary.get('methods'), dict):
        summary['methods'].update(old_summary['methods'])
    summary['methods'].update(
        {k: {kk: vv for kk, vv in v.items() if kk not in ('features', 'idx')}
         for k, v in methods.items()})
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('saved %s (%.1f MB) & summary json | total %.1fs'
          % (out_pt, os.path.getsize(out_pt) / 1e6, time.time() - t0), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['davis', 'kiba'])
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data', 'reduced'))
    ap.add_argument('--methods', nargs='+', default=['ridge', 'enet', 'tree'])
    ap.add_argument('--merge-existing', action='store_true',
                    help='只加新方法到已有 data/reduced/<ds>.pt，保留旧方法')
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--n-jobs', type=int, default=22)
    ap.add_argument('--tree-trees', type=int, default=100)
    ap.add_argument('--tree-depth', type=int, default=6)
    ap.add_argument('--tree-lr', type=float, default=0.1)
    ap.add_argument('--tree-cv-folds', type=int, default=3)
    ap.add_argument('--tree-min-features', type=int, default=32)
    ap.add_argument('--tree-max-bin', type=int, default=64)
    args = ap.parse_args()
    for ds in args.datasets:
        process(ds, args)
