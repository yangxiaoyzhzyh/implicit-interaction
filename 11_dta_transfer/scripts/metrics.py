# -*- coding: utf-8 -*-
"""metrics.py — 与 GraphDTA utils.py 同定义的评估指标（纯 numpy 实现）

rmse / mse / pearson / spearman / ci 的数值定义与 GraphDTA 官方 utils.py 一致；
CI 用 Fenwick 树做 O(n log n) 向量化，避免其 O(n^2) Python 循环在 KIBA 上过慢。
"""
import numpy as np


def mse(y, f):
    return float(np.mean((np.asarray(y, dtype=float) -
                          np.asarray(f, dtype=float)) ** 2))


def rmse(y, f):
    return float(np.sqrt(mse(y, f)))


def pearson(y, f):
    y = np.asarray(y, dtype=float)
    f = np.asarray(f, dtype=float)
    return float(np.corrcoef(y, f)[0, 1])


def _rankdata(a):
    """平均秩（处理并列），等价 scipy.stats.rankdata 默认行为。"""
    a = np.asarray(a)
    n = len(a)
    sorter = np.argsort(a, kind='mergesort')
    inv = np.empty(n, dtype=np.int64)
    inv[sorter] = np.arange(n)
    s = a[sorter]
    obs = np.r_[True, s[1:] != s[:-1]]
    dense = obs.cumsum()[inv]
    counts = np.r_[np.nonzero(obs)[0], n]
    return 0.5 * (counts[dense] + counts[dense - 1] + 1)


def spearman(y, f):
    y = np.asarray(y, dtype=float)
    f = np.asarray(f, dtype=float)
    return pearson(_rankdata(y), _rankdata(f))


def ci(y, f):
    """Concordance index，定义同 GraphDTA utils.py：只统计 y_i > y_j 的对；
    预测 f_i > f_j 记 1，f_i == f_j 记 0.5，其余记 0。"""
    y = np.asarray(y, dtype=float)
    f = np.asarray(f, dtype=float)
    order = np.argsort(y, kind='mergesort')
    y = y[order]
    f = f[order]
    n = len(y)
    _, inv = np.unique(f, return_inverse=True)
    m = int(inv.max()) + 1 if n else 0
    bit = np.zeros(m + 1, dtype=np.int64)

    def add(i, v):
        i += 1
        while i <= m:
            bit[i] += v
            i += i & -i

    def prefix(i):
        # number of inserted elements with compressed rank < i
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    S = 0.0
    z = 0
    prev = 0
    i = 0
    while i < n:
        j = i
        while j < n and y[j] == y[i]:
            j += 1
        for k in range(i, j):
            r = int(inv[k])
            less = prefix(r)
            eq = prefix(r + 1) - less
            S += less + 0.5 * eq
        z += prev * (j - i)
        for k in range(i, j):
            add(int(inv[k]), 1)
        prev += j - i
        i = j
    return float(S / z) if z > 0 else float('nan')


def evaluate(y, f):
    return dict(mse=mse(y, f), rmse=rmse(y, f), pearson=pearson(y, f),
                spearman=spearman(y, f), ci=ci(y, f))
