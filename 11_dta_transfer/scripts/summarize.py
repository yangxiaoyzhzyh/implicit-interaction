# -*- coding: utf-8 -*-
"""summarize.py — 汇总 runs/*/result.json 为 markdown / csv 表"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=os.path.join(ROOT, 'runs'))
    ap.add_argument('--out-csv', default=None)
    args = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(args.runs, '*', 'result.json'))):
        with open(p) as f:
            r = json.load(f)
        rows.append(dict(dataset=r['dataset'], arm=r['arm'],
                         reduce=r.get('reduce', 'none'), seed=r['seed'],
                         best_epoch=r['best_epoch'], mse=r['test']['mse'],
                         rmse=r['test']['rmse'], pearson=r['test']['pearson'],
                         spearman=r['test']['spearman'], ci=r['test']['ci'],
                         params_total=r['params_total'],
                         path=os.path.basename(os.path.dirname(p))))
    if not rows:
        print('no results found under', args.runs)
        return
    hdr = ['dataset', 'arm', 'reduce', 'seed', 'best_epoch', 'mse', 'rmse', 'pearson',
           'spearman', 'ci', 'params_total', 'path']
    print('| ' + ' | '.join(hdr) + ' |')
    print('|' + '|'.join(['---'] * len(hdr)) + '|')
    for r in rows:
        print('| ' + ' | '.join(
            ('%.4f' % r[k]) if isinstance(r[k], float) else str(r[k]) for k in hdr) + ' |')
    # 按 dataset × arm 聚合（mean ± sample std）
    print()
    for ds in sorted(set(r['dataset'] for r in rows)):
        for arm in sorted(set(r['arm'] for r in rows if r['dataset'] == ds)):
            reds = sorted(set(r['reduce'] for r in rows
                              if r['dataset'] == ds and r['arm'] == arm))
            for red in reds:
                sub = [r for r in rows if r['dataset'] == ds and r['arm'] == arm
                       and r['reduce'] == red]
                if not sub:
                    continue
                def ms(key):
                    v = [s[key] for s in sub]
                    if len(v) == 1:
                        return '%.4f' % v[0]
                    return '%.4f ± %.4f' % (sum(v) / len(v),
                                           (sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5)
                print('%s %-6s reduce=%-5s n=%d | MSE %s | CI %s | Pearson %s | Spearman %s'
                      % (ds, arm, red, len(sub), ms('mse'), ms('ci'),
                         ms('pearson'), ms('spearman')))
    if args.out_csv:
        import csv
        with open(args.out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=hdr)
            w.writeheader()
            w.writerows(rows)
        print('\nsaved', args.out_csv)


if __name__ == '__main__':
    main()
