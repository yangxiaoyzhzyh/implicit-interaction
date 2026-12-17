# -*- coding: utf-8 -*-
"""train_swap.py — GraphDTA 官方划分上的配体编码替换实验

用法（GPU 训练；CPU 亦可，较慢）：
    python scripts/train_swap.py --dataset davis --arm gin    --seed 42
    python scripts/train_swap.py --dataset davis --arm pooled --seed 42
    python scripts/train_swap.py --dataset kiba  --arm pooled --seed 43

协议（两臂完全相同，仅配体分支不同）：
    - 数据：data/<ds>.pt（官方 setting1：train=5 个 fold 合并，test=固定 1/6）
    - 验证：从 train 随机抽 --val-frac（按对随机，与 GraphDTA training_validation.py 同）
    - 选模：只按 val MSE 选 best epoch（不读 test），patience 轮无改进早停
    - 评估：加载 best 权重后只在 test 上评一次：MSE/RMSE/Pearson/Spearman/CI
    - 训练：Adam lr=5e-4, batch=512, MSE（与 GraphDTA 原版一致）
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from metrics import evaluate, mse as mse_np  # noqa: E402
from swap_models import build_model, count_params  # noqa: E402


class PairDataset(Dataset):
    def __init__(self, drug, prot, y):
        self.drug = drug.long()
        self.prot = prot.long()
        self.y = y.float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return int(self.drug[i]), int(self.prot[i]), float(self.y[i])


class VectorBatch:
    """pooled 臂的 batch 容器，接口与 PyG Batch 的 forward 所需字段一致。"""

    def __init__(self, x, target, y):
        self.x, self.target, self.y = x, target, y

    def to(self, dev):
        return VectorBatch(self.x.to(dev), self.target.to(dev), self.y.to(dev))


def make_collate(arm, graphs, lig_vec, prot_tokens):
    if arm == 'gin':
        from torch_geometric.data import Batch, Data

        def collate(items):
            data_list = []
            for d, p, yv in items:
                g = graphs[d]
                data_list.append(Data(
                    x=g['x'], edge_index=g['edge_index'],
                    target=prot_tokens[p].unsqueeze(0),
                    y=torch.tensor([yv], dtype=torch.float32)))
            return Batch.from_data_list(data_list)
        return collate

    def collate(items):
        d = torch.tensor([it[0] for it in items], dtype=torch.long)
        p = torch.tensor([it[1] for it in items], dtype=torch.long)
        y = torch.tensor([it[2] for it in items], dtype=torch.float32).view(-1, 1)
        return VectorBatch(lig_vec[d], prot_tokens[p], y)
    return collate


def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            ys.append(batch.y.view(-1, 1).float().cpu().numpy())
            ps.append(out.detach().cpu().numpy())
    return np.concatenate(ys).ravel(), np.concatenate(ps).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['davis', 'kiba'], required=True)
    ap.add_argument('--arm', choices=['gin', 'pooled'], required=True)
    ap.add_argument('--reduce', choices=['none', 'ridge', 'enet', 'pls', 'tree'],
                    default='none',
                    help='pooled 臂的降维方式（读 data/reduced/<ds>.pt；gin 臂只支持 none）')
    ap.add_argument('--reduced-dir', default=os.path.join(ROOT, 'data', 'reduced'))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split-seed', type=int, default=42,
                    help='train/val 划分种子（固定为 42，三 seed 共用同一划分，'
                         '与 reduce_features.py 一致）')
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--out', default=None,
                    help='默认 runs/<dataset>_<arm>_s<seed>')
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=0)
    # 冒烟测试/调试用，默认 None=用全量
    ap.add_argument('--max-train', type=int, default=None)
    ap.add_argument('--max-val', type=int, default=None)
    ap.add_argument('--max-test', type=int, default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available())
                          else ('cpu' if args.device == 'auto' else args.device))
    print('device:', device, '| torch', torch.__version__, flush=True)

    tag = '' if args.reduce == 'none' else ('_' + args.reduce)
    out_dir = args.out or os.path.join(
        ROOT, 'runs', '%s_%s%s_s%d' % (args.dataset, args.arm, tag, args.seed))
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    payload = torch.load(os.path.join(args.data_dir, args.dataset + '.pt'),
                         map_location='cpu', weights_only=False)
    graphs = payload['graphs']
    prot_tokens = payload['prot_tokens'].long()
    lig_vec = payload['lig_vec'].float()
    tr = payload['train']
    te = payload['test']
    n_train_all = len(tr['y'])
    print('[data] %s: drugs %d proteins %d train %d test %d | lig_vec %s'
          % (args.dataset, len(graphs), prot_tokens.shape[0],
             n_train_all, len(te['y']), tuple(lig_vec.shape)), flush=True)

    # 训练池内随机切验证集（划分种子固定为 split_seed，跨 seed 共用）
    rng = np.random.RandomState(args.split_seed)
    perm = rng.permutation(n_train_all)
    n_val = max(1, int(round(args.val_frac * n_train_all)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # 可选的监督降维特征（只用 selection-train 生成，此处只读）
    if args.reduce != 'none':
        if args.arm != 'pooled':
            raise SystemExit('--reduce only applies to --arm pooled')
        red_path = os.path.join(args.reduced_dir, args.dataset + '.pt')
        if not os.path.exists(red_path):
            raise SystemExit('missing reduced features: ' + red_path)
        red = torch.load(red_path, map_location='cpu', weights_only=False)
        assert int(red['split_seed']) == args.split_seed and \
            float(red['val_frac']) == args.val_frac, 'split config mismatch'
        assert np.array_equal(red['val_idx'].numpy(), val_idx), \
            'val split differs from reduced feature split'
        mtd = red['methods'][args.reduce]
        if args.reduce == 'pls':
            lig_vec = mtd['features'].float()
        else:
            lig_vec = lig_vec[:, mtd['idx'].long()]
        print('[reduce] %s k=%d (%s)' % (args.reduce, lig_vec.shape[1],
                                         red['target']), flush=True)
    if args.max_train is not None:
        tr_idx = tr_idx[:args.max_train]
    if args.max_val is not None:
        val_idx = val_idx[:args.max_val]
    te_idx = np.arange(len(te['y']))
    if args.max_test is not None:
        te_idx = te_idx[:args.max_test]
    print('[split] train %d val %d test %d' % (len(tr_idx), len(val_idx), len(te_idx)),
          flush=True)

    def make_ds(idx):
        return PairDataset(tr['drug'][idx], tr['prot'][idx], tr['y'][idx])

    train_ds = make_ds(tr_idx)
    val_ds = make_ds(val_idx)
    test_ds = PairDataset(te['drug'][te_idx], te['prot'][te_idx], te['y'][te_idx])
    collate = make_collate(args.arm, graphs, lig_vec, prot_tokens)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False,
                             collate_fn=collate)

    model = build_model(args.arm, lig_dim=lig_vec.shape[1]).to(device)
    n_total, n_train_p = count_params(model)
    print('[model] arm=%s params total=%d trainable=%d' % (args.arm, n_total, n_train_p),
          flush=True)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float('inf')
    best_epoch = -1
    best_state = None
    no_improve = 0
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_batch = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = loss_fn(out, batch.y.view(-1, 1).float())
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
            n_batch += 1
        epoch_loss = tot_loss / max(1, n_batch)

        yv, pv = predict(model, val_loader, device)
        val_mse = mse_np(yv, pv)
        epochs_run = epoch
        improved = val_mse < best_val - 1e-6
        if improved:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if epoch == 1 or epoch % 10 == 0 or improved or no_improve >= args.patience:
            print('[ep %4d] train_loss %.5f | val_mse %.5f | best_val %.5f @ep %d%s'
                  % (epoch, epoch_loss, val_mse, best_val, best_epoch,
                     ' *' if improved else ''), flush=True)
        if no_improve >= args.patience:
            print('[early stop] no val improvement for %d epochs' % args.patience, flush=True)
            break

    model.load_state_dict(best_state)
    yt, pt = predict(model, test_loader, device)
    test_metrics = evaluate(yt, pt)
    elapsed = time.time() - t_start
    result = dict(
        dataset=args.dataset, arm=args.arm, reduce=args.reduce, seed=args.seed,
        best_epoch=best_epoch, epochs_run=epochs_run, best_val_mse=best_val,
        test=test_metrics, n_train=len(tr_idx), n_val=len(val_idx),
        n_test=len(te_idx), params_total=n_total, params_trainable=n_train_p,
        elapsed_sec=round(elapsed, 1),
        args={k: v for k, v in vars(args).items()},
        protocol='GraphDTA official setting1 split; val-split from train; best by val MSE; test once',
    )
    with open(os.path.join(out_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    torch.save(best_state, os.path.join(out_dir, 'best.pt'))
    with open(os.path.join(out_dir, 'test_pred.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['y_true', 'y_pred'])
        for a, b in zip(yt, pt):
            w.writerow([a, b])
    print('[FINAL] %s %s(reduce=%s) seed %d | best_epoch %d | test MSE %.4f RMSE %.4f '
          'Pearson %.4f Spearman %.4f CI %.4f | %.1fs'
          % (args.dataset, args.arm, args.reduce, args.seed, best_epoch,
             test_metrics['mse'], test_metrics['rmse'], test_metrics['pearson'],
             test_metrics['spearman'], test_metrics['ci'], elapsed), flush=True)


if __name__ == '__main__':
    main()
