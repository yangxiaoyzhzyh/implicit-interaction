# -*- coding: utf-8 -*-
"""swap_models.py — GraphDTA-GIN 原版基线 + 配体分支换成聚合编码器向量的版本

- GINConvNet：直接从 GraphDTA 官方仓库的 models/ginconv.py 导入，未改一行
  （5 层 GIN，78 维原子特征，global add pool，fc1_xd=Linear(32,128)）。
  官方仓库位置用环境变量 GRAPHDTA_ROOT 指定，默认 11_dta_transfer/GraphDTA/。
- PooledLigandNet：蛋白 CNN 分支、拼接与读出层逐层照抄 GINConvNet，
  只把配体分支 [图 -> GIN×5 -> pool -> Linear(32,128)] 替换成
  [聚合编码器向量（降维后 k 维）-> Linear(k,128)]。
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))


def _find_graphdta():
    cands = [os.environ.get('GRAPHDTA_ROOT'),
             os.path.join(ROOT, 'GraphDTA'),
             os.path.abspath(os.path.join(ROOT, '..', 'GraphDTA'))]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, 'models')):
            return os.path.abspath(c)
    return os.path.abspath(os.path.join(ROOT, 'GraphDTA'))


REF = _find_graphdta()
if REF not in sys.path:
    sys.path.insert(0, REF)

from models.ginconv import GINConvNet  # noqa: E402


class PooledLigandNet(nn.Module):
    """GraphDTA-GIN 的配体编码替换版：2048=8×256 聚合向量 → Linear(2048→128)。

    蛋白分支与读出层的层名、维度、dropout、forward 顺序与 GINConvNet 完全一致：
        embedding_xt(26,128) -> conv_xt_1(1000->32,k=8) -> view(32*121) -> fc1_xt
        concat(drug 128, protein 128) -> fc1(256,1024) -> fc2(1024,256) -> out(256,1)
    """

    def __init__(self, n_output=1, num_features_xt=25, n_filters=32,
                 embed_dim=128, output_dim=128, dropout=0.2, lig_dim=2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.n_output = n_output
        # 配体分支：冻结的聚合编码器向量 -> 可训练线性投影（替代 5 层 GIN）
        self.fc1_xd = nn.Linear(lig_dim, output_dim)

        # 1D convolution on protein sequence（与 GINConvNet 完全一致）
        self.embedding_xt = nn.Embedding(num_features_xt + 1, embed_dim)
        self.conv_xt_1 = nn.Conv1d(in_channels=1000, out_channels=n_filters,
                                   kernel_size=8)
        self.fc1_xt = nn.Linear(32 * 121, output_dim)

        # combined layers（与 GINConvNet 完全一致）
        self.fc1 = nn.Linear(256, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.out = nn.Linear(256, self.n_output)

    def forward(self, data):
        x = data.x                      # [B, 2048] 聚合向量
        target = data.target            # [B, 1000]

        x = F.relu(self.fc1_xd(x))
        x = F.dropout(x, p=0.2, training=self.training)

        embedded_xt = self.embedding_xt(target)
        conv_xt = self.conv_xt_1(embedded_xt)
        xt = conv_xt.view(-1, 32 * 121)
        xt = self.fc1_xt(xt)

        xc = torch.cat((x, xt), 1)
        xc = self.fc1(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        xc = self.fc2(xc)
        xc = self.relu(xc)
        xc = self.dropout(xc)
        out = self.out(xc)
        return out


def build_model(arm, lig_dim=2048):
    if arm == 'gin':
        return GINConvNet()
    if arm == 'pooled':
        return PooledLigandNet(lig_dim=lig_dim)
    raise ValueError('unknown arm: %s' % arm)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
