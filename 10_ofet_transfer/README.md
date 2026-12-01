# OFET 迁移实验：RFECV 剪枝后的聚合编码器（10_ofet_transfer）

> 状态：实验完成；结果已写入论文 table 4 与参考文献 *(37)*。脚本为仓库相对路径；`ofetnow_ml/` 需按下表自行克隆（或用环境变量 `OFETNOW_ML` 指定）。
> 结论一句话：在 OFETnow 官方管线与数据上，对聚合编码器的 2048 维做 RFECV 剪枝
> （2048 → 313 / 233 维）后，性能**追平其最优管线、载流子反超**。

## 1. 动机

检验 `A Shaped Encoder Transfers` 的主张能否外推到有机电子学：
OFET 器件性能数据昂贵、缺乏指导理论，若溶液态编码器可迁移，即有应用价值。

## 2. 数据与协议

| 项 | 内容 |
|---|---|
| 数据 | OFETnow（`ofetnow.top/query/export`，518 条器件记录 × 38 列） |
| 编码器 | 8 个溶液态任务的池化编码器（`06_transfer/ckpt/`），拼接 2048 维 |
| 官方管线 | github.com/wonderingbiggy/OFETNow-ML：512 行训练矩阵、10 个 CV 种子、XGBoost 调优超参（SI Table S3） |
| 评估 | 迁移率二分类（阈值 0.5）用 **High 类 F1**；载流子三分类用 **macro-F1**；分层 10 折 × 10 种子 |

说明：论文主文的 0.444 / 0.689 / 0.767 属于其 **External Validation Dataset (N = 30)**
（SI Table S11 逐条预测复算 macro-F1 0.446 可复核），与内部 CV 协议不可比，
故本记录不以其为基准；基准是按其协议在官方训练矩阵上复现的 `repro_sel`。

## 3. 结果：RFECV 剪枝后的编码器

RFECV 设定：粗步长 100（>500 时）、细步长 20（≤500 时）、内层 3 折分层；
准则 = High 类 F1（迁移率）/ macro-F1（载流子）；
加工/器件的 45 维始终保留，剪枝只作用于编码器的 2048 维。

| 任务 | 保留维度 | 内层 CV 峰值 | 最终（官方 10 种子，10 折） |
|---|---:|---:|---|
| 迁移率 | 313 / 2048（15%） | 0.8431 | **F1 0.843 ± 0.009**，acc 0.834 ± 0.009 |
| 载流子 | 233 / 2048（11%） | 0.8996 | **F1 0.923 ± 0.008**，acc 0.933 ± 0.007 |

### 与官方管线对照

| 基准 | 迁移率 F1 | 载流子 macro-F1 | 对比 |
|---|---:|---:|---|
| `repro_sel`：他们 RFECV 选出的 244 / 334 维 | 0.843 ± 0.009 | 0.913 ± 0.007 | 迁移率**打平**；载流子 **+0.010** |
| `repro_full`：全部 2213 维 | 0.832 ± 0.007 | 0.909 ± 0.005 | 剪枝使我们 +0.011 / +0.014 |
| 不剪枝的编码器（2048 维） | 0.799 | 0.864 | 剪枝收益 +0.044 / +0.059 |

### 结论

1. 聚合编码器的 2048 维中**只有 11–15% 携带信息**，剪掉其余不降反升；
2. 剪枝后的编码器与他们的最优管线**打平或略优**；
3. 剪枝的收益（+0.044 / +0.059）全部来自去除无关维度——未剪枝时的差距即噪声维度所致。

## 4. 文件说明

| 文件 | 作用 |
|---|---|
| `scripts/build_cache.py` | 294 个唯一 SMILES 用 8 个编码器出向量，存 `cache/ofet_enc.npz`（含元数据） |
| `scripts/ofet_transfer.py` | 公共库（特征、评估函数） |
| `scripts/ofet_swap.py` | 官方管线内四组特征替换（含行对齐：Morgan r=8 位串匹配） |
| `scripts/ofet_rfecv.py` | **本记录的主实验**：编码器维度 RFECV 剪枝 + 10 种子最终评估 |
| `scripts/ofet_classify.py` | enc vs enc+proc（行级协议；含修正后的逐行加工特征） |
| `scripts/ofet_classify_fp.py` | 指纹对照（r=2 与 r=8 两版） |
| `scripts/explore/` | 早期探索与诊断脚本（PCA/子集/不平衡诊断、低标签、stacking、HOMO 对照等） |
| `data/ofetnow_export.csv` | 站点导出的原始数据（518 条器件记录 × 38 列） |
| `cache/ofet_enc.npz` | 编码器向量缓存 |
| `runs/rfecv_fast.log` | 3 节 RFECV 的完整曲线 |
| `ofetnow_ml/`（自行克隆，不入库） | 官方 OFETNow-ML 仓库：`git clone https://github.com/wonderingbiggy/OFETnow.git ofetnow_ml`（数据与模型，CC BY 4.0 / MIT）；或用环境变量 `OFETNOW_ML` 指向克隆位置 |

## 5. 对论文的处置

- `A Shaped Encoder Transfers` 一节**不加入 OFET**；
- 如需回应“能否用于有机电子学”，可引用本记录：剪枝后的聚合编码器与 OFETnow 官方
  最优管线持平（迁移率）、略优（载流子），属**等价替代**而非超越。
