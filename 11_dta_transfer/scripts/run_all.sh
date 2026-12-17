#!/bin/bash
# 全量运行（2 数据集 × {gin 原版基线, pooled×三种降维} × 3 种子）
# 默认: gin + pooled(ridge/enet/tree)；设 INCLUDE_FULL=1 额外跑 pooled 不降维(2048 维)
# 用法（在 11_dta_transfer 目录下）: bash scripts/run_all.sh [seed ...]
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${@:-42 43 44}
REDUCES=${REDUCES:-"ridge enet tree"}
mkdir -p runs logs
for ds in davis kiba; do
  for seed in $SEEDS; do
    # 基线：GraphDTA 原版 GIN 配体编码器
    out=runs/${ds}_gin_s${seed}
    if [ -f "$out/result.json" ]; then echo "[skip] $out"; else
      echo "=== $ds gin seed $seed $(date) ==="
      $PY -u scripts/train_swap.py --dataset $ds --arm gin --seed $seed --out $out \
        > logs/${ds}_gin_s${seed}.log 2>&1
      tail -1 logs/${ds}_gin_s${seed}.log
    fi
    # 替换臂：聚合编码器 + 监督降维
    for red in $REDUCES; do
      out=runs/${ds}_pooled_${red}_s${seed}
      if [ -f "$out/result.json" ]; then echo "[skip] $out"; else
        echo "=== $ds pooled reduce=$red seed $seed $(date) ==="
        $PY -u scripts/train_swap.py --dataset $ds --arm pooled --reduce $red \
          --seed $seed --out $out > logs/${ds}_pooled_${red}_s${seed}.log 2>&1
        tail -1 logs/${ds}_pooled_${red}_s${seed}.log
      fi
    done
    if [ "${INCLUDE_FULL:-0}" = "1" ]; then
      out=runs/${ds}_pooled_s${seed}
      if [ -f "$out/result.json" ]; then echo "[skip] $out"; else
        echo "=== $ds pooled reduce=none seed $seed $(date) ==="
        $PY -u scripts/train_swap.py --dataset $ds --arm pooled --seed $seed --out $out \
          > logs/${ds}_pooled_s${seed}.log 2>&1
        tail -1 logs/${ds}_pooled_s${seed}.log
      fi
    fi
  done
done
$PY scripts/summarize.py --out-csv runs/result_table.csv
