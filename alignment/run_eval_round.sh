#!/usr/bin/env bash
# 一轮固定评测 (每轮训练完必跑, 一个不省) — 预注册口径:
#   1) 合成留出 300 条 (degen_test_v2 rows 前 300) × {official, strict, plain}
#   2) KIE-HVQA 真基准全量 (~/dl/kie_hvqa, 429 条)   × {official, strict, plain}
#   -> 原始预测 + 逐样本指标 + 合并池逐样本 (300+425, 供显著性检验) + 汇总表
#
# 用法: bash run_eval_round.sh <名字> <adapter目录|none> [模型目录]
#   例:  bash run_eval_round.sh rft_e2 ~/output/alignment/rft_lr1e-5_e2/v0-xxx/checkpoint-yyy
#   基线: bash run_eval_round.sh sft_v2_merged none
# adapter 的底座 = 训练时的 base; 对齐训练各方法都是 SFT v2 merged, 不要传错。
#
# 之后:
#   Avg 显著性:      python ~/scripts/kie_bootstrap.py --diff "新=旧" 旧=...jsonl 新=...jsonl
#   查准率显著性:    python ~/scripts/alignment/bootstrap_compare.py --baseline ... --method ...
set -euo pipefail

NAME=${1:?用法: run_eval_round.sh <名字> <adapter目录|none> [模型目录]}
ADAPTER=${2:-none}
MODEL=${3:-~/models/qwen3vl-2b-sftv2-merged}

OUT=~/output/alignment/eval/$NAME
SYN=~/data/degen_test_v2/rows.jsonl
REAL=~/dl/kie_hvqa/kie_hocr.jsonl
mkdir -p "$OUT"

for MODE in official strict plain; do
  echo "[syn] $MODE ..."
  ~/venv/bin/python ~/scripts/kie_run.py "$OUT/syn_pred_$MODE.jsonl" "$ADAPTER" 0 300 \
    "$MODE" "$MODEL" "$SYN" > "$OUT/syn_run_$MODE.log" 2>&1
done

for MODE in official strict plain; do
  echo "[real] $MODE ..."
  ~/venv/bin/python ~/scripts/kie_run.py "$OUT/real_pred_$MODE.jsonl" "$ADAPTER" 0 1000000000 \
    "$MODE" "$MODEL" "$REAL" > "$OUT/real_run_$MODE.log" 2>&1
done

for MODE in official strict; do
  ~/venv/bin/python ~/scripts/alignment/kie_per_sample.py "$OUT/syn_pred_$MODE.jsonl" "$OUT/syn_per_sample_$MODE.jsonl"
  ~/venv/bin/python ~/scripts/alignment/kie_per_sample.py "$OUT/real_pred_$MODE.jsonl" "$OUT/real_per_sample_$MODE.jsonl"
  # 合并评测池 (syn 300 + real 425; id 前缀 rct_ / card|ocrbench|wild_, 无冲突)
  cat "$OUT/syn_per_sample_$MODE.jsonl" "$OUT/real_per_sample_$MODE.jsonl" > "$OUT/pool_per_sample_$MODE.jsonl"
done

~/venv/bin/python ~/scripts/kie_eval.py \
  "$OUT/syn_pred_official.jsonl" "$OUT/syn_pred_strict.jsonl" "$OUT/syn_pred_plain.jsonl" \
  "$OUT/real_pred_official.jsonl" "$OUT/real_pred_strict.jsonl" "$OUT/real_pred_plain.jsonl" \
  | tee "$OUT/summary.txt"

echo "[done] 评测轮 $NAME -> $OUT"
