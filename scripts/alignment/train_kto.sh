#!/usr/bin/env bash
# 阶段3 KTO 消融 (可选) — 直接复用采样判分的二元标签, 回答"配对奖励 vs 二元奖励"
# 数据: ~/data/alignment/kto.jsonl (label=true 表示该输出 Final 与真值完全一致)
# 若 ms-swift 版本不支持 --rlhf_type kto, 记录版本号后跳过, 不阻塞主线。
set -euo pipefail

MODEL=${MODEL:-~/models/qwen3vl-2b-sftv2-merged}
DATA=${DATA:-~/data/alignment/kto.jsonl}
OUT=${OUT:-~/output/alignment/kto_b0.1}
TEMPLATE=${TEMPLATE:-qwen3_vl}
MODEL_TYPE=${MODEL_TYPE:-qwen3_vl}

mkdir -p ~/output/alignment ~/logs
~/venv/bin/swift rlhf \
  --rlhf_type kto \
  --model "$MODEL" \
  --model_type "$MODEL_TYPE" \
  --dataset "$DATA" \
  --tuner_type lora \
  --lora_rank 16 \
  --learning_rate 1e-5 \
  --num_train_epochs 1 \
  --beta 0.1 \
  --max_length 1280 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --bf16 true \
  --gradient_checkpointing true \
  --save_strategy epoch \
  --template "$TEMPLATE" \
  --output_dir "$OUT" 2>&1 | tee "$OUT.log"

echo "[done] KTO 完成 -> $OUT"
