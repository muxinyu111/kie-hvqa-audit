#!/usr/bin/env bash
# 阶段1 RFT 拒绝采样微调 — 从 SFT v2 merged 出发, lr 1e-5 (比 SFT 的 1e-4 低一档), LoRA r16
#
# 注意: SFT v2 的 merged 权重已就绪 (~/models/qwen3vl-2b-sftv2-merged, config/tokenizer 已修),
# 不需要再跑 merge_lora。此后 RFT/DPO/KTO 都从这份权重出发, DPO 的参考模型
# 自动就是冻结的 SFT v2 (LoRA 训练时 ms-swift 以不含 adapter 的 base 做参考前向)。
#
# 用法: nohup bash ~/scripts/alignment/train_rft.sh > ~/logs/train_rft.log 2>&1 &
set -euo pipefail

MODEL=${MODEL:-~/models/qwen3vl-2b-sftv2-merged}
DATA=${DATA:-~/data/alignment/rft.jsonl}
OUT=${OUT:-~/output/alignment/rft_lr1e-5_e2}
TEMPLATE=${TEMPLATE:-qwen3_vl}
MODEL_TYPE=${MODEL_TYPE:-qwen3_vl}

mkdir -p ~/output/alignment ~/logs
# OOM 预案: OPTIM=adamw_bnb_8bit bash train_rft.sh; 或 MAXLEN=1024
~/venv/bin/swift sft \
  --model "$MODEL" \
  --model_type "$MODEL_TYPE" \
  --dataset "$DATA" \
  --tuner_type lora \
  --lora_rank 16 \
  --learning_rate 1e-5 \
  --num_train_epochs 2 \
  --max_length "${MAXLEN:-1280}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --warmup_ratio 0.05 \
  --bf16 true \
  --gradient_checkpointing true \
  --optim "${OPTIM:-adamw_torch}" \
  --save_strategy epoch \
  --logging_steps 5 \
  --template "$TEMPLATE" \
  --output_dir "$OUT" 2>&1 | tee "$OUT.log"

echo "[done] RFT 训练完成 -> $OUT"
# 门1 判定 (评测后): 拒识查准率>=15% 且 Avg>=36% -> 进 DPO
#   查准没动 = 数据信号弱, 看 pairs_stats.md 的拒识信号 good 对占比, 需要则 --require-refusal-diff 重建
#   Avg 掉   = lr 过大, 降半档重跑
