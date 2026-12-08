#!/usr/bin/env bash
# 阶段2 DPO 主实验 + 消融 — beta/lr/epochs 由环境变量控制
#
# 主配置:  bash train_dpo.sh                                  (beta 0.1, lr 1e-5, 1 epoch)
# 消融:    BETA=0.05 bash train_dpo.sh
#          LR=5e-6   bash train_dpo.sh
#          EPOCHS=2  bash train_dpo.sh
#
# 参考模型说明: LoRA 训练时 ms-swift 以不含 adapter 的 base (=SFT v2 merged) 做参考前向,
# 正是计划中的"冻结 SFT v2"。
# OOM 预案 (12G, 策略 LoRA ~5.5G + 参考前向 ~4.4G ≈ 10G, 注意服务器上 demo_app 常驻 ~5G):
#   1. OPTIM=adamw_bnb_8bit bash train_dpo.sh
#   2. MAXLEN=1024 bash train_dpo.sh (已验证答案最长 ~550 token)
#   3. 临时停 demo_app (采样同理), 跑完再启
set -euo pipefail

MODEL=${MODEL:-~/models/qwen3vl-2b-sftv2-merged}
DATA=${DATA:-~/data/alignment/dpo_pairs.jsonl}
BETA=${BETA:-0.1}
LR=${LR:-1e-5}
EPOCHS=${EPOCHS:-1}
OUT=${OUT:-~/output/alignment/dpo_b${BETA}_lr${LR}_e${EPOCHS}}
TEMPLATE=${TEMPLATE:-qwen3_vl}
MODEL_TYPE=${MODEL_TYPE:-qwen3_vl}

mkdir -p ~/output/alignment ~/logs
~/venv/bin/swift rlhf \
  --rlhf_type dpo \
  --model "$MODEL" \
  --model_type "$MODEL_TYPE" \
  --dataset "$DATA" \
  --tuner_type lora \
  --lora_rank 16 \
  --learning_rate "$LR" \
  --num_train_epochs "$EPOCHS" \
  --beta "$BETA" \
  --max_length "${MAXLEN:-1280}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --bf16 true \
  --gradient_checkpointing true \
  --optim "${OPTIM:-adamw_torch}" \
  --save_strategy epoch \
  --logging_steps 5 \
  --template "$TEMPLATE" \
  --output_dir "$OUT" 2>&1 | tee "$OUT.log"

echo "[done] DPO 完成 -> $OUT"
# 评测对照: bash run_eval_round.sh dpo_main <上面的checkpoint-xxx目录>
# 三方 bootstrap: python bootstrap_compare.py --baseline <sft_v2逐样本> --method <dpo逐样本>
