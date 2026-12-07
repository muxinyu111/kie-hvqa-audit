#!/bin/bash
# Step2 过拟合训练：100 条合成数据，验证训练管线通不通
# 过关标准：loss 掉到接近 0 + 训练样本输出格式 100% 正确
# 用法: bash train_step2.sh dry   |   bash train_step2.sh full

set -e
export PATH="$HOME/venv/bin:$PATH"   # 非交互 shell 也能找到 swift
MODEL=~/models/qwen3vl-2b
DATA=~/data/synthetic/train.jsonl

COMMON_ARGS="--model $MODEL \
  --model_type qwen3_vl \
  --tuner_type lora \
  --lora_rank 8 \
  --torch_dtype bfloat16 \
  --dataset $DATA \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --gradient_checkpointing true \
  --max_length 2048 \
  --logging_steps 1 \
  --save_total_limit 1"

if [ "$1" == "dry" ]; then
  # dry-run：5 步即停，验证配置无 bug（纪律：任何实验先 dry-run）
  nohup swift sft $COMMON_ARGS \
    --num_train_epochs 1 --max_steps 5 \
    --output_dir ~/output/step2_dry > ~/train_dry.log 2>&1 &
  echo "dry-run 已启动，tail -f ~/train_dry.log 看进度"

elif [ "$1" == "full" ]; then
  # 正式：5 epochs，100样本*5/16 ≈ 31 个优化步，3080Ti 约 20~30 分钟
  nohup swift sft $COMMON_ARGS \
    --num_train_epochs 5 \
    --save_steps 50 \
    --output_dir ~/output/step2_overfit > ~/train_step2.log 2>&1 &
  echo "正式训练已启动，tail -f ~/train_step2.log 看进度"

else
  echo "用法: bash train_step2.sh dry | full"
fi
