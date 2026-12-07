#!/bin/bash
# 决定性实验：干净2500 + 遮挡600 混合训练（生成器GT，无需老师）
# 假设：混合遮挡数据能让 L1-遮挡 从 80% 显著回升，且干净成绩不掉
export PATH="$HOME/venv/bin:$PATH"
set -e
rm -rf ~/data/occ600 ~/data/train_mixed ~/output/step6_mixed
mkdir -p ~/data/train_mixed
python ~/scripts/gen_synthetic.py --out ~/data/occ600 --n 600 --seed 3000 --occluded
cat ~/data/train2k/train.jsonl ~/data/occ600/train.jsonl > ~/data/train_mixed/train.jsonl
echo "混合训练集: $(wc -l < ~/data/train_mixed/train.jsonl) 条"
swift sft --model ~/models/qwen3vl-2b --model_type qwen3_vl --tuner_type lora \
  --lora_rank 16 --torch_dtype bfloat16 \
  --dataset ~/data/train_mixed/train.jsonl \
  --num_train_epochs 2 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 --learning_rate 1e-4 \
  --gradient_checkpointing true --max_length 2048 --logging_steps 1 \
  --save_steps 200 --save_total_limit 2 \
  --output_dir ~/output/step6_mixed > ~/train_step6.log 2>&1
CKPT=$(ls -d ~/output/step6_mixed/v0-*/checkpoint-* | tail -1)
python ~/scripts/eval_v0.py ~/data/eval_occ "$CKPT" 20 step6混合-遮挡 > ~/eval_occ_s6.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval20 "$CKPT" 20 step6混合-干净 > ~/eval_clean_s6.log 2>&1
echo STEP6_DONE
