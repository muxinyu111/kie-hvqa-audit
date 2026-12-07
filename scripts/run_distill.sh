#!/bin/bash
# Step5 蒸馏流水线（4B老师免费路线）：造数据 → 老师打标 → 质检 → 学生SFT → 双评测
export PATH="$HOME/venv/bin:$PATH"
set -e
rm -rf ~/data/distill_occ ~/output/step5_distill
python ~/scripts/gen_synthetic.py --out ~/data/distill_occ --n 300 --seed 2000 --occluded
python ~/scripts/gen_teacher.py 200
~/venv/bin/python ~/scripts/qc_distill.py
swift sft --model ~/models/qwen3vl-2b --model_type qwen3_vl --tuner_type lora \
  --lora_rank 16 --torch_dtype bfloat16 \
  --dataset ~/data/distill_occ/distill_train.jsonl \
  --num_train_epochs 3 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 --learning_rate 1e-4 \
  --gradient_checkpointing true --max_length 2048 --logging_steps 1 \
  --save_total_limit 1 --output_dir ~/output/step5_distill > ~/train_step5.log 2>&1
CKPT=$(ls -d ~/output/step5_distill/v0-*/checkpoint-* | tail -1)
python ~/scripts/eval_v0.py ~/data/eval_occ "$CKPT" 20 step5蒸馏-遮挡 > ~/eval_occ_s5.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval20 "$CKPT" 20 step5蒸馏-干净 > ~/eval_clean_s5.log 2>&1
echo DISTILL_DONE
