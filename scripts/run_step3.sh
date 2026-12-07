#!/bin/bash
# Step3 流水线：生成留出评测集(20) + 扩量训练集(2500) + 跑两轮评测（原版 vs Step2过拟合）
export PATH="$HOME/venv/bin:$PATH"
set -e
rm -rf ~/data/eval20 ~/data/train2k
python ~/scripts/gen_synthetic.py --out ~/data/eval20 --n 20 --seed 42
python ~/scripts/gen_synthetic.py --out ~/data/train2k --n 2500 --seed 1000
CKPT=$(ls -d ~/output/step2_overfit/v0-*/checkpoint-* | tail -1)
python ~/scripts/eval_v0.py ~/data/eval20 none 20 原版2B > ~/eval_base.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval20 "$CKPT" 20 step2过拟合 > ~/eval_adapter.log 2>&1
echo STEP3_EVALS_DONE
