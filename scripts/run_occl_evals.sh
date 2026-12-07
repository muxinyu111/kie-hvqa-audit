#!/bin/bash
# 遮挡困难子集：生成 20 张遮挡票 + 三个模型依次评测
export PATH="$HOME/venv/bin:$PATH"
set -e
rm -rf ~/data/eval_occ
python ~/scripts/gen_synthetic.py --out ~/data/eval_occ --n 20 --seed 777 --occluded
CKPT2=$(ls -d ~/output/step2_overfit/v0-*/checkpoint-* | tail -1)
CKPT4=$(ls -d ~/output/step4_base/v0-*/checkpoint-* | tail -1)
python ~/scripts/eval_v0.py ~/data/eval_occ none 20 原版2B-遮挡 > ~/eval_occ_base.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval_occ "$CKPT4" 20 step4底座-遮挡 > ~/eval_occ_s4.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval_occ "$CKPT2" 20 step2过拟合-遮挡 > ~/eval_occ_s2.log 2>&1
echo OCC_EVALS_DONE
