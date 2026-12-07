#!/bin/bash
# 免训练的拒识基线：基座模型对每条样本读取 9 次（1 次贪心 + 5 次采样 + 3 次缩小），
# 按每个字符的稳定度分档，拼成基准要求的答案，再用 kie_eval.py 计分。2B 和 4B 各跑一遍。
export PATH="$HOME/venv/bin:$PATH"
set -e
R=~/results_kie
for M in 2b 4b; do
  rm -f $R/base${M}_reads.jsonl
  python -I ~/scripts/kie_multi_read.py $R/base${M}_reads.jsonl ~/models/qwen3vl-$M > ~/kie_cons_read_$M.log 2>&1
  python -I ~/scripts/kie_consistency.py $R/base${M}_reads.jsonl $R base${M}_cons > ~/kie_cons_build_$M.log 2>&1
  python -I ~/scripts/kie_eval.py $R/base${M}_cons_*.jsonl > $R/base${M}_cons.eval.txt 2>&1
  echo "CONSISTENCY_${M}_DONE"
done
echo "KIE_CONSISTENCY_DONE"
