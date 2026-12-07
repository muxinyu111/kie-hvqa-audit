#!/bin/bash
# 轻量 SFT 的中间检查点在 KIE-HVQA 上测两种提示，看训得越久在真实基准上是越好还是越差。
# 不用它们挑模型：主结果固定用最后一个检查点，否则就是在测试集上选模型。
# 用法: bash run_kie_curve.sh <版本名>
export PATH="$HOME/venv/bin:$PATH"
set -e
V=${1:-v1}
OUT=~/output/kie_sft_$V
R=~/results_kie
if grep -q "KIE_SFT_CURVE_DONE $V" ~/kie_sft_$V.log 2>/dev/null; then echo "KIE_SFT_CURVE_DONE $V（主脚本已经跑过，跳过）"; exit 0; fi
rm -f $R/sft${V}_ck*_*.jsonl   # 上次中断留下的半截结果要删掉，kie_run.py 是追加写入的
for c in $(ls -d $OUT/v0-*/checkpoint-* | sort -V | head -n -1); do
  S=$(basename $c | cut -d- -f2)
  for mode in official plain; do
    python -I ~/scripts/kie_run.py $R/sft${V}_ck${S}_$mode.jsonl "$c" 0 429 $mode > ~/kie_sft${V}_ck${S}_$mode.log 2>&1
  done
  echo "CURVE_CK${S}_DONE"
done
echo "KIE_SFT_CURVE_DONE $V"
