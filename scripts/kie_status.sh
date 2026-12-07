#!/bin/bash
# 查看轻量 SFT 实验和夜间队列的进度（训练到哪一步、各项评测跑了几条、有没有报错）。
# 用法: bash kie_status.sh <版本名>
V=${1:-v1}
cd ~
if grep -q "NIGHT_QUEUE_DONE" kie_night_queue.log 2>/dev/null; then echo "NIGHT_ALL_DONE"
elif grep -q "KIE_SFT_DONE $V" kie_sft_$V.log 2>/dev/null; then echo "MAIN_DONE $V"
elif ! pgrep -f "[r]un_kie_sft.sh $V" > /dev/null; then echo "PROCESS_GONE"; tail -5 kie_sft_$V.log | cut -c1-300
fi
# 训练进度：步数取自进度条；损失取自 logging.jsonl（重定向到文件的 stdout 有缓冲，不能实时看到损失）
tr "\r" "\n" < train_kie_sft_$V.log 2>/dev/null | grep -oE "[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+, +[0-9.]+s/it" | tail -1
L=$(ls output/kie_sft_$V/v0-*/logging.jsonl 2>/dev/null | tail -1)
if [ -n "$L" ]; then  # 最后一行是训练结束时写的整段历史，所以取倒数第二行
  head -n -1 "$L" | tail -n 1 | grep -oE '"(loss|token_acc|global_step/max_steps|memory\(GiB\))": "?[0-9./]+"?' | tr '\n' ' '; echo
fi
tr "\r" "\n" < train_kie_sft_$V.log 2>/dev/null | grep -E "Traceback|train_runtime" | tail -1 | cut -c1-200
for f in results_kie/sft${V}_*.jsonl results_kie/base*_reads.jsonl; do [ -f "$f" ] && echo "$(basename $f) $(wc -l < "$f") 行"; done
for f in kie_sft${V}_*.log kie_cons_read_*.log kie_base2b_fewshot.log; do
  [ -f "$f" ] && grep -E "Traceback|KIE_RUN_DONE|KIE_MULTI_READ_DONE" "$f" | tail -1 | sed "s|^|$(basename $f): |" | cut -c1-200
done
if [ -f kie_night_queue.log ]; then
  echo "--- 夜间队列"; grep -E "STAGE|NIGHT" kie_night_queue.log | tail -8 | cut -c1-200
fi
for f in kie_stage_consistency.log kie_stage_curve.log; do
  [ -f "$f" ] && echo "$f: $(grep -cE "_DONE" "$f") 个完成标记 $(tail -1 "$f" | cut -c1-100)"
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
