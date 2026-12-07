#!/bin/bash
# 夜间串行队列，每一段独立，前一段失败不影响后面的：免训练一致性实验（2B、4B）→ 中间检查点训练曲线 → few-shot 对照。
# 用法: nohup bash run_night_queue.sh > ~/kie_night_queue.log 2>&1 &
export PATH="$HOME/venv/bin:$PATH"
R=~/results_kie
run_log() {  # run_log <段名> <日志文件> <命令...>；命令的输出进日志文件，段的完成标记留在标准输出
  local name=$1 log=$2
  shift 2
  if "$@" > "$log" 2>&1; then echo "STAGE_OK $name $(date +%H:%M)"; else echo "STAGE_FAIL $name $(date +%H:%M)"; tail -3 "$log" | cut -c1-300; fi
}
run_log consistency ~/kie_stage_consistency.log bash ~/scripts/run_consistency.sh
run_log curve ~/kie_stage_curve.log bash ~/scripts/run_kie_curve.sh v1
rm -f $R/base2b_fewshot.jsonl
run_log fewshot_read ~/kie_base2b_fewshot.log python -I ~/scripts/kie_run_fewshot.py $R/base2b_fewshot.jsonl
run_log fewshot_eval $R/base2b_fewshot.eval.txt python -I ~/scripts/kie_eval.py $R/base2b_fewshot.jsonl
echo "NIGHT_QUEUE_DONE $(date +%H:%M)"
