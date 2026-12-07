#!/bin/bash
# 轻量 SFT 基线：只用程序生成的退化文档图片做 LoRA 微调，然后在合成留出集和 KIE-HVQA 上评测。
# 不用闭源模型生成的数据，不用强化学习。
# 用法: bash run_kie_sft.sh <版本名> [最大步数] [训练集jsonl] [留出集rows.jsonl]
#   传了最大步数就只试跑这么多步，不评测；第 3、4 个参数不传就用第一轮的字段词图数据。
export PATH="$HOME/venv/bin:$PATH"
set -e
V=$1
STEPS=${2:-}
TRAIN=${3:-$HOME/data/degen_train/train.jsonl}
HELD=${4:-$HOME/data/degen_test/rows.jsonl}
TRAIN=$(eval echo $TRAIN)
HELD=$(eval echo $HELD)
OUT=~/output/kie_sft_$V
EXTRA=""
[ -n "$STEPS" ] && EXTRA="--max_steps $STEPS"
rm -rf "$OUT"
swift sft --model ~/models/qwen3vl-2b --model_type qwen3_vl --tuner_type lora \
  --lora_rank 16 --torch_dtype bfloat16 \
  --dataset $TRAIN \
  --num_train_epochs 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 --gradient_checkpointing true --max_length 1280 --logging_steps 10 \
  --save_steps 300 --save_total_limit 4 --output_dir $OUT $EXTRA > ~/train_kie_sft_$V.log 2>&1
if [ -n "$STEPS" ]; then echo "DRYRUN_DONE $V"; exit 0; fi

R=~/results_kie
BASE=~/models/qwen3vl-2b
infer() {  # infer <adapter目录或none> <标记> <official|strict|plain> [数据集jsonl]；不传数据集就用 KIE-HVQA
  if [ -n "$4" ]; then
    python -I ~/scripts/kie_run.py $R/sft${V}_$2.jsonl "$1" 0 300 $3 $BASE "$4" > ~/kie_sft${V}_$2.log 2>&1
  else
    python -I ~/scripts/kie_run.py $R/sft${V}_$2.jsonl "$1" 0 429 $3 > ~/kie_sft${V}_$2.log 2>&1
  fi
}
# 最后一个检查点四项都测。必须按步数排序：按字符串排序会把 checkpoint-1125 排在 checkpoint-300 前面
LAST=$(ls -d $OUT/v0-*/checkpoint-* | sort -V | tail -1)
echo "last adapter: $LAST"
infer "$LAST" syn official "$HELD"
infer "$LAST" official official
infer "$LAST" strict strict
infer "$LAST" plain plain
# 基座模型在合成留出集上的成绩，用来算同分布数据上涨了多少
infer none base_syn official "$HELD"
infer none base_syn_plain plain "$HELD"
echo "KIE_SFT_DONE $V"
# 中间检查点只测两种提示，用来看训得越久在真实基准上是越好还是越差。
# 不用它们挑模型：主结果固定用最后一个检查点，否则就是在测试集上选模型
for c in $(ls -d $OUT/v0-*/checkpoint-* | sort -V | head -n -1); do
  infer "$c" ck$(basename $c | cut -d- -f2)_official official
  infer "$c" ck$(basename $c | cut -d- -f2)_plain plain
done
echo "KIE_SFT_CURVE_DONE $V"
