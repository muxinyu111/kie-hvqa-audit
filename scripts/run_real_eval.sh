#!/bin/bash
# 真实票评测流水线：重试标注 → 合并 → 清洗 → 构建评测集 → 三模型上真实卷
export PATH="$HOME/venv/bin:$PATH"
set -e
rm -rf ~/data/eval_real
# 1) 重试全部标注（GLM 偶发非 JSON 输出，重跑提高成功率），与第一次结果合并
python ~/scripts/label_real.py ~/data/raw_real ~/data/real/labels_real_raw2.jsonl
python - <<'EOF'
import json, os
d = os.path.expanduser("~/data/real")
raw = [json.loads(l) for l in open(d + "/labels_real_raw.jsonl", encoding="utf-8")]
raw2 = {json.loads(l)["image"]: json.loads(l) for l in open(d + "/labels_real_raw2.jsonl", encoding="utf-8")}
merged = {}
for r in raw:
    merged[r["image"]] = raw2.get(r["image"], r)
for k, v in raw2.items():
    merged.setdefault(k, v)
with open(d + "/labels_real_merged.jsonl", "w", encoding="utf-8") as f:
    for v in merged.values():
        f.write(json.dumps(v, ensure_ascii=False) + "\n")
print("merged:", len(merged))
EOF
# 2) 清洗 + 构建评测集
python ~/scripts/clean_real_labels.py ~/data/real/labels_real_merged.jsonl ~/data/real/labels_real_clean.jsonl ~/data/real/clean_report_real.md
python ~/scripts/build_real_eval.py
# 3) 三模型上真实卷（GT 初版未人工复核，成绩按低估解读）
CKPT4=$(ls -d ~/output/step4_base/v0-*/checkpoint-* | tail -1)
CKPT6=$(ls -d ~/output/step6_mixed/v0-*/checkpoint-* | tail -1)
python ~/scripts/eval_v0.py ~/data/eval_real none 20 原版2B-真实 > ~/eval_real_base.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval_real "$CKPT4" 20 底座-真实 > ~/eval_real_s4.log 2>&1
python ~/scripts/eval_v0.py ~/data/eval_real "$CKPT6" 20 混合版-真实 > ~/eval_real_s6.log 2>&1
echo REAL_EVAL_DONE
