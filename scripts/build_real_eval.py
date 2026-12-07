"""构建真实票评测集（swift 格式）：清洗后的 GT + 训练同款 prompt。
用法: python build_real_eval.py
输出: ~/data/eval_real/train.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synthetic import PROMPT

src = os.path.expanduser("~/data/real/labels_real_clean.jsonl")
out_dir = os.path.expanduser("~/data/eval_real")
out = os.path.join(out_dir, "train.jsonl")
os.makedirs(out_dir, exist_ok=True)

rows = [json.loads(l) for l in open(src, encoding="utf-8")]
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        s = {"messages": [
            {"role": "user", "content": "<image>" + PROMPT},
            {"role": "assistant", "content": json.dumps(r["gt"], ensure_ascii=False)},
        ], "images": [r["image"]]}
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"eval_real 构建完成: {len(rows)} 条 -> {out}")
