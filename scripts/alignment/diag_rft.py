#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断: RFT 未移动查准率的根因 + strict/official 查准反差核实."""
import json
import re
import sys

sys.path.insert(0, "/home/ubuntu/scripts")
from kie_eval import KEYS, parse_pred  # noqa: E402

NC_RE = re.compile(r'"not clear enough Char-level OCR"\s*:\s*"([^"]*)"')

# 1. RFT 子集: Final 全对的条目里, 多少真的示范了拒识标注
rows = [json.loads(l) for l in open("/home/ubuntu/data/alignment/rft.jsonl")]
n_mark = sum(1 for r in rows if (NC_RE.search(r["messages"][-1]["content"]) or ["", ""])[1].strip())
print(f"RFT 子集 {len(rows)} 条, Nc 栏非空(示范拒识标注) {n_mark} 条 ({n_mark/len(rows):.1%})")

# 2. 偏好对: chosen/rejected 含标注的比例 (DPO 对比信号)
pairs = [json.loads(l) for l in open("/home/ubuntu/data/alignment/dpo_pairs.jsonl")]


def has_mark(t):
    m = NC_RE.search(t)
    return bool(m and m.group(1).strip())


c_mark = sum(1 for p in pairs if has_mark(p["messages"][-1]["content"]))
r_mark = sum(1 for p in pairs if has_mark(p["rejected_response"]))
both = sum(1 for p in pairs if has_mark(p["messages"][-1]["content"]) and has_mark(p["rejected_response"]))
print(f"偏好对 {len(pairs)}: chosen 含标注 {c_mark} ({c_mark/len(pairs):.1%}), "
      f"rejected 含标注 {r_mark} ({r_mark/len(pairs):.1%}), 双方都标 {both}")

# 3. strict vs official 查准反差核实 (直接重算, 不信缓存)
def prec(path):
    hit = alarm = 0
    for l in open(path):
        r = json.loads(l)
        try:
            gt = json.loads(r["answer"])
        except json.JSONDecodeError:
            continue
        pred, how = parse_pred(r["response"])
        if how == "失败":
            continue
        truth = list(gt[KEYS[1]].replace(" ", ""))
        got = list(pred[KEYS[1]].replace(" ", ""))
        used = [False] * len(got)
        for c in truth:
            i = next((j for j, x in enumerate(got) if x == c and not used[j]), None)
            if i is not None:
                used[i] = True
        hit += sum(used)
        alarm += len(got) - sum(used)
    return hit, alarm, hit / (hit + alarm) if hit + alarm else 0.0


for mode in ("official", "strict"):
    h, a, p = prec(f"/home/ubuntu/output/alignment/eval/rft_e2/real_pred_{mode}.jsonl")
    print(f"RFT real {mode}: hit {h}, alarm {a}, 查准 {p:.1%}")
