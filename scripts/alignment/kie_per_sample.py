#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""kie_per_sample.py — 把 kie_run 风格的预测 jsonl 转成逐样本指标, 供 bootstrap_compare.py 用.

逐样本输出::

    {"sample_id": ..., "avg": ..., "final": ..., "clr": ..., "nc": ...,
     "refusal_pred": <预测 Nc 字符数 = 标为不清晰 + 误报>, "refusal_tp": <标为不清晰>}

拒识查准率 = Σrefusal_tp / Σrefusal_pred (池化), 与 eval 的"标为不清晰/(标为不清晰+误报)"一致。
计分函数直接 import ~/scripts/kie_eval.py, 与评测逐字同源。仅支持 official/strict 模式行。

用法 (服务器): python scripts/alignment/kie_per_sample.py <pred.jsonl> <out.jsonl>
"""
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/scripts"))
from kie_eval import KEYS, parse_pred, score  # noqa: E402


def refusal_counts(pred, gt):
    """与 kie_eval.evaluate 里的拒识计数逐字同构: 返回 (标为不清晰, 误报)."""
    g_nc = gt[KEYS[1]].replace(" ", "")
    p_nc = list(pred[KEYS[1]].replace(" ", ""))
    used = [False] * len(p_nc)
    matched = 0
    for c in g_nc:
        idx = next((i for i, x in enumerate(p_nc) if x == c and not used[i]), None)
        if idx is not None:
            used[idx] = True
            matched += 1
    return matched, len(p_nc) - matched


def main():
    src, dst = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    n_skip_gt = n_out = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("mode") == "plain":
                sys.exit("[error] plain 模式没有 Clr/Nc 字段, 无法算 avg/拒识查准率, 请用 official/strict 的预测文件")
            try:
                gt = json.loads(r["answer"])
                assert isinstance(gt, dict) and all(k in gt for k in KEYS)
            except (json.JSONDecodeError, AssertionError, KeyError, TypeError):
                n_skip_gt += 1
                continue
            pred, _ = parse_pred(r["response"])
            accs = [score(pred[k], gt[k])[0] for k in KEYS]  # clr, nc, final
            clr, nc, fin = accs
            tp, fp = refusal_counts(pred, gt)
            out.write(json.dumps({
                "sample_id": r["id"],
                "avg": (clr + nc + fin) / 3,
                "final": fin, "clr": clr, "nc": nc,
                "refusal_pred": tp + fp, "refusal_tp": tp,
            }, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"[done] {dst}: {n_out} 条 (剔除答案不合法 {n_skip_gt})")


if __name__ == "__main__":
    main()
