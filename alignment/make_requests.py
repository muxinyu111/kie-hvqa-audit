#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_requests.py — 从收据版式训练集抽 N 条, 生成 on-policy 采样请求文件.

抽样: 固定种子随机抽 (seed 2026), 不看内容, 防挑选。
问题归一化与 kie_run.py 逐字一致; 真值解析出官方三字段 (gt_fields)。

用法 (服务器): python scripts/alignment/make_requests.py \
    --rows ~/data/degen_train_v2/rows.jsonl --n 1500 \
    --out ~/data/alignment/sample_requests.jsonl
"""
import argparse
import json
import os
import random
import sys

KEYS = ("clear Char-level OCR", "not clear enough Char-level OCR", "Final OCR")
SUFFIX = "Answer this question using the text in the image directly"


def normalize_question(problem):
    # 与 kie_run.main 逐字一致
    return problem.replace("<image>", "").replace(SUFFIX, "").strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True, help="训练集 rows.jsonl (id/image/problem/answer)")
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(os.path.expanduser(args.rows), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    print(f"[rows] {len(rows)} 条, 抽 {args.n} 条 (seed={args.seed})")

    picked = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    n_bad_answer = n_missing_img = n_unclear = n_out = 0
    os.makedirs(os.path.dirname(os.path.expanduser(args.out)), exist_ok=True)
    with open(os.path.expanduser(args.out), "w", encoding="utf-8") as f:
        for r in picked:
            img = r["image"] if os.path.isabs(r["image"]) else None
            if not img or not os.path.exists(img):
                n_missing_img += 1
                continue
            try:
                ans = json.loads(r["answer"])
                gt = {k: str(ans[k]) for k in KEYS}
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                n_bad_answer += 1
                continue
            if gt[KEYS[1]].replace(" ", ""):
                n_unclear += 1
            f.write(json.dumps({
                "sample_id": r["id"],
                "image": img,
                "prompt": "<image>" + normalize_question(r["problem"]),
                "gt_fields": gt,
            }, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"[done] 输出 {n_out} 条 | 跳过: 答案不合法 {n_bad_answer}, 图缺失 {n_missing_img}")
    print(f"[检查] 含不够清晰字符的样本: {n_unclear} ({n_unclear/max(n_out,1):.1%})")


if __name__ == "__main__":
    main()
