#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bootstrap_compare.py — 两方法逐样本配对 bootstrap 显著性对照.

输入: 两个评测产出的逐样本指标 JSONL, 每行 [ALIGN-按现有评测输出对接]:

    {"sample_id": "holdout_0007", "avg": 0.362,
     "refusal_pred": 3, "refusal_tp": 1}

    avg          = 该样本的 Avg (或 Final, 用哪个指标就传哪个, 报告里注明)
    refusal_pred = 该样本中模型做了拒识判定的不够清晰字符位置数
    refusal_tp   = 其中判对(真值确为不够清晰)的位置数
    (拒识查准率 = Σtp / Σpred, 池化后再做 bootstrap)

用法::

    python scripts/bootstrap_compare.py \\
        --baseline results/alignment/sft_v2/per_sample.jsonl \\
        --method   results/alignment/dpo_main/per_sample.jsonl \\
        --iters 10000

    # 自测: python scripts/bootstrap_compare.py --selftest

输出: 逐指标点估计差值 (method - baseline)、95% CI (percentile)、双侧 p 值,
并按预注册成功判据给出判定:
    1) 拒识查准率 (method) >= 0.20
    2) Avg 差值 >= -0.01 且 bootstrap CI 下界 >= -0.01
"""
import argparse
import json
import random
import sys


def load_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows[str(r["sample_id"])] = {
                "avg": float(r["avg"]),
                "refusal_pred": int(r.get("refusal_pred", 0)),
                "refusal_tp": int(r.get("refusal_tp", 0)),
            }
    return rows


def pooled_precision(rows, ids):
    tp = sum(rows[i]["refusal_tp"] for i in ids)
    pred = sum(rows[i]["refusal_pred"] for i in ids)
    return tp / pred if pred else 0.0


def mean_avg(rows, ids):
    return sum(rows[i]["avg"] for i in ids) / len(ids)


def percentile_ci(xs, lo=0.025, hi=0.975):
    xs = sorted(xs)
    return xs[int(lo * (len(xs) - 1))], xs[int(hi * (len(xs) - 1))]


def two_sided_p(ds):
    le = sum(1 for d in ds if d <= 0) / len(ds)
    return 2.0 * min(le, 1.0 - le)


def compare(a_path, b_path, iters, seed):
    A, B = load_rows(a_path), load_rows(b_path)
    ids = sorted(set(A) & set(B))
    if not ids:
        sys.exit("[error] 两组结果无共同 sample_id, 无法配对")
    n_only_a, n_only_b = len(A) - len(ids), len(B) - len(ids)
    if n_only_a or n_only_b:
        print(f"[warn] 仅一侧存在的样本被剔除: baseline {n_only_a} 条, method {n_only_b} 条")

    rng = random.Random(seed)
    n = len(ids)
    d_avgs, d_ps, abs_p_b = [], [], []
    for _ in range(iters):
        idx = [ids[rng.randrange(n)] for _ in range(n)]
        d_avgs.append(mean_avg(B, idx) - mean_avg(A, idx))
        d_ps.append(pooled_precision(B, idx) - pooled_precision(A, idx))
        abs_p_b.append(pooled_precision(B, idx))

    base_p = pooled_precision(A, ids)
    meth_p = pooled_precision(B, ids)
    base_avg = mean_avg(A, ids)
    meth_avg = mean_avg(B, ids)
    p_lo, p_hi = percentile_ci(d_ps)
    a_lo, a_hi = percentile_ci(d_avgs)
    p_lo_b, p_hi_b = percentile_ci(abs_p_b)

    print(f"配对样本数: {n}  (配对自助法 {iters} 次, 种子 {seed}; 协议与 kie_bootstrap.py 一致)")
    print()
    print("拒识查准率 (不够清晰字符, 池化 = 标为不清晰/(标为不清晰+误报)):")
    print(f"  baseline = {base_p:.4f}   method = {meth_p:.4f}   差值 = {meth_p - base_p:+.4f}")
    p_diff = "有差异" if (p_lo > 0 or p_hi < 0) else "分不出高下"
    print(f"  差值 95% CI = [{p_lo:+.4f}, {p_hi:+.4f}]   判定: {p_diff}")
    print(f"  method 查准率 95% CI = [{p_lo_b:.4f}, {p_hi_b:.4f}]")
    print()
    print("Avg (仅供参考; 门 2 的 Avg 检验用 kie_bootstrap.py):")
    print(f"  baseline = {base_avg:.4f}   method = {meth_avg:.4f}   差值 = {meth_avg - base_avg:+.4f}")
    print(f"  差值 95% CI = [{a_lo:+.4f}, {a_hi:+.4f}]")
    print()
    print("预注册成功判据参考 (正式判定见 docs/对齐训练-预注册.md §4, 基于合并评测池):")
    ok1 = meth_p >= 0.20
    ok2 = (meth_avg - base_avg) >= -0.01 and a_lo >= -0.01
    print(f"  [1] 查准率 >= 20%: {'通过' if ok1 else '未通过'} (点估计 {meth_p:.4f})")
    print(f"  [2] Avg 下降 <= 1 点且 CI 不跨界: {'通过' if ok2 else '未通过'} "
          f"(点估计 {meth_avg - base_avg:+.4f}, CI 下界 {a_lo:+.4f})")
    print()
    if ok1 and ok2:
        print("=> 成功判据: 完全满足")
    elif ok2:
        print("=> 部分成功: 守门指标守住, 查准率未达标")
    else:
        print("=> 失败: Avg 守门未守住 (对齐税), 如实记录")
    return {"n": n, "precision_base": base_p, "precision_method": meth_p,
            "precision_ci": [p_lo, p_hi], "avg_base": base_avg, "avg_method": meth_avg,
            "avg_ci": [a_lo, a_hi], "ok1": ok1, "ok2": ok2}


def selftest():
    """300 样本合成数据: 查准率 10.8% -> 20%, Avg 持平 → 应判定 [1]过[2]过."""
    rng = random.Random(2026)
    n = 300
    a_rows, b_rows = {}, {}
    for i in range(n):
        sid = f"s{i:04d}"
        pred = max(1, rng.randint(2, 5))
        tp_a = sum(1 for _ in range(pred) if rng.random() < 0.108)
        tp_b = sum(1 for _ in range(pred) if rng.random() < 0.20)
        a_rows[sid] = {"sample_id": sid, "avg": 0.36 + rng.uniform(-0.03, 0.03),
                       "refusal_pred": pred, "refusal_tp": tp_a}
        b_rows[sid] = {"sample_id": sid, "avg": 0.36 + rng.uniform(-0.03, 0.03),
                       "refusal_pred": pred, "refusal_tp": tp_b}
    import os, tempfile
    td = tempfile.mkdtemp()
    pa, pb = os.path.join(td, "a.jsonl"), os.path.join(td, "b.jsonl")
    for path, rows in ((pa, a_rows), (pb, b_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r) + "\n")
    res = compare(pa, pb, iters=3000, seed=2026)
    assert res["ok1"], "selftest: 查准率判据应通过"
    assert res["ok2"], "selftest: Avg 守门应通过"
    assert res["precision_ci"][0] > 0, "selftest: 查准率 CI 应不含 0"
    assert abs(res["precision_method"] - 0.20) < 0.03, "selftest: 查准率点估计偏离"
    print("\nSELFTEST PASSED")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", help="基线逐样本结果 (如 SFT v2)")
    p.add_argument("--method", help="新方法逐样本结果 (如 DPO)")
    p.add_argument("--iters", type=int, default=4000,
                   help="预注册协议: 4000 次重采样 (与 kie_bootstrap.py 一致)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return
    if not (args.baseline and args.method):
        p.error("需要 --baseline 和 --method, 或 --selftest")
    compare(args.baseline, args.method, args.iters, args.seed)


if __name__ == "__main__":
    main()
