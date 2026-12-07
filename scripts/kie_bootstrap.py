"""自助法检验：各项结果之间的差距是真实差异还是噪声。

对样本有放回重采样（默认 4000 次），给出每项结果的 95% 置信区间，以及若干配对差值的区间。
配对比较用同一批重采样下标，区间跨过 0 说明两者分不出高下。指标是官方字符准确率 Avg（解析失败按 0 分）。

用法: python kie_bootstrap.py [--seed 0] [--n 4000] [--diff "甲=乙" ...] <标签=结果jsonl> [更多 标签=结果jsonl]
      plain 模式的结果文件只有 Final，自动改用 Final。
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_eval import KEYS, parse_gt, parse_pred, score  # noqa: E402


def per_sample(path):
    """每条样本的得分，按 id 存。"""
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        gt = parse_gt(r["answer"])
        if gt is None:
            continue
        if r.get("mode") == "plain":
            out[r["id"]] = score(r["response"].strip(), gt[KEYS[2]])[0]
        else:
            pred, _ = parse_pred(r["response"])
            out[r["id"]] = sum(score(pred[k], gt[k])[0] for k in KEYS) / 3
    return out


def ci(vals, rng, n_boot):
    n = len(vals)
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return bs[int(n_boot * 0.025)], bs[-int(n_boot * 0.025)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--diff", action="append", default=[], help="要比较的一对，写成 甲=乙，标签用 results 里给的名字")
    ap.add_argument("results", nargs="+", help="标签=结果jsonl")
    a = ap.parse_args()
    data = {spec.split("=", 1)[0]: per_sample(spec.split("=", 1)[1]) for spec in a.results}
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    rng = random.Random(a.seed)
    print(f"共同样本 {len(ids)} 条，自助法重采样 {a.n} 次，随机种子 {a.seed}。指标：官方字符准确率 Avg（plain 结果用 Final）。\n")
    print("| 结果 | 平均 | 95% 置信区间 |")
    print("|---|---|---|")
    means = {}
    for k, d in data.items():
        vals = [d[i] for i in ids]
        lo, hi = ci(vals, rng, a.n)
        means[k] = sum(vals) / len(vals)
        print(f"| {k} | {means[k]:.1%} | [{lo:.1%}, {hi:.1%}] |")
    if a.diff:
        print("\n| 配对差值 | 差值 | 95% 置信区间 | 结论 |")
        print("|---|---|---|---|")
        for spec in a.diff:
            x, y = spec.split("=", 1)
            diff = [data[x][i] - data[y][i] for i in ids]
            lo, hi = ci(diff, rng, a.n)
            verdict = "有差异" if lo > 0 or hi < 0 else "分不出高下"
            print(f"| {x} − {y} | {sum(diff) / len(diff):+.1%} | [{lo:+.1%}, {hi:+.1%}] | {verdict} |")


if __name__ == "__main__":
    main()
