"""把一批结果文件的关键数字汇总成一张表，避免从评测输出里手抄。计分函数直接复用 kie_eval.py，口径完全一致。

每个文件一行：
  解析失败          输出不是可解析 JSON 的条数（按 0 分计）
  Clr / Nc / Final  三个字段各自的字符准确率；Avg 是三者的平均；相似度是三个字段的平均归一化编辑距离相似度
  不清晰字符查全     标准答案里标为"不够清晰"的字符中，模型也放进 not clear enough 栏的比例
  不清晰字符查准     模型放进 not clear enough 栏的字符中，确实对上一个标准答案里不清晰字符的比例
查全、查准只统计解析成功的样本，与 kie_eval.py 的分解口径一致。plain 模式的文件只有 Final 和相似度两列。

用法: python kie_summary.py [--json] <结果jsonl> [更多结果jsonl ...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_eval import KEYS, parse_gt, parse_pred, score  # noqa: E402

HEAD = ("| 结果文件 | 条数 | 解析失败 | Clr | Nc | Final | Avg | 相似度 | 不清晰字符查全 | 查准 |\n"
        "|---|---|---|---|---|---|---|---|---|---|")


def summarize(path):
    return summarize_rows([json.loads(l) for l in open(path, encoding="utf-8")], os.path.basename(path))


def summarize_rows(rows, name=""):
    plain = bool(rows) and rows[0].get("mode") == "plain"
    n = fail = 0
    acc, sim = [0.0] * 3, 0.0
    hit = alarm = gt_nc = 0
    for r in rows:
        gt = parse_gt(r["answer"])
        if gt is None:
            continue
        n += 1
        if plain:
            a, s = score(r["response"].strip(), gt[KEYS[2]])
            acc[2], sim = acc[2] + a, sim + s
            continue
        pred, how = parse_pred(r["response"])
        fail += how == "失败"
        sims = []
        for i, k in enumerate(KEYS):
            a, s = score(pred[k], gt[k])
            acc[i], sims = acc[i] + a, sims + [s]
        sim += sum(sims) / 3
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
        gt_nc += len(truth)
    if not n:
        return {"file": os.path.basename(path), "n": 0}
    d = {"file": name, "n": n, "fail": None if plain else fail,
         "clr": None, "nc": None, "final": acc[2] / n, "avg": None if plain else sum(acc) / 3 / n, "sim": sim / n,
         "recall": None, "precision": None}
    if not plain:
        d.update(clr=acc[0] / n, nc=acc[1] / n, recall=hit / gt_nc if gt_nc else None,
                 precision=hit / (hit + alarm) if hit + alarm else None)
    return d


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def main():
    as_json = sys.argv[1] == "--json"
    paths = sys.argv[2:] if as_json else sys.argv[1:]
    res = [summarize(p) for p in paths]
    if as_json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    print(HEAD)
    for d in res:
        print(f"| {d['file']} | {d['n']} | {d['fail'] if d['fail'] is not None else '不涉及'} | {pct(d['clr'])} | "
              f"{pct(d['nc'])} | {pct(d['final'])} | {pct(d['avg'])} | {pct(d['sim'])} | {pct(d['recall'])} | "
              f"{pct(d['precision'])} |")


if __name__ == "__main__":
    main()
