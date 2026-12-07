"""按清单剔除样本后重新计分：全量口径和"干净子集"口径并排给出。

清单 results/kie/excluded_ids.json 列出已核实有问题的样本及原因：
答案与图不符、答案是标签或表头片段、三栏自相矛盾。只剔除已核实的，疑似的保留，避免把难样本当坏样本删掉。
剔除前后名次不变，说明结论不是坏样本造成的；变化大，就要以干净子集为准。

用法: python kie_subset.py <excluded_ids.json> <结果jsonl> [更多结果jsonl ...]
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_summary import pct, summarize_rows  # noqa: E402

HEAD = ("| 结果文件 | 全量条数 | 全量 Avg | 干净子集条数 | 干净子集 Avg | 相似度 全量→干净 | 不清晰查全 全量→干净 |\n"
        "|---|---|---|---|---|---|---|")


def main():
    bad = json.load(open(sys.argv[1], encoding="utf-8"))
    ids = {k for k in bad if not k.startswith("_")}
    reasons = collections.Counter(v for k, v in bad.items() if not k.startswith("_"))
    print(f"剔除清单 {len(ids)} 条: " + "；".join(f"{r} {c} 条" for r, c in reasons.items()))
    print(HEAD)
    for p in sys.argv[2:]:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        full = summarize_rows(rows)
        clean = summarize_rows([r for r in rows if r["id"] not in ids])
        avg = lambda d: d["avg"] if d["avg"] is not None else d["final"]  # noqa: E731  plain 模式只有 Final
        print(f"| {os.path.basename(p)} | {full['n']} | {pct(avg(full))} | {clean['n']} | {pct(avg(clean))} | "
              f"{pct(full['sim'])}→{pct(clean['sim'])} | {pct(full['recall'])}→{pct(clean['recall'])} |")


if __name__ == "__main__":
    main()
