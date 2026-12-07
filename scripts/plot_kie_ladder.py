"""画阶梯对照图：同一个基座模型，每级只多一个因素，官方字符准确率 Avg（清晰 / 不清晰 / 最终结果三项平均）各是多少。

用法: python plot_kie_ladder.py <excluded_ids.json> <输出png> <标签=结果jsonl> [更多 标签=结果jsonl]
      按给定顺序从下到上排列。深色条 = 全量 425 条，浅色条 = 干净子集 393 条。
      plain 模式的结果没有三项平均，画的是 Final 字符准确率，加斜线以示区别。
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_summary import summarize_rows  # noqa: E402
from plot_kie_loss import setup_font  # noqa: E402

DARK, LIGHT, EDGE = "#1f5fa8", "#b9d0ea", "#17406e"


def main():
    bad = json.load(open(sys.argv[1], encoding="utf-8"))
    ids = {k for k in bad if not k.startswith("_")}
    items = []
    for arg in sys.argv[3:]:
        label, path = arg.split("=", 1)
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        full = summarize_rows(rows)
        clean = summarize_rows([r for r in rows if r["id"] not in ids])
        get = lambda d: d["avg"] if d["avg"] is not None else d["final"]  # noqa: E731
        items.append((label, get(full), get(clean), full["avg"] is None))
    setup_font()
    fig, ax = plt.subplots(figsize=(9.5, 1.05 * len(items) + 1.6), dpi=150)
    for k, (label, full, clean, is_plain) in enumerate(items):
        hatch = "///" if is_plain else None
        ax.barh(k + 0.19, full, height=0.36, color=DARK, edgecolor=EDGE, hatch=hatch, linewidth=0.4)
        ax.barh(k - 0.19, clean, height=0.36, color=LIGHT, edgecolor=EDGE, hatch=hatch, linewidth=0.4)
        ax.text(full + 0.006, k + 0.19, f"{full:.1%}", va="center", fontsize=9)
        ax.text(clean + 0.006, k - 0.19, f"{clean:.1%}", va="center", fontsize=9, color="#444")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items], fontsize=9.5)
    ax.set_xlim(0, max(0.86, max(max(it[1], it[2]) for it in items) * 1.16))  # 至少把满分上限线画进来
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("官方字符准确率 Avg（满分上限 77.3%）" if not all(it[3] for it in items) else "Final 字符准确率")
    ax.axvline(0.773, color="#c0392b", ls="--", lw=0.9)
    ax.text(0.78, -0.6, "满分上限 77.3%", color="#c0392b", fontsize=8, va="bottom")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=DARK, label="全量 425 条"), Patch(color=LIGHT, label="干净子集 393 条")],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.5, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(sys.argv[2])
    print("已保存", sys.argv[2])


if __name__ == "__main__":
    main()
