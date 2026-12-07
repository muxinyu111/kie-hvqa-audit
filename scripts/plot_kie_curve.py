"""画训练曲线：各个检查点在真实基准上的成绩，旁边画几条参考线。

用法: python plot_kie_curve.py <输出png> <步数=official结果jsonl=plain结果jsonl> ... -- <参考标签=结果jsonl> ...
      official 结果画三项平均 Avg；plain 结果只有 Final 字符准确率，用虚线。
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_summary import summarize_rows  # noqa: E402
from plot_kie_loss import setup_font  # noqa: E402


def load(path, plain=False):
    d = summarize_rows([json.loads(l) for l in open(path, encoding="utf-8")])
    return d["final"] if plain else d["avg"]


def main():
    args = sys.argv[2:]
    split = args.index("--")
    points, refs = args[:split], args[split + 1:]
    setup_font()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    xs = []
    for spec in points:
        step, official, plain = spec.split("=")
        xs.append((int(step), load(official), load(plain, plain=True)))
    xs.sort()
    ax.plot([x[0] for x in xs], [x[1] for x in xs], "-o", color="#1f5fa8", label="微调模型，官方提示词（Avg）")
    ax.plot([x[0] for x in xs], [x[2] for x in xs], "--s", color="#c8551a", lw=1.2, label="微调模型，不限格式读取（Final）")
    for x in xs:
        ax.annotate(f"{x[1]:.1%}", (x[0], x[1]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#1f5fa8")
    for spec in refs:
        label, path = spec.split("=")
        v = load(path, plain=("plain" in os.path.basename(path)))
        ax.axhline(v, ls=":", lw=1, color="#555")
        x_mid = (xs[1][0] + xs[2][0]) / 2 if len(xs) > 2 else xs[-1][0]  # 标在中间两个检查点之间，避开数据点的标注
        ax.annotate(f"{label} {v:.1%}", (x_mid, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5, color="#555")
    ax.set_xlabel("训练步数（每 375 步一个 epoch）")
    ax.set_ylabel("官方字符准确率 Avg（425 条）")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks([x[0] for x in xs])
    ax.grid(alpha=0.25)
    ax.legend(handles=[Line2D([0], [0], color="#1f5fa8", marker="o", label="微调模型，官方提示词（Avg）"),
                       Line2D([0], [0], color="#c8551a", ls="--", marker="s", label="微调模型，不限格式读取（Final）"),
                       Line2D([0], [0], color="#555", ls=":", label="参考：基座模型，不训练")], fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    ax.set_title("中间检查点在 KIE-HVQA 上的成绩：没有随训练步数上升", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(sys.argv[1])
    print("已保存", sys.argv[1])


if __name__ == "__main__":
    main()
