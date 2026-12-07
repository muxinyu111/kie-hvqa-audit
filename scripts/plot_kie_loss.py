"""画训练损失曲线。读 ms-swift 输出目录里的 logging.jsonl（默认每 10 步一条记录，最后一行是整段历史的汇总，会跳过）。

用法: python plot_kie_loss.py <logging.jsonl> <输出png> [epoch 边界步数,逗号分隔] [检查点步数,逗号分隔]
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402


def setup_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "PingFang SC"):
        if n in names:
            plt.rcParams["font.sans-serif"] = [n]
            break
    plt.rcParams["axes.unicode_minus"] = False


def main():
    rows = []
    for line in open(sys.argv[1], encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if isinstance(r, dict) and "loss" in r and "global_step/max_steps" in r:
            rows.append((int(str(r["global_step/max_steps"]).split("/")[0]), float(r["loss"]), float(r["token_acc"])))
    rows.sort()
    epochs = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
    ckpts = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else []
    setup_font()
    xs = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.plot(xs, [r[1] for r in rows], color="#1f5fa8", label="训练损失")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数（每步 16 条样本，共 3 个 epoch）")
    ax.set_ylabel("损失（对数刻度）", color="#1f5fa8")
    ax2 = ax.twinx()
    ax2.plot(xs, [r[2] for r in rows], color="#c8551a", lw=1, alpha=0.8, label="token 准确率")
    ax2.set_ylabel("token 准确率", color="#c8551a")
    ax2.set_ylim(0.84, 1.0)
    for e in epochs:
        ax.axvline(e, color="gray", ls=":", lw=0.8)
    for c in ckpts:
        ax.axvline(c, color="#2a9d5c", ls="--", lw=0.8)
    if ckpts:
        ax.text(ckpts[0], ax.get_ylim()[1] * 0.7, "绿色虚线 = 保存的检查点", color="#2a9d5c", fontsize=8, va="top")
    lines = [l for l in ax.get_lines() + ax2.get_lines() if not l.get_label().startswith("_")]  # 去掉参考线
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)
    ax.set_title("Qwen3-VL-2B LoRA 在 6000 张合成退化词图上的训练过程（3080Ti，约 2 小时）", fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(sys.argv[2])
    print(f"已保存 {sys.argv[2]}，共 {len(rows)} 个记录点；最后一步损失 {rows[-1][1]:.4f}，token 准确率 {rows[-1][2]:.4f}")


if __name__ == "__main__":
    main()
