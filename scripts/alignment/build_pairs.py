#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_pairs.py — 阶段0: on-policy 采样 + 预注册判分 + 偏好对构造.

判分与脚本 ~/scripts/kie_eval.py 完全同构 (官方三字段 JSON, 按位置逐字符比对);
采样与 ~/scripts/kie_multi_read.py 完全同构 (repeat 批量 + OOM 逐条回退),
system prompt 直接 import kie_run.SYSTEM_PROMPT, 与 SFT v2 训练一致。

用法
====

1) 采样 (GPU, 服务器上 nohup 过夜)::

    nohup python scripts/build_pairs.py --sample \\
        --input data/sample_requests.jsonl \\
        --base-model ~/models/qwen3vl-2b-sftv2-merged \\
        --output data/samples.jsonl \\
        --n 8 --temperature 0.7 --max-new-tokens 400 \\
        > logs/sample.log 2>&1 &

    # 断点续跑: 重跑同一命令即可 (自动跳过已完成 sample_id+gen_idx)
    # 冒烟测试: --limit 5;  CPU 冒烟: 环境变量 KIE_CPU_TEST=1

2) 构对 (纯 CPU)::

    python scripts/build_pairs.py --build \\
        --samples data/samples.jsonl \\
        --pairs data/dpo_pairs.jsonl --rft data/rft.jsonl \\
        --kto data/kto.jsonl --stats data/pairs_stats.md

    # 可选: --require-refusal-diff 只保留拒识信号方向正确的对

输入格式 (`sample_requests.jsonl`, 由 scripts/make_requests.py 生成)::

    {"sample_id": "rct_000123", "image": "/home/ubuntu/data/.../rct_000123.jpg",
     "prompt": "<image>What is the TOTAL on the receipt?",
     "gt_fields": {"clear Char-level OCR": "$ 1 9 9 . 5",
                   "not clear enough Char-level OCR": "5",
                   "Final OCR": "$199.55"}}

预注册 (采样开始前锁死, 之后不得回改; 全文随 data/pairs_stats.md 落盘)
======================================================================

    score = 0.5*Final + 0.25*Clr + 0.25*Nc + 0.1*Bonus
    Final/Clr/Nc = kie_eval.score() 的字符准确率: 两串去空格后按位置 zip 比对,
                   准确率 = 匹配数/len(GT串); GT 为空串时按官方口径记 0。
    Bonus = 2 * (GT 不够清晰字符被标进预测 Nc 列表的比例)
          —— 即 eval 计数里的"标为不清晰"匹配, /#GT不够清晰字符;
          样本无不够清晰字符时取 0。score 最高 1.2, 仅用于同一样本
          8 个输出之间排序, 不跨样本比较。
    解析: 逐字复制 kie_eval.parse_pred (容错 JSON); 解析失败 = 三字段全空计分。
    chosen = 解析成功且含非空字段的输出中 score 最高者 (平分取先采样者)
    rejected = 其余输出(含解析失败)中 score 最低且文本 != chosen 者
    丢弃: 全部解析失败 / 全部同文 (记入 stats)
    拒识诊断 (逐对): good = chosen 的"标为不清晰"数更多或"误报"更少且另一项
                     不劣; bad = 反向。
    --require-refusal-diff: 只保留 good 对。
    RFT 子集 = chosen 的 Final 字符准确率 == 1.0 (与真值完全一致)
    KTO label = 该输出 Final == 1.0 (逐输出二元标签, 按 (prompt,输出) 去重)

评测功效预注册 (训练开始前声明)
================================
主判据 = 合成留出 300 条, 不够清晰字符共 221 个 (174/300 条含)。
221 略低于两比例检验 80% 功效线 (~240): 若点估计达标但 bootstrap CI 含 0,
启用预声明储备 = degen_test_v2 全量 500 条 (348 个不够清晰字符) 复检。
此决定在采样开始前锁死, 不属于事后挑数。
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# 预注册常量
# ---------------------------------------------------------------------------
PREREG = {
    "w_final": 0.5,
    "w_clr": 0.25,
    "w_nc": 0.25,
    "w_bonus": 0.1,
    "bonus_multiplier": 2.0,  # 拒识位权重加倍
}

# 与 kie_eval.py 完全一致的字段名
KEYS = ("clear Char-level OCR", "not clear enough Char-level OCR", "Final OCR")


# ---------------------------------------------------------------------------
# 判分核心 — 与 ~/scripts/kie_eval.py 同构 (纯 CPU, 无第三方依赖)
# ---------------------------------------------------------------------------
def parse_pred(resp):
    """逐字复制自 kie_eval.parse_pred: 容错解析模型输出, 返回 ({字段: 值}, 方式)."""
    txt = resp.strip()
    cands = [(txt, "json")]
    nofence = re.sub(r"```(?:json)?", "", txt).strip()
    cands.append((nofence, "去围栏"))
    a, b = nofence.find("{"), nofence.rfind("}")
    if a != -1 and b > a:
        cands.append((nofence[a:b + 1], "截取花括号"))
    for cand, how in cands:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and all(k in obj for k in KEYS):
            return {k: (obj[k] if isinstance(obj[k], str) else json.dumps(obj[k], ensure_ascii=False))
                    for k in KEYS}, how
    fields, found = {}, 0
    for k in KEYS:
        m = re.search(r'[\'"]' + re.escape(k) + r'[\'"]\s*:\s*(?:"([^"]*)"|\'([^\']*)\')', txt)
        if m:
            fields[k] = m.group(1) if m.group(1) is not None else m.group(2)
            found += 1
    if found:
        return {k: fields.get(k, "") for k in KEYS}, "逐字段正则"
    return {k: "" for k in KEYS}, "失败"


def char_acc(pred, truth):
    """kie_eval.score() 的字符准确率一半: 去空格按位置 zip 比对, 空 GT 记 0 (官方口径)."""
    p, t = pred.replace(" ", ""), truth.replace(" ", "")
    return sum(x == y for x, y in zip(p, t)) / len(t) if t else 0.0


def refusal_counts(pred_fields, gt_fields):
    """镜像 kie_eval 的拒识计数: 返回 (标为不清晰数, 误报数, GT不够清晰字符数)."""
    g_nc = gt_fields[KEYS[1]].replace(" ", "")
    p_nc = (pred_fields or {}).get(KEYS[1], "").replace(" ", "")
    p_nc = list(p_nc)
    used = [False] * len(p_nc)
    matched = 0
    for c in g_nc:
        idx = next((i for i, x in enumerate(p_nc) if x == c and not used[i]), None)
        if idx is not None:
            used[idx] = True
            matched += 1
    return matched, len(p_nc) - matched, len(g_nc)


def score_output(pred_fields, gt_fields, fp_penalty=0.0):
    """预注册公式打分; 返回逐项指标 (构对、诊断、KTO 标签共用).

    fp_penalty > 0 为修正轮 (round 2) 探索配置: 加成项变为
      0.1 * (2*查全项 - fp_penalty * 误报率),  误报率 = 误报数/GT不清晰数
    默认 0.0 = 预注册 v1, 行为不变。
    """
    final = char_acc(pred_fields[KEYS[2]], gt_fields[KEYS[2]])
    clr = char_acc(pred_fields[KEYS[0]], gt_fields[KEYS[0]])
    nc = char_acc(pred_fields[KEYS[1]], gt_fields[KEYS[1]])
    matched, fp, n_gt = refusal_counts(pred_fields, gt_fields)
    bonus = PREREG["bonus_multiplier"] * matched / n_gt if n_gt else 0.0
    if n_gt and fp_penalty:
        bonus -= fp_penalty * fp / n_gt
    score = (PREREG["w_final"] * final + PREREG["w_clr"] * clr
             + PREREG["w_nc"] * nc + PREREG["w_bonus"] * bonus)
    return {
        "final": final, "clr": clr, "nc": nc,
        "bonus": bonus, "score": score,
        "marked": matched, "false_refusal": fp, "gt_unclear": n_gt,
    }


# ---------------------------------------------------------------------------
# 构对
# ---------------------------------------------------------------------------
def refusal_diff_directions(chosen, rejected):
    """拒识信号方向: good = chosen 标为不清晰更多或误报更少(另一项不劣); bad = 反向."""
    c, r = (chosen["marked"], chosen["false_refusal"]), (rejected["marked"], rejected["false_refusal"])
    if c == r:
        return 0, 0
    if c[0] >= r[0] and c[1] <= r[1]:
        return 1, 0
    if c[0] <= r[0] and c[1] >= r[1]:
        return 0, 1
    return 0, 0  # 两项交叉, 方向不明, 不计入 good/bad


def build_pairs(samples, require_refusal_diff=False, fp_penalty=0.0):
    """samples: list of dict(sample_id, image, prompt, gt_fields, output_text, gen_idx).

    返回 (pairs, pairs_meta, rft, kto, stats)
    """
    groups = defaultdict(list)
    meta = {}
    for s in samples:
        groups[s["sample_id"]].append(s)
        meta[s["sample_id"]] = {k: s[k] for k in ("image", "prompt", "system", "gt_fields")}

    pairs, pairs_meta, rft, kto = [], [], [], []
    kto_seen = set()
    stats = Counter()
    gaps = []
    for sid, outs in sorted(groups.items()):
        stats["samples_total"] += 1
        gt = meta[sid]["gt_fields"]
        if gt[KEYS[1]].replace(" ", ""):
            stats["samples_with_unclear_gt"] += 1

        scored = []
        for o in outs:
            pf, how = parse_pred(o["output_text"])
            m = score_output(pf, gt, fp_penalty=fp_penalty)
            m.update(sample_id=sid, gen_idx=o["gen_idx"], text=o["output_text"],
                     parsed_fields=pf, parse_how=how,
                     parse_ok=how != "失败")
            scored.append(m)
            key = (meta[sid]["prompt"], o["output_text"])
            if m["parse_ok"] and any(f.strip() for f in pf.values()) and key not in kto_seen:
                kto_seen.add(key)
                kto.append({
                    "messages": [
                        {"role": "system", "content": meta[sid]["system"]},
                        {"role": "user", "content": meta[sid]["prompt"]},
                        {"role": "assistant", "content": o["output_text"]},
                    ],
                    "images": [meta[sid]["image"]],
                    "label": bool(m["final"] >= 1.0 - 1e-9),
                })

        cands = [m for m in scored if m["parse_ok"] and any(f.strip() for f in m["parsed_fields"].values())]
        if not cands:
            stats["drop_all_unparseable"] += 1
            continue
        chosen = max(cands, key=lambda m: (m["score"], -m["gen_idx"]))
        others = [m for m in scored if m["text"] != chosen["text"]]
        if not others:
            stats["drop_identical_8"] += 1
            continue
        rejected = min(others, key=lambda m: (m["score"], m["gen_idx"]))

        good, bad = refusal_diff_directions(chosen, rejected)
        if good:
            stats["pairs_with_refusal_diff_good"] += 1
        if bad:
            stats["pairs_with_refusal_diff_bad"] += 1
        gaps.append(chosen["score"] - rejected["score"])
        stats["pairs_constructed"] += 1
        if chosen["score"] - rejected["score"] < 0.05:
            stats["pairs_gap_lt_0.05"] += 1
        if not rejected["parse_ok"]:
            stats["pairs_rejected_unparseable"] += 1

        if (not require_refusal_diff) or good:
            # ms-swift RLHF 格式: chosen = messages 最后一个 assistant 轮,
            # rejected_response 必填; system/user 与 SFT v2 训练格式逐字一致.
            pairs.append({
                "messages": [
                    {"role": "system", "content": meta[sid]["system"]},
                    {"role": "user", "content": meta[sid]["prompt"]},
                    {"role": "assistant", "content": chosen["text"]},
                ],
                "rejected_response": rejected["text"],
                "images": [meta[sid]["image"]],
            })
            pairs_meta.append({
                "sample_id": sid,
                "score_chosen": round(chosen["score"], 6),
                "score_rejected": round(rejected["score"], 6),
                "final_chosen": round(chosen["final"], 6),
                "marked_chosen": chosen["marked"],
                "false_refusal_chosen": chosen["false_refusal"],
                "refusal_diff_good": good,
                "refusal_diff_bad": bad,
            })
        else:
            stats["drop_no_refusal_diff"] += 1

        if chosen["final"] >= 1.0 - 1e-9:  # RFT 子集: chosen Final 与真值完全一致
            rft.append({
                "messages": [
                    {"role": "system", "content": meta[sid]["system"]},
                    {"role": "user", "content": meta[sid]["prompt"]},
                    {"role": "assistant", "content": chosen["text"]},
                ],
                "images": [meta[sid]["image"]],
            })
            stats["rft_subset"] += 1

    stats["pairs"] = len(pairs)
    stats["kto_positive"] = sum(1 for k in kto if k["label"])
    stats["kto_negative"] = len(kto) - stats["kto_positive"]
    if gaps:
        gaps.sort()
        n = len(gaps)
        stats["gap_min"] = round(gaps[0], 4)
        stats["gap_p25"] = round(gaps[n // 4], 4)
        stats["gap_median"] = round(gaps[n // 2], 4)
        stats["gap_p75"] = round(gaps[(3 * n) // 4], 4)
        stats["gap_max"] = round(gaps[-1], 4)
    return pairs, pairs_meta, rft, kto, stats


def write_stats_md(path, stats):
    lines = ["# 偏好对构造统计 (pairs_stats)", ""]
    lines += [
        "## 预注册判分函数 (采样前锁死)",
        "",
        "```",
        "score = 0.5*Final + 0.25*Clr + 0.25*Nc + 0.1*Bonus",
        "Final/Clr/Nc = kie_eval.score() 字符准确率: 去空格按位置 zip 比对, 空 GT 记 0 (官方口径)",
        "Bonus = 2 * (GT 不够清晰字符被标进预测 Nc 列表的比例) = 2 * '标为不清晰'/#GT不够清晰",
        "解析 = kie_eval.parse_pred (容错 JSON), 解析失败按三字段全空计分",
        "chosen = 解析成功且含非空字段中 score 最高; rejected = 其余中 score 最低且文本不同",
        "拒识诊断: good = chosen 标为不清晰更多或误报更少且另一项不劣; bad = 反向",
        "RFT 子集 = chosen Final==1.0; KTO label = 该输出 Final==1.0 (按 prompt+输出去重)",
        "```",
        "",
        "## 评测功效预注册 (与 docs/对齐训练-预注册.md 一致)",
        "",
        "- 主指标 = 不够清晰字符的查准率与查全率; 基线 SFT v2 真基准查准 10.8%",
        "- 实测合成留出 300 条的不够清晰字符实例 = 221 < 240, 预注册规则触发:",
        "  单 split 不做显著性检验, 一切显著性结论基于合并评测池",
        "- 合并评测池 = 合成留出 300 + KIE-HVQA 425 = 725 条 (388 个不够清晰字符实例)",
        "- 检验方法: 配对自助法 4000 次重采样, 种子 0, 95% CI 完全不跨 0 才判定有差异",
        "  (Avg 用 scripts/kie_bootstrap.py; 查准率用 scripts/alignment/bootstrap_compare.py)",
        "- 门1: 查准 >=15% 且 Avg >=36% (真基准口径) -> 进 DPO",
        "- 成功判据: 查准率 >=20% 且 Avg 下降 <=1 个点 (合并池配对检验确认)",
        "",
    ]
    lines += ["## 数量", ""]
    for k in ("samples_total", "samples_with_unclear_gt", "pairs_constructed", "pairs",
              "rft_subset", "drop_all_unparseable", "drop_identical_8", "drop_no_refusal_diff"):
        lines.append(f"- {k}: {stats.get(k, 0)}")
    lines += ["", "## 分差分布 (chosen - rejected, 按构对前统计)", ""]
    for k in ("gap_min", "gap_p25", "gap_median", "gap_p75", "gap_max", "pairs_gap_lt_0.05"):
        lines.append(f"- {k}: {stats.get(k, 'n/a')}")
    lines += ["", "## 拒识信号诊断 (预注册)", ""]
    total = max(stats.get("pairs_constructed", 0), 1)
    g, b = stats.get("pairs_with_refusal_diff_good", 0), stats.get("pairs_with_refusal_diff_bad", 0)
    lines.append(f"- 拒识信号 good 对: {g} ({g/total:.1%})  <- 过低则需 --require-refusal-diff 筛对")
    lines.append(f"- 拒识信号 bad 对 (方向反转): {b} ({b/total:.1%})  <- 过高说明对齐信号方向反转")
    lines.append(f"- rejected 不可解析占比: {stats.get('pairs_rejected_unparseable', 0)} ({stats.get('pairs_rejected_unparseable', 0)/total:.1%})")
    lines += ["", "## KTO", "",
              f"- positive (Final==1.0): {stats.get('kto_positive', 0)}",
              f"- negative: {stats.get('kto_negative', 0)}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# 采样 (GPU 侧; 与 kie_multi_read.py 同构; torch 延迟导入, CPU 机器 --build 不受影响)
# ---------------------------------------------------------------------------
def generate_batch(model, proc, img, text, n, max_new_tokens):
    """与 kie_multi_read.generate 相同: repeat 批量 + OOM 逐条回退."""
    import torch
    inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
    # 同一张图复制 n 份。图片 patch 第 0 维按图连续排列, 必须整块 repeat
    inputs = {k: (v.repeat(n, *(1,) * (v.ndim - 1)) if isinstance(v, torch.Tensor) else v)
              for k, v in inputs.items()}
    kw = {"max_new_tokens": max_new_tokens, "do_sample": True,
          "temperature": 0.7, "top_p": 0.8, "top_k": 20}
    try:
        with torch.inference_mode():
            out = model.generate(**inputs, **kw)
        return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("[batch OOM] fall back to one-by-one sampling", flush=True)
        outs = []
        for _ in range(n):
            one = {k: (v[:1] if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            with torch.inference_mode():
                out = model.generate(**one, **kw)
            outs.append(proc.batch_decode(out[:, one["input_ids"].shape[1]:], skip_special_tokens=True)[0])
        return outs


def run_sample(args):
    # 拒识采样依赖服务器上的 kie_run (SYSTEM_PROMPT 与 SFT v2 训练逐字一致)
    sys.path.insert(0, os.path.expanduser("~/scripts"))
    from kie_run import SYSTEM_PROMPT, load_image  # noqa: E402
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cpu_test = os.environ.get("KIE_CPU_TEST") == "1"
    model_dir = os.path.expanduser(args.base_model)
    with open(args.input, encoding="utf-8") as f:
        requests = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        requests = requests[:args.limit]

    done = set()
    if os.path.exists(args.output):  # 断点续跑
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["sample_id"], r["gen_idx"]))
                except json.JSONDecodeError:
                    continue
        print(f"[resume] 已有 {len(done)} 条输出, 跳过", flush=True)

    print(f"[load] {model_dir} (cpu_test={cpu_test})", flush=True)
    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.float32 if cpu_test else torch.bfloat16,
        device_map="cpu" if cpu_test else "cuda:0")
    model.eval()

    t0, n_done = time.time(), 0
    with open(args.output, "a", encoding="utf-8") as fout:
        for i, req in enumerate(requests):
            pending = [g for g in range(args.n) if (req["sample_id"], g) not in done]
            if not pending:
                continue
            img_path = req["image"] if os.path.isabs(req["image"]) else os.path.expanduser(req["image"])
            img = load_image(img_path)
            question = req["prompt"].replace("<image>", "").strip()
            text = proc.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": [
                     {"type": "image", "image": img_path},
                     {"type": "text", "text": question}]}],
                tokenize=False, add_generation_prompt=True)
            torch.manual_seed(1000 + i)  # 每条样本可复现 (沿用 kie_multi_read 约定)
            texts = generate_batch(model, proc, img, text, args.n, args.max_new_tokens)
            for g, t in enumerate(texts):
                if (req["sample_id"], g) in done:
                    continue
                fout.write(json.dumps({
                    "sample_id": req["sample_id"],
                    "image": img_path,
                    "system": SYSTEM_PROMPT,
                    "prompt": req["prompt"],
                    "gt_fields": req["gt_fields"],
                    "gen_idx": g,
                    "output_text": t,
                }, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 25 == 0:
                rate = (time.time() - t0) / n_done
                eta_h = rate * (len(requests) - i - 1) / 3600
                print(f"[{i+1}/{len(requests)}] {rate:.1f}s/样本 预计剩余 {eta_h:.1f}h", flush=True)
    print(f"SAMPLE_DONE n={n_done} elapsed={(time.time()-t0)/3600:.2f}h", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", action="store_true", help="GPU on-policy 采样 (服务器)")
    p.add_argument("--build", action="store_true", help="CPU 判分+构对")
    p.add_argument("--input", default="data/sample_requests.jsonl")
    p.add_argument("--base-model", default="~/models/qwen3vl-2b-sftv2-merged")
    p.add_argument("--output", default="data/samples.jsonl")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条 (冒烟测试)")
    p.add_argument("--samples", default=None, help="--build: 采样输出文件")
    p.add_argument("--pairs", default="data/dpo_pairs.jsonl")
    p.add_argument("--rft", default="data/rft.jsonl")
    p.add_argument("--kto", default="data/kto.jsonl")
    p.add_argument("--stats", default="data/pairs_stats.md")
    p.add_argument("--require-refusal-diff", action="store_true",
                   help="只保留拒识信号方向 good 的对")
    p.add_argument("--fp-penalty", type=float, default=0.0,
                   help="修正轮(round 2): 加成项扣 误报率×该系数; 默认 0 = 预注册 v1")
    args = p.parse_args()

    if args.sample:
        run_sample(args)
        return

    if args.build:
        src = args.samples or args.output
        with open(src, encoding="utf-8") as f:
            samples = [json.loads(l) for l in f if l.strip()]
        pairs, pairs_meta, rft, kto, stats = build_pairs(samples, args.require_refusal_diff,
                                                         fp_penalty=args.fp_penalty)
        os.makedirs(os.path.dirname(args.pairs) or ".", exist_ok=True)
        meta_path = args.pairs.replace(".jsonl", ".meta.jsonl")
        for path, rows in ((args.pairs, pairs), (meta_path, pairs_meta),
                           (args.rft, rft), (args.kto, kto)):
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_stats_md(args.stats, stats)
        print(json.dumps({k: stats.get(k) for k in sorted(stats)}, ensure_ascii=False, indent=2))
        print(f"[ok] {args.pairs} ({len(pairs)}) {args.rft} ({len(rft)}) {args.kto} ({len(kto)})")
        return

    p.error("需要 --sample 或 --build")


if __name__ == "__main__":
    main()
