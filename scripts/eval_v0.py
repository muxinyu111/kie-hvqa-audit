"""评测基准 v0：留出集字段级准确率，分 L1 抄写 / L2 结构 / L3 计算三层。

用法: python eval_v0.py <eval_dir> <adapter路径|none> [样本数] [模型标签]
输出: markdown 格式的分层准确率表
"""
import json
import os
import sys

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = os.path.expanduser("~/models/qwen3vl-2b")

L1_FIELDS = ["platform", "merchant.name", "merchant.phone", "order.order_id",
             "order.bill_no", "order.pickup_no", "order.order_time",
             "order.fulfill_time", "order.remark"]


def get(d, path):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def val_eq(a, b):
    """null 感知的精确匹配；数字做容差比较。"""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(b, (int, float)) or isinstance(a, (int, float)):
        try:
            return abs(float(a) - float(b)) < 0.011
        except (TypeError, ValueError):
            return False
    return str(a).strip() == str(b).strip()


def parse_json_loose(s):
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    return json.loads(s.strip())


def main():
    eval_dir = os.path.expanduser(sys.argv[1])
    adapter = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    label = sys.argv[4] if len(sys.argv) > 4 else "model"

    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    base = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base, adapter) if adapter != "none" else base
    model.eval()

    samples = [json.loads(l) for l in open(os.path.join(eval_dir, "train.jsonl"), encoding="utf-8")][:n]
    n = len(samples)  # 分母按实际样本数算，不按命令行传入的张数
    l1_hits = {f: 0 for f in L1_FIELDS}
    fmt = 0
    l2 = {"items_cnt": 0, "items_names": 0, "extras": 0, "fees": 0}
    l3 = {"original": 0, "discount": 0, "paid": 0, "paid_check": 0}

    for idx, s in enumerate(samples):
        img_path, gt = s["images"][0], json.loads(s["messages"][1]["content"])
        prompt = s["messages"][0]["content"].replace("<image>", "")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[Image.open(img_path).convert("RGB")],
                      return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        try:
            pred = parse_json_loose(resp)
            fmt += 1
        except Exception:
            pred = {}
            print(f"[{idx}] 解析失败: {resp[:120]}")

        for f in L1_FIELDS:
            l1_hits[f] += val_eq(get(pred, f), get(gt, f))
        # 类型归一化：模型可能输出 dict/变体结构，评测器必须健壮不许崩
        def as_list(x):
            if isinstance(x, dict):
                return list(x.values())
            return x or []

        def fname(f):
            return str(f.get("name")) if isinstance(f, dict) else str(f)

        def iname(i):
            return str(i.get("name")) if isinstance(i, dict) else str(i)

        pi, gi = as_list(pred.get("items")), as_list(gt.get("items"))
        l2["items_cnt"] += len(pi) == len(gi)
        l2["items_names"] += sorted(map(iname, pi)) == sorted(map(iname, gi))
        l2["extras"] += sum(len(as_list(i.get("extras"))) for i in pi if isinstance(i, dict)) \
            == sum(len(as_list(i.get("extras"))) for i in gi if isinstance(i, dict))
        pf, gf = as_list(pred.get("fees")), as_list(gt.get("fees"))
        l2["fees"] += sorted(map(fname, pf)) == sorted(map(fname, gf)) and len(pf) == len(gf)
        pp, gp = pred.get("payment") or {}, gt.get("payment") or {}
        l3["original"] += val_eq(pp.get("original_total"), gp.get("original_total"))
        l3["discount"] += val_eq(pp.get("discount_total"), gp.get("discount_total"))
        l3["paid"] += val_eq(pp.get("paid_total"), gp.get("paid_total"))
        l3["paid_check"] += (pp.get("paid_check") == gp.get("paid_check"))

    l1_score = sum(l1_hits.values()) / (len(L1_FIELDS) * n)
    l2_score = sum(l2.values()) / (4 * n)
    l3_score = sum(l3.values()) / (4 * n)
    print(f"\n===== {label} ({n} 样本) =====")
    print(f"| 模型 | 格式 | L1抄写 | L2结构 | L3计算 |")
    print(f"|---|---|---|---|---|")
    print(f"| {label} | {fmt}/{n} | {l1_score:.1%} | {l2_score:.1%} | {l3_score:.1%} |")
    print("L1明细:", {f.split('.')[-1]: f"{v}/{n}" for f, v in l1_hits.items()})
    print("L2明细:", {k: f"{v}/{n}" for k, v in l2.items()})
    print("L3明细:", {k: f"{v}/{n}" for k, v in l3.items()})


if __name__ == "__main__":
    main()
