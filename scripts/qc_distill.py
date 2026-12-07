"""Step5 Phase A.5：老师输出质检，生成蒸馏数据集。

标准：JSON 可解析 + payment 三项全对 + 遮挡字段全为 null + 未被遮挡的 L1 字段答对 ≥80%。
用法: python qc_distill.py
输出: ~/data/distill_occ/distill_train.jsonl（swift 格式）
"""
import json
import os

DATA = os.path.expanduser("~/data/distill_occ")
L1 = ["platform", "merchant.name", "merchant.phone", "order.order_id",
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
    gt_all = json.load(open(os.path.join(DATA, "labels.json"), encoding="utf-8"))
    teacher = [json.loads(l) for l in open(os.path.join(DATA, "teacher_out.jsonl"), encoding="utf-8")]
    samples = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"), encoding="utf-8")]

    kept, stats = [], {"parse": 0, "occ_null": 0, "l1": 0, "pay": 0}
    occ_total = occ_null_total = 0
    for t in teacher:
        i = t["index"]
        gt = gt_all[i]
        occ = gt.get("quality", {}).get("occluded_fields", [])
        try:
            pred = parse_json_loose(t["response"])
        except Exception:
            continue
        if not isinstance(pred, dict):
            continue
        stats["parse"] += 1
        null_flags = [get(pred, p) is None for p in occ]
        occ_total += len(occ)
        occ_null_total += sum(null_flags)
        if all(null_flags):
            stats["occ_null"] += 1
        # 阈值按未被遮挡的字段数算：遮 2~3 个字段时最多只剩 6~7 个可答，写死 8 会必然不过
        visible = [f for f in L1 if f not in occ]
        l1_pass = sum(val_eq(get(pred, f), get(gt, f)) for f in visible) >= 0.8 * len(visible)
        if l1_pass:
            stats["l1"] += 1
        pp, gp = pred.get("payment") or {}, gt.get("payment") or {}
        pay_ok = all(val_eq(pp.get(k), gp.get(k)) for k in
                     ("original_total", "discount_total", "paid_total"))
        if pay_ok:
            stats["pay"] += 1
        if l1_pass and pay_ok and all(null_flags):
            samples[i]["messages"][1]["content"] = t["response"].strip()
            kept.append(i)

    with open(os.path.join(DATA, "distill_train.jsonl"), "w", encoding="utf-8") as f:
        for i in kept:
            f.write(json.dumps(samples[i], ensure_ascii=False) + "\n")
    n = len(teacher)
    print(f"老师质检: 可解析 {stats['parse']}/{n} | 被遮挡字段输出null {occ_null_total}/{occ_total} | "
          f"整票遮挡全null {stats['occ_null']}/{n} | 非遮挡L1>=80% {stats['l1']}/{n} | "
          f"payment全对 {stats['pay']}/{n} | 最终保留 {len(kept)}/{n} -> distill_train.jsonl")


if __name__ == "__main__":
    main()
