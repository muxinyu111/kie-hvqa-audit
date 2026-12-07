"""真实票 GT 清洗：GLM-4V 草稿 → schema v1.1 规范化。

自动修复：fees 对象/汇总行、order_mode 变体、遮挡分档字符串、prep 字符串、数字类型。
无法自动修复的语义问题（如字段值放错位置）记入报告，留人工复核。
用法: python clean_real_labels.py <labels.jsonl> <输出_clean.jsonl> [report.md]
"""
import json
import os
import re
import sys

MODE_MAP = {"外卖": "外卖配送", "外卖单": "外卖配送", "配送": "外卖配送",
            "自提": "到店自提", "自取": "到店自提", "到店自提": "到店自提",
            "堂食": "堂食", "店内点餐": "堂食"}
SUMMARY_NAMES = {"原价合计", "应付金额", "实付金额", "合计", "应收", "实收", "付款合计"}
OCC_MAP = {"清晰": 0, "无": 0, "无遮挡": 0, "部分遮挡": 1, "轻度遮挡": 1,
           "严重遮挡": 2, "重度遮挡": 2}


def parse_json_loose(s):
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    return json.loads(s.strip())


def to_num(v):
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def norm_str_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in re.split(r"[,，、/;；]", str(v)) if x.strip()]


def clean(gt):
    if not isinstance(gt, dict):
        return None, ["整体不是 JSON 对象"]
    g = json.loads(json.dumps(gt))
    changes = []
    om = g.get("meta", {}).get("order_mode")
    if isinstance(om, str) and om in MODE_MAP and MODE_MAP[om] != om:
        changes.append(f"order_mode: {om}→{MODE_MAP[om]}")
        g["meta"]["order_mode"] = MODE_MAP[om]
    pn = g.get("order", {}).get("pickup_no")
    if isinstance(pn, (int, float)):
        g["order"]["pickup_no"] = str(int(pn))
        changes.append("pickup_no: 数字→字符串")
    pc = g.get("payment", {}).get("paid_check")
    if pc is not None and not isinstance(pc, bool):
        g["payment"]["paid_check"] = None
        changes.append(f"paid_check: {pc!r}→null（非布尔，待人工确认原意）")
    ol = g.get("quality", {}).get("occlusion_level")
    if isinstance(ol, str):
        if ol in OCC_MAP:
            g["quality"]["occlusion_level"] = OCC_MAP[ol]
            changes.append(f"occlusion_level: '{ol}'→{OCC_MAP[ol]}")
        else:
            g["quality"]["occlusion_level"] = None
            changes.append(f"occlusion_level: '{ol}'→null（待人工分档）")
    for it in g.get("items") or []:
        if not isinstance(it, dict):
            continue
        if isinstance(it.get("prep"), str):
            it["prep"] = norm_str_list(it["prep"])
        if not it.get("ambiguous"):
            it["ambiguous"] = False
    if isinstance(g.get("fees"), dict):
        g["fees"] = [{"name": str(k), "amount": to_num(v)} for k, v in g["fees"].items()]
        changes.append("fees: 对象→数组")
    kept, dropped = [], []
    for f in g.get("fees") or []:
        if isinstance(f, dict) and str(f.get("name", "")).strip() in SUMMARY_NAMES:
            dropped.append(str(f.get("name")))
            continue
        kept.append(f)
    if dropped:
        g["fees"] = kept
        changes.append(f"fees: 移除汇总行{dropped}（汇总应属 payment，金额待人工核对）")
    p = g.get("payment") or {}
    for k in ("original_total", "discount_total", "paid_total"):
        if p.get(k) is not None:
            n = to_num(p[k])
            if n is None:
                p[k] = None
                changes.append(f"payment.{k}: 非数值→null（待人工）")
    return g, changes


def main():
    src, dst = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    report = os.path.expanduser(sys.argv[3]) if len(sys.argv) > 3 else None
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    rep = ["# 真实票清洗报告", "", "| 图 | 清洗动作 |", "|---|---|"]
    n_ok = 0
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            try:
                gt, changes = clean(parse_json_loose(r["gt"]))
            except Exception as e:
                rep.append(f"| {os.path.basename(r['image'])} | 解析失败: {e} |")
                continue
            n_ok += 1
            name = os.path.basename(r["image"])
            out = {"image": r["image"], "gt": gt, "clean_changes": changes}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            rep.append(f"| {name} | {'; '.join(changes) if changes else '无需修改'} |")
    if report:
        with open(report, "w", encoding="utf-8") as f:
            f.write("\n".join(rep) + "\n")
    print(f"清洗完成: {n_ok}/{len(rows)} -> {dst}")


if __name__ == "__main__":
    main()
