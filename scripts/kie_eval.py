"""KIE-HVQA 容错解析与分层计分。

官方 eval.py 要求模型输出是纯 JSON 且没有容错，遇到解释性文字或坏样本会直接抛异常。
这里做三件事：容错解析、剔除不合法的标准答案、按"标准答案里不清晰字符的个数"分层报告。

分层依据只看 "not clear enough Char-level OCR" 字符串本身，不看计数字段（计数字段与字符对不上）。
指标与官方一致：字符准确率（按位置逐个比对）和归一化编辑距离相似度，比较前都去掉空格。
注意官方定义下，标准答案为空的字段：字符准确率记 0、相似度记 1。所以"无退化"样本的 Nc 一项，
字符准确率对任何模型都是 0；相似度对任何模型都是满分。两个指标都报，读表时要看清楚用的是哪个。

mode=plain 的结果文件（不限格式、只读字段）单独用 Final 一项计分。

用法: python kie_eval.py <结果jsonl> [更多结果jsonl ...]
"""
import collections
import json
import re
import sys

KEYS = ("clear Char-level OCR", "not clear enough Char-level OCR", "Final OCR")
STRATA = ("无退化", "1个退化字符", ">=2个退化字符")


def parse_gt(s):
    try:
        obj = json.loads(s)
    except Exception:
        return None
    return obj if isinstance(obj, dict) and all(k in obj for k in KEYS) else None


def parse_pred(resp):
    """容错解析模型输出，返回 ({字段: 字符串}, 解析方式)。"""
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


def lev(a, b):
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pred, truth):
    p, t = pred.replace(" ", ""), truth.replace(" ", "")
    acc = sum(x == y for x, y in zip(p, t)) / len(t) if t else 0
    mx = max(len(p), len(t))
    return acc, (1 - lev(p, t) / mx if mx else 1)


def stratum(gt):
    n = len(gt[KEYS[1]].replace(" ", ""))
    return STRATA[0] if n == 0 else (STRATA[1] if n == 1 else STRATA[2])


def new_bucket():
    return {"n": 0, "fail": 0, "acc": [0.0] * 3, "sim": 0.0}


def add(b, n_fail, accs, sim):
    b["n"] += 1
    b["fail"] += n_fail
    for i in range(3):
        b["acc"][i] += accs[i]
    b["sim"] += sim


def print_table(buckets, keys, plain=False):
    if plain:
        print("| 范围 | 条数 | Final字符准确率 | Final相似度 |")
        print("|---|---|---|---|")
        for key in keys:
            if key in buckets:
                b = buckets[key]
                print(f"| {key} | {b['n']} | {b['acc'][2] / b['n']:.1%} | {b['sim'] / b['n']:.1%} |")
        return
    print("| 范围 | 条数 | 解析失败 | Clr | Nc | Final | Avg | Avg相似度 |")
    print("|---|---|---|---|---|---|---|---|")
    for key in keys:
        if key not in buckets:
            continue
        b = buckets[key]
        n = b["n"]
        c, nc, fi = (x / n for x in b["acc"])
        print(f"| {key} | {n} | {b['fail']} | {c:.1%} | {nc:.1%} | {fi:.1%} | "
              f"{(c + nc + fi) / 3:.1%} | {b['sim'] / n:.1%} |")


def evaluate(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    is_plain = rows and rows[0].get("mode") == "plain"
    buckets = collections.defaultdict(new_bucket)
    hows = collections.Counter()
    dec = collections.Counter()
    n_bad_gt = n_deg = n_deg_unparsed = 0
    fails = []
    for r in rows:
        gt = parse_gt(r["answer"])
        if gt is None:
            n_bad_gt += 1
            continue
        sub, st = r["id"].rsplit("_", 2)[0], stratum(gt)
        if gt[KEYS[1]].replace(" ", ""):
            n_deg += 1
        if is_plain:
            a, s = score(r["response"].strip(), gt[KEYS[2]])
            for key in ("all", "all:" + st, sub, sub + ":" + st):
                add(buckets[key], 0, [0.0, 0.0, a], s)
            continue
        pred, how = parse_pred(r["response"])
        hows[how] += 1
        accs, sims = [], []
        for k in KEYS:
            a, s = score(pred[k], gt[k])
            accs.append(a)
            sims.append(s)
        ok = how != "失败"
        for key in ("all", "all:" + st, sub, sub + ":" + st) + (("all:解析成功", sub + ":解析成功") if ok else ()):
            add(buckets[key], not ok, accs, sum(sims) / 3)
        if not ok and len(fails) < 2:
            fails.append(r["response"][:150].replace("\n", " "))
        g_nc = gt[KEYS[1]].replace(" ", "")
        if g_nc:
            if not ok:
                n_deg_unparsed += 1
                continue
            p_nc = list(pred[KEYS[1]].replace(" ", ""))
            p_cl, p_fin = pred[KEYS[0]].replace(" ", ""), pred[KEYS[2]].replace(" ", "")
            used = [False] * len(p_nc)
            for c in g_nc:
                idx = next((i for i, x in enumerate(p_nc) if x == c and not used[i]), None)
                if idx is not None:
                    used[idx] = True
                    dec["标为不清晰"] += 1
                elif c in p_cl:
                    dec["当成清晰字符读出"] += 1
                elif c in p_fin:
                    dec["出现在答案里但没归类"] += 1
                else:
                    dec["漏掉"] += 1
            dec["误报（多标的不清晰字符）"] += len(p_nc) - sum(used)

    print(f"=== {path}" + ("（不限格式，只读字段）" if is_plain else ""))
    print(f"样本 {len(rows)} | 标准答案不合法而剔除 {n_bad_gt} | 含退化字符的样本 {n_deg}")
    seen = []
    for r in rows:
        s = r["id"].rsplit("_", 2)[0]
        if s not in seen:
            seen.append(s)
    subs = [s for s in ("card", "ocrbench", "wild") if s in seen] + \
           [s for s in seen if s not in ("card", "ocrbench", "wild")]
    if is_plain:
        keys = ["all", "all:" + STRATA[0], "all:" + STRATA[1], "all:" + STRATA[2]]
        for s in subs:
            keys += [s] + [s + ":" + x for x in STRATA]
        print_table(buckets, keys, plain=True)
        return
    print("解析方式:", dict(hows))
    keys = ["all", "all:解析成功"] + ["all:" + x for x in STRATA]
    for s in subs:
        keys += [s, s + ":解析成功"] + [s + ":" + x for x in STRATA]
    print_table(buckets, keys)
    tot = sum(v for k, v in dec.items() if not k.startswith("误报"))
    print(f"标准答案里的不清晰字符共 {tot} 个（已排除 {n_deg_unparsed} 条解析失败样本），模型的处理方式:")
    for k, v in dec.items():
        print(f"  {k}: {v}" + (f"（{v / tot:.1%}）" if tot and not k.startswith("误报") else ""))
    for s in fails:
        print("  解析失败示例:", s)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        evaluate(p)
