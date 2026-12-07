"""把"基座 2B 和 4B 读出的内容都与标准答案对不上"的可疑样本挑出来分组、排序，并拼成带说明的核对图。

分组优先级：标准答案干净（没有不清晰字符、内部没有空格占位）且两个模型读数一致的排最前——这些最可能是标注错误。
同时输出一份清单 jsonl（含问题、标准答案、三个模型的读取），供人工核对时对照。

用法: python audit_wild.py [最多拼图条数=60]
"""
import json
import os
import subprocess
import sys
from collections import Counter

DS = os.path.expanduser("~/dl/kie_hvqa/kie_hocr.jsonl")
R = os.path.expanduser("~/results_kie")
DATA = os.path.expanduser("~/dl/kie_hvqa/data")
BAD = "对不上"


def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def ns(s):
    return s.replace(" ", "")


def is_subseq(small, big):
    it = iter(big)
    return all(c in it for c in small)


def classify(rr):
    try:
        gt = json.loads(rr["answer"])
    except Exception:
        return None
    g, p = ns(gt["Final OCR"]), ns(rr["response"].strip())
    if not g or not p:
        return "空"
    if g == p:
        return "一致"
    if is_subseq(g, p):
        return "读得更多"
    if is_subseq(p, g):
        return "读了一部分"
    return BAD


def main():
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    qa = {}
    for line in open(DS, encoding="utf-8"):
        r = json.loads(line)
        qa[r["id"]] = (r["image"], r["problem"].replace("<image>", "").replace(
            "Answer this question using the text in the image directly", "").strip())
    b2 = load(os.path.join(R, "base2b_plain.jsonl"))
    b4 = load(os.path.join(R, "base4b_plain.jsonl"))
    sft = load(os.path.join(R, "sftv1_official.jsonl"))
    ex = {k for k in json.load(open(os.path.join(R, "excluded_ids.json"), encoding="utf-8")) if not k.startswith("_")}

    susp, rest = [], []
    for i in sorted(b2):
        if i in ex or i not in b4 or classify(b2[i]) != BAD or classify(b4[i]) != BAD:
            continue
        gt = json.loads(b2[i]["answer"])
        f = gt["Final OCR"]
        clean = not gt["not clear enough Char-level OCR"].strip() and " " not in f.strip()
        item = (i, clean, ns(b2[i]["response"]) == ns(b4[i]["response"]))
        (susp if i.startswith("wild") else rest).append(item)
    susp.sort(key=lambda x: (not x[1], not x[2], x[0]))  # 干净GT优先，读数一致优先
    print(f"wild 可疑 {len(susp)} 条，card/ocrbench 剩余可疑 {len(rest)} 条（{[x[0] for x in rest]}）")
    print("分组（干净GT, 读数一致）:", dict(Counter((x[1], x[2]) for x in susp)))

    manifest = []
    for i, clean, agree in susp:
        gt = json.loads(b2[i]["answer"])
        try:
            s = json.loads(sft[i]["response"])["Final OCR"]
        except Exception:
            s = "?"
        manifest.append({"id": i, "clean_gt": clean, "agree": agree, "q": qa[i][1], "gt": gt["Final OCR"],
                         "nc": gt["not clear enough Char-level OCR"], "b2": b2[i]["response"].strip(),
                         "b4": b4[i]["response"].strip(), "sft": s})
    with open(os.path.join(R, "wild_audit_manifest.jsonl"), "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    out = os.path.expanduser("~/tmp_audit")
    os.makedirs(out, exist_ok=True)
    t = lambda s, n: (s or "").replace("\n", " ")[:n]  # noqa: E731
    pick = [m["id"] for m in manifest[:cap]]
    for k in range(0, len(pick), 6):
        specs = []
        for i in pick[k:k + 6]:
            m = next(x for x in manifest if x["id"] == i)
            img = os.path.join(DATA, os.path.basename(qa[i][0]))
            specs.append(f"{img}|{m['id']}  干净GT={m['clean_gt']} 读数一致={m['agree']}|问:{t(m['q'], 52)}|"
                         f"GT:{t(m['gt'], 30)} 不清晰:{t(m['nc'], 8)}|2B:{t(m['b2'], 36)}|4B:{t(m['b4'], 32)}|SFT:{t(m['sft'], 30)}")
        subprocess.run([sys.executable, "-I", os.path.expanduser("~/scripts/make_contact_sheet.py"),
                        f"{out}/sheet{k // 6:02d}.jpg", "3", "560"] + specs, check=True)
    print(f"拼图 {(-(-len(pick) // 6))} 张 -> {out}，清单 wild_audit_manifest.jsonl")


if __name__ == "__main__":
    main()
