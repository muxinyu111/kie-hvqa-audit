"""把 card / ocrbench 子集里"基座 2B 和 4B 读出的内容都与标准答案对不上"的可疑样本拼成对照图。

和 audit_wild.py 同一套规则，只是子集不同、排版更宽松（card 证件图较大，每张 2×3=6 格）。
用法: python audit_card.py
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_wild import BAD, classify, load  # noqa: E402

DS = os.path.expanduser("~/dl/kie_hvqa/kie_hocr.jsonl")
R = os.path.expanduser("~/results_kie")
DATA = os.path.expanduser("~/dl/kie_hvqa/data")


def main():
    qa = {}
    for line in open(DS, encoding="utf-8"):
        r = json.loads(line)
        qa[r["id"]] = (r["image"], r["problem"].replace("<image>", "").replace(
            "Answer this question using the text in the image directly", "").strip())
    b2 = load(os.path.join(R, "base2b_plain.jsonl"))
    b4 = load(os.path.join(R, "base4b_plain.jsonl"))
    sft = load(os.path.join(R, "sftv1_official.jsonl"))
    ex = {k for k in json.load(open(os.path.join(R, "excluded_ids.json"), encoding="utf-8")) if not k.startswith("_")}
    ids = sorted(i for i in b2 if i not in ex and i in b4 and not i.startswith("wild")
                 and classify(b2[i]) == BAD and classify(b4[i]) == BAD)
    print(len(ids), "条:", ids)
    out = os.path.expanduser("~/tmp_audit")
    os.makedirs(out, exist_ok=True)
    t = lambda s, n: (s or "").replace("\n", " ")[:n]  # noqa: E731
    for k in range(0, len(ids), 6):
        specs = []
        for i in ids[k:k + 6]:
            try:
                gt = json.loads(b2[i]["answer"])
                sft_a = json.loads(sft[i]["response"])["Final OCR"]
            except Exception:
                continue
            img = os.path.join(DATA, os.path.basename(qa[i][0]))
            short = i.rsplit("_", 1)[-1] if i.startswith("ocrbench") else i
            specs.append(f"{img}|{short}  问:{t(qa[i][1], 56)}|GT:{t(gt['Final OCR'], 34)} 不清晰:{t(gt['not clear enough Char-level OCR'], 8)}|"
                         f"2B:{t(b2[i]['response'], 38)}|4B:{t(b4[i]['response'], 34)}|SFT:{t(sft_a, 30)}")
        subprocess.run([sys.executable, "-I", os.path.expanduser("~/scripts/make_contact_sheet.py"),
                        f"{out}/card_{k // 6:02d}.jpg", "2", "660"] + specs, check=True)
    with open(os.path.join(R, "card_audit_manifest.jsonl"), "w", encoding="utf-8") as f:
        for i in ids:
            try:
                gt = json.loads(b2[i]["answer"])
            except Exception:
                continue
            f.write(json.dumps({"id": i, "q": qa[i][1], "gt": gt["Final OCR"],
                                "nc": gt["not clear enough Char-level OCR"],
                                "b2": b2[i]["response"].strip(), "b4": b4[i]["response"].strip(),
                                "sft": (json.loads(sft[i]["response"])["Final OCR"] if i in sft else "?")},
                               ensure_ascii=False) + "\n")
    print("拼图 ->", out)


if __name__ == "__main__":
    main()
