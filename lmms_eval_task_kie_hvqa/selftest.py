"""KIE-HVQA 任务包的无 GPU 自测：容错解析分级、官方计分、干净子集过滤、提示词变体。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils  # noqa: E402


def main():
    # 1. 解析分级：纯 json / 围栏 / 解释前后缀 / 裸值 / 逐字段 / 失败
    good = json.dumps({k: "x" for k in utils.KEYS}, ensure_ascii=False)
    assert utils.kie_parse_pred(good) == ({k: "x" for k in utils.KEYS}, True)
    fields, ok = utils.kie_parse_pred("```json\n" + good + "\n```")
    assert fields is not None and not ok
    fields, ok = utils.kie_parse_pred("Here is my answer:\n" + good + "\nHope it helps.")
    assert fields is not None and not ok
    fields, _ = utils.kie_parse_pred('"clear Char-level OCR": "a b", "not clear enough Char-level OCR": "", "Final OCR": "ab"')
    assert fields["Final OCR"] == "ab"
    fields, ok = utils.kie_parse_pred("I cannot read it.")
    assert fields["clear Char-level OCR"] == "" and not ok

    # 2. 计分：空串标准答案 char acc 记 0（官方口径）；模型有输出时相似度也是 0，输出同样为空才记 1
    acc, sim = utils._score("whatever", "")
    assert acc == 0 and sim == 0
    acc, sim = utils._score("", "")
    assert acc == 0 and sim == 1
    acc, sim = utils._score("abcd", "ab_d")
    assert abs(acc - 0.75) < 1e-9 and abs(sim - 0.75) < 1e-9

    # 3. process_results：坏标准答案返回全 None（聚合时跳过）
    out = utils.kie_process_results({"id": "card_1_14", "answer": "{bad json"}, ["anything"])
    assert all(v is None for v in out.values())

    # 4. 干净子集过滤：excluded 里的 id 返回 None，clean 聚合跳过
    doc_ex = {"id": "card_2_1", "answer": good, "problem": "q"}
    out = utils.kie_process_results(doc_ex, [good])
    assert out["kie_avg_char_acc"] is not None and out["kie_avg_char_acc_clean"] is None
    assert utils.agg_mean_skip_none([0.5, None, 1.0]) == 0.75

    # 5. 满分上限：输出等于标准答案时，无退化样本（不清晰栏空串）三项平均 = 77.3% 量级
    golds = []
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "kie", "base2b_plain.jsonl")
    if os.path.exists(src):
        for line in open(src, encoding="utf-8"):
            try:
                golds.append(json.loads(json.loads(line)["answer"]))
            except Exception:
                pass
        vals = []
        for a in golds:
            accs = [utils._score(a[k], a[k])[0] for k in utils.KEYS]
            vals.append(sum(accs) / 3)
        cap = sum(vals) / len(vals)
        print(f"满分上限自检：{len(golds)} 条，输出=标准答案时三项平均 {cap:.1%}（应为 77.3%）")
        assert abs(cap - 0.773) < 0.01

    # 6. 提示词变体
    doc = {"problem": "<image>\n What is the TOTAL?", "answer": good, "id": "wild_1"}
    assert "categorize each character" in utils.kie_doc_to_text(doc)
    assert "ONLY the JSON" in utils.kie_doc_to_text(doc, {"prompt": "strict"})
    plain = utils.kie_doc_to_text(doc, {"prompt": "plain"})
    assert "TOTAL" in plain and "categorize" not in plain
    assert "What is the TOTAL?" in utils.kie_doc_to_text(doc).strip().split("\n")[-1]

    print("selftest 全部通过")


if __name__ == "__main__":
    main()
