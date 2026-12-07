"""KIE-HVQA 上的 few-shot 基线：官方 system 提示词不变，在对话里先给两个"图 + 问题 + 标准格式答案"的例子，再问正式问题。

两个例子由 scripts/gen_degraded_kv.py 现做（种子 99，与训练集、留出集的种子都不同），不用基准里的任何样本，
避免把测试样本当成例子。一个例子没有任何退化字符，另一个同时含"不够清晰"和"认不出"的字符，合起来覆盖三类。
答案都不长，省上下文。

只做推理、保存原文，计分在 kie_eval.py。
用法: python kie_run_fewshot.py <输出jsonl> [模型目录] [起始] [结束]     输出是追加写入的
"""
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_degraded_kv import load_fonts, make_sample  # noqa: E402
from kie_run import DATA, MODEL_DIR, SYSTEM_PROMPT, load_image  # noqa: E402

FEWSHOT_DIR = os.path.expanduser("~/data/degen_fewshot")
NC_KEY = "not clear enough Char-level OCR"


def make_examples():
    """返回 [(图, 问题, 答案), (图, 问题, 答案)]：第一个没有任何退化字符，第二个同时含轻度和重度退化。"""
    rng, fonts = random.Random(99), load_fonts()
    os.makedirs(os.path.join(FEWSHOT_DIR, "images"), exist_ok=True)
    found = {}
    for i in range(1000):
        img, q, ans, n_deg, deg = make_sample(rng, fonts, i, FEWSHOT_DIR)
        if len(json.loads(ans)["Final OCR"]) > 14:
            os.remove(img)
            continue
        levels = {lv for _, lv in deg.values()}
        if n_deg == 0 and "clean" not in found:
            found["clean"] = (img, q, ans)
        elif levels == {"mild", "severe"} and "mixed" not in found:
            found["mixed"] = (img, q, ans)
        else:
            os.remove(img)
        if len(found) == 2:
            break
    return [found["clean"], found["mixed"]]


def main():
    out_path = sys.argv[1]
    model_dir = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else MODEL_DIR
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9

    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    examples = make_examples()

    rows = [json.loads(l) for l in open(os.path.join(DATA, "kie_hocr.jsonl"), encoding="utf-8")]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0, n_ok = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if not (start <= i < end):
                continue
            img_path = (r["image"] if os.path.isabs(r["image"])
                        else os.path.join(DATA, "data", os.path.basename(r["image"])))
            if not os.path.exists(img_path):
                continue
            question = r["problem"].replace("<image>", "").replace(
                "Answer this question using the text in the image directly", "").strip()
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
            for ex_img, ex_q, ex_a in examples:
                msgs.append({"role": "user", "content": [{"type": "image", "image": ex_img}, {"type": "text", "text": ex_q}]})
                msgs.append({"role": "assistant", "content": ex_a})
            msgs.append({"role": "user", "content": [{"type": "image", "image": img_path}, {"type": "text", "text": question}]})
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            paths = [ex[0] for ex in examples] + [img_path]
            inputs = proc(text=[text], images=[load_image(p) for p in paths], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
            resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"index": i, "id": r["id"], "image": r["image"], "mode": "official",
                                "answer": r["answer"], "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if n_ok % 40 == 0:
                print(f"[fewshot] {n_ok} done, {(time.time() - t0) / n_ok:.1f}s/sample", flush=True)
    print(f"KIE_RUN_DONE mode=fewshot ok={n_ok} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
