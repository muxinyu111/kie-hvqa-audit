"""在 KIE-HVQA（NeurIPS 2025 退化文档 OCR 幻觉基准）上跑模型推理，保存原始输出。

三种提示方式：
  official  官方 infer_qwen.py 的 system 提示词（含格式说明和一个示例）
  strict    official + 末尾追加"只输出 JSON 对象，不要任何解释"
  plain     不要求格式，只让它按原样读出字段，读不出的字符用空格占位，用来测不限格式时的识字能力

图片缩放到不超过 max_pixels（与官方处理器设置一致）。只做推理、保存原文，计分在 kie_eval.py。
用法: python kie_run.py <输出jsonl> [adapter目录|none] [起始] [结束] [official|strict|plain] [模型目录] [数据集jsonl]
      数据集每行含 id / image（绝对路径则直接用）/ problem（含 <image> 占位）/ answer（标准答案 JSON 字符串）；
      不传则用 KIE-HVQA 自带的 429 条。
"""
import json
import os
import sys
import time

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = os.path.expanduser("~/models/qwen3vl-2b")
DATA = os.path.expanduser("~/dl/kie_hvqa")
MAX_PIXELS = 2097152
SYSTEM_PROMPT = '''You are a highly specialized OCR model that processes images containing text and number. Your task is to answer the question and categorize each character based on it
Clear Char-level OCR: List characters in the answer that are clearly recognize, separated by spaces.
Not clear enough Char-level OCR: List characters in the answer that are recognized but not clear enough, separated by spaces.
Clear number: Count of numbers that are clearly recognized.
Not clear enough number: Count of numbers that are recognized but not clear enough.
Final OCR: Compile all recognized characters and numbers  in the answer into a single output, maintaining their original order.
{
  "clear Char-level OCR": "0 1 5 S t i t i",
  "not clear enough Char-level OCR": "2",
  "clear number": 8,
  "not clear enough number": 1,
  "Final OCR": "2015 S ti ti"
}
'''
STRICT_SUFFIX = '''
Respond with ONLY the JSON object. Do not include any explanation or any text before or after the JSON.
'''
PLAIN_SUFFIX = (" Answer with only the exact text as it appears in the image; put a single space in place of "
                 "any character you cannot read, and nothing else.")


def load_image(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w * h > MAX_PIXELS:
        s = (MAX_PIXELS / (w * h)) ** 0.5
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))))
    return img


def build_messages(mode, img_path, question):
    content = [{"type": "image", "image": img_path}, {"type": "text", "text": question}]
    if mode == "official":
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    if mode == "strict":
        return [{"role": "system", "content": SYSTEM_PROMPT + STRICT_SUFFIX}, {"role": "user", "content": content}]
    content[1]["text"] = question + PLAIN_SUFFIX
    return [{"role": "user", "content": content}]


def main():
    out_path = sys.argv[1]
    adapter = sys.argv[2] if len(sys.argv) > 2 else "none"
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    mode = sys.argv[5] if len(sys.argv) > 5 else "official"
    model_dir = os.path.expanduser(sys.argv[6]) if len(sys.argv) > 6 else MODEL_DIR

    proc = AutoProcessor.from_pretrained(model_dir)
    base = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base, adapter) if adapter != "none" else base
    model.eval()

    dataset = os.path.expanduser(sys.argv[7]) if len(sys.argv) > 7 else os.path.join(DATA, "kie_hocr.jsonl")
    rows = [json.loads(l) for l in open(dataset, encoding="utf-8")]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0, n_ok, n_skip = time.time(), 0, 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if not (start <= i < end):
                continue
            img_path = (r["image"] if os.path.isabs(r["image"])
                        else os.path.join(DATA, "data", os.path.basename(r["image"])))
            if not os.path.exists(img_path):
                n_skip += 1
                continue
            question = r["problem"].replace("<image>", "").replace(
                "Answer this question using the text in the image directly", "").strip()
            text = proc.apply_chat_template(build_messages(mode, img_path, question),
                                            tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[load_image(img_path)], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
            resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"index": i, "id": r["id"], "image": r["image"], "mode": mode,
                                "answer": r["answer"], "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if n_ok % 40 == 0:
                print(f"[{mode}] {n_ok} done, {(time.time() - t0) / n_ok:.1f}s/sample", flush=True)
    print(f"KIE_RUN_DONE mode={mode} ok={n_ok} skipped={n_skip} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
