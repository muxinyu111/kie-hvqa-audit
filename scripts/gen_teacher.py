"""Step5 Phase A（transformers 版，12G 卡友好）：4B 老师给遮挡票打标。

vllm 在 12G 卡上装 4B bf16 会 OOM（视觉编码器 warmup 差 ~0.8G），
故用 transformers 直推：慢 3 倍但显存确定放得下（权重 8.5G + 小激活）。
用法: python gen_teacher.py [样本数，默认200]
输出: ~/data/distill_occ/teacher_out.jsonl（逐行落盘，崩溃可续）
"""
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = os.path.expanduser("~/models/qwen3vl-4b")
DATA = os.path.expanduser("~/data/distill_occ")
OUT = os.path.join(DATA, "teacher_out.jsonl")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    samples = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"), encoding="utf-8")][:n]
    with open(OUT, "w", encoding="utf-8") as f:
        for i, s in enumerate(samples):
            text = s["messages"][0]["content"].replace("<image>", "")
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": s["images"][0]},
                {"type": "text", "text": text}]}]
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[prompt], images=[Image.open(s["images"][0]).convert("RGB")],
                          return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            f.write(json.dumps({"index": i, "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(samples)} done", flush=True)
    print(f"teacher labeled {min(n, len(samples))} samples -> {OUT}")


if __name__ == "__main__":
    main()
