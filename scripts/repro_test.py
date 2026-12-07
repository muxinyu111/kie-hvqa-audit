"""Step2 复现测试：用训好的 LoRA 适配器回喂训练样本，验证格式对齐。

过关标准：JSON 可解析率 100%，关键字段（paid_total/platform/明细条数）与 GT 一致。
用法: python repro_test.py <adapter_dir> [样本数，默认3]
"""
import json
import os
import sys

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = os.path.expanduser("~/models/qwen3vl-2b")
DATA = os.path.expanduser("~/data/synthetic")


def parse_json_loose(s: str):
    """容错解析：剥掉 ```json 围栏后解析。"""
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    return json.loads(s.strip())


def main():
    adapter = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    base = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()

    samples = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"), encoding="utf-8")][:n]
    ok_fmt = ok_paid = ok_platform = ok_items = 0
    for i, s in enumerate(samples):
        img_path, gt = s["images"][0], json.loads(s["messages"][1]["content"])
        prompt = s["messages"][0]["content"].replace("<image>", "")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": prompt},
        ]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[Image.open(img_path).convert("RGB")],
                      return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=768, do_sample=False)
        resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        print(f"===== sample {i} =====")
        print(resp[:500])
        try:
            pred, fmt = parse_json_loose(resp), True
        except Exception:
            pred, fmt = {}, False
        ok_fmt += fmt
        ok_paid += (pred.get("payment", {}).get("paid_total") == gt["payment"]["paid_total"])
        ok_platform += (pred.get("meta", {}).get("platform") == gt["meta"]["platform"])
        ok_items += (len(pred.get("items", [])) == len(gt["items"]))
    print(f"\n===== 结果: 格式正确 {ok_fmt}/{n} | paid_total一致 {ok_paid}/{n} | "
          f"platform一致 {ok_platform}/{n} | 明细条数一致 {ok_items}/{n}")


if __name__ == "__main__":
    main()
