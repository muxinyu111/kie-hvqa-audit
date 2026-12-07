"""Step 1 推理冒烟测试：用 Qwen3-VL-2B 把票据图片解析成结构化 JSON。

用法: python infer_test.py <图片路径> [模型目录]
过关标准: 输出的 JSON 字段大体正确（品名/金额/日期），即环境全通。
"""
import os
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = (
    "把这张票据解析成JSON，字段包括：平台、商户名、"
    "商品明细（数组，每项含品名/数量/单价/金额）、合计实付金额、下单时间。"
    "只输出JSON，不要任何解释。"
)


def main() -> None:
    image_path = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/models/qwen3vl-2b")

    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    response = processor.batch_decode(
        output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
    )[0]
    print(response)


if __name__ == "__main__":
    main()
