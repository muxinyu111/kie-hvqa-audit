"""Hugging Face Space 版演示（路线 B）：从 HF Hub 加载合并后的收据版式模型，CPU 推理。

与服务器版 scripts/demo_app.py 界面和功能一致，区别只有两处：
  1. 模型从 hf_hub 加载（用户上传的合并权重），device 用 cpu/cuda 自动；
  2. 不依赖服务器上的任何本地文件。

部署步骤见本目录 README.md。
"""
import json
import os
import re

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

MODEL_REPO = "<你的HF用户名>/qwen3vl-2b-sftv2"  # 上传权重后改成真实仓库名
MAX_PIXELS = 2097152
TMP = "/tmp/demo_upload.png"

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
STRICT_SUFFIX = "\nRespond with ONLY the JSON object. Do not include any explanation or any text before or after the JSON.\n"
PLAIN_SUFFIX = (" Answer with only the exact text as it appears in the image; put a single space in place of "
                "any character you cannot read, and nothing else.")

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(MODEL_REPO)
model = AutoModelForImageTextToText.from_pretrained(MODEL_REPO, torch_dtype=torch.bfloat16,
                                                    device_map="auto", low_cpu_mem_usage=True)
model.eval()


def build_messages(image_path, question, mode):
    content = [{"type": "image", "image": image_path}, {"type": "text", "text": question}]
    if mode == "official":
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    if mode == "strict":
        return [{"role": "system", "content": SYSTEM_PROMPT + STRICT_SUFFIX}, {"role": "user", "content": content}]
    content[1]["text"] = question + PLAIN_SUFFIX
    return [{"role": "user", "content": content}]


def _lev(a, b):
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


def parse_pred(resp):
    """容错解析（与仓库 scripts/kie_eval.py 同一逻辑）。"""
    txt = resp.strip()
    cands = [txt, re.sub(r"```(?:json)?", "", txt).strip()]
    a, b = cands[-1].find("{"), cands[-1].rfind("}")
    if a != -1 and b > a:
        cands.append(cands[-1][a:b + 1])
    keys = ("clear Char-level OCR", "not clear enough Char-level OCR", "Final OCR")
    for cand in cands:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and all(k in obj for k in keys):
            return {k: (obj[k] if isinstance(obj[k], str) else json.dumps(obj[k], ensure_ascii=False)) for k in keys}
    fields, found = {}, 0
    for k in keys:
        m = re.search(r'[\'"]' + re.escape(k) + r'[\'"]\s*:\s*(?:"([^"]*)"|\'([^\']*)\')', txt)
        if m:
            fields[k] = m.group(1) if m.group(1) is not None else m.group(2)
            found += 1
    if found:
        return {k: fields.get(k, "") for k in keys}, True
    return {k: "" for k in keys}, False


def render_final(final, clear_set, nc_set):
    out = []
    for c in final:
        if c == " ":
            out.append('<span style="background:#ffe0e0;color:#c0392b;padding:0 3px;border-radius:3px;">␣</span>')
        elif c in clear_set:
            out.append(f'<span style="color:#1e8e3e;font-weight:bold;">{c}</span>')
        elif c in nc_set:
            out.append(f'<span style="color:#e67e22;font-weight:bold;">{c}</span>')
        else:
            out.append(f'<span style="color:#888;">{c}</span>')
    return ('<div style="font-family:monospace;font-size:20px;line-height:1.9;background:#fafafa;'
            'padding:12px;border-radius:8px;border:1px solid #ddd;">' + "".join(out) + "</div>")


def predict(image, question, mode):
    if image is None or not question.strip():
        return "请上传图片并输入问题", ""
    img = image.convert("RGB")
    w, h = img.size
    if w * h > MAX_PIXELS:
        s = (MAX_PIXELS / (w * h)) ** 0.5
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))))
    img.save(TMP)
    text = proc.apply_chat_template(build_messages(TMP, question.strip(), mode),
                                    tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    resp = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    fields, how = parse_pred(resp)
    if how == "失败":
        return f"模型输出不是可解析的 JSON（这类输出在基准上计 0 分）：\n\n{resp}", ""
    clear_set = set(fields["clear Char-level OCR"].replace(" ", ""))
    nc_set = set(fields["not clear enough Char-level OCR"].replace(" ", ""))
    pretty = json.dumps(fields, ensure_ascii=False, indent=1)
    header = (f'<div style="margin-bottom:8px;">✅ 解析成功 | 清晰字符 <b>{len(clear_set)}</b> | '
              f'看不清但认出 <b style="color:#e67e22;">{len(nc_set)}</b> | '
              f'认不出（空格占位）<b style="color:#c0392b;">{fields["Final OCR"].count(" ")}</b></div>')
    legend = ('<div style="margin-top:8px;color:#555;font-size:13px;">绿 = 清晰 | 橙 = 看不清但认出 | '
              '红底 ␣ = 认不出占位（Final 里的空格也可能是词间空格）</div>')
    return header + render_final(fields["Final OCR"], clear_set, nc_set) + legend, pretty


HEAD = ("## KIE-HVQA 收据版式模型 · 字符级「看不清」演示\n"
        "Qwen3-VL-2B + LoRA（收据版式合成数据，KIE-HVQA Avg 36.7%，与 4B 基座最好水平打平）。"
        "免费 CPU 档推理较慢（约 1~2 分钟），请耐心等待。")
EXAMPLES = [
    ["https://huggingface.co/datasets/bytedance-research/KIE-HVQA/resolve/main/data/image_000164.png",
     "What is the STAN number on the receipt from The Pancake Parlour?"],
    ["https://huggingface.co/datasets/bytedance-research/KIE-HVQA/resolve/main/data/image_000021.png",
     "What is the time shown at the top of the receipt?"],
]


def main():
    with gr.Blocks(title="KIE-HVQA Demo") as demo:
        gr.Markdown(HEAD)
        with gr.Row():
            with gr.Column():
                inp_img = gr.Image(type="pil", label="上传文档图片")
                inp_q = gr.Textbox(label="问题（英文，和基准一致的问法）",
                                   value="What is the STAN number on the receipt from The Pancake Parlour?")
                inp_mode = gr.Radio(["official", "strict", "plain"], value="official", label="提示模式")
                btn = gr.Button("读取", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=[inp_img, inp_q])
            with gr.Column():
                out_html = gr.HTML(label="模型读取结果（逐字符）")
                out_json = gr.Textbox(label="官方五字段 JSON", lines=12)
        btn.click(predict, inputs=[inp_img, inp_q, inp_mode], outputs=[out_html, out_json])
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
