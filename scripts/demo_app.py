"""KIE-HVQA 收据版式模型的 Gradio 演示（路线 A，跑在服务器上）。

加载 Qwen3-VL-2B + 第二轮收据版式 LoRA（Avg 36.7% 那个），上传图片 + 问一句，
输出官方五字段 JSON 和逐字符上色渲染：绿=清晰，橙=看不清但认出，空格=认不出（占位）。

用法（服务器）: nohup ~/venv/bin/python ~/scripts/demo_app.py > ~/demo_app.log 2>&1 &
"""
import json
import os
import sys

import gradio as gr
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_eval import parse_pred  # 与评测完全相同的容错解析

MODEL_DIR = os.path.expanduser("~/models/qwen3vl-2b")
ADAPTER = os.path.expanduser("~/output/kie_sft_v2/v0-20261205-140451/checkpoint-1125")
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
MAX_PIXELS = 2097152

proc = None  # 启动时在 load_model 里加载


def load_model():
    global proc
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL_DIR)
    base = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return model


model = load_model()


def build_messages(image_path, question, mode):
    content = [{"type": "image", "image": image_path}, {"type": "text", "text": question}]
    if mode == "official":
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    if mode == "strict":
        return [{"role": "system", "content": SYSTEM_PROMPT + STRICT_SUFFIX}, {"role": "user", "content": content}]
    content[1]["text"] = question + PLAIN_SUFFIX
    return [{"role": "user", "content": content}]


def render_final(final, clear_set, nc_set):
    """Final 字符串逐字符上色：绿=清晰，橙=看不清但认出，灰底空格=认不出占位。"""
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
    n_clear = len(clear_set)
    n_nc = len(nc_set)
    pretty = json.dumps({k: fields[k] for k in fields}, ensure_ascii=False, indent=1)
    header = (f'<div style="margin-bottom:8px;">✅ 解析成功 | 清晰字符 <b>{n_clear}</b> | '
              f'看不清但认出 <b style="color:#e67e22;">{n_nc}</b> | '
              f'认不出（空格占位）<b style="color:#c0392b;">{fields["Final OCR"].count(" ")}</b></div>')
    legend = ('<div style="margin-top:8px;color:#555;font-size:13px;">绿 = 清晰 | 橙 = 看不清但认出 | '
              '红底 ␣ = 认不出（Final 里的空格占位，也可能是词间空格）</div>')
    return header + render_final(fields["Final OCR"], clear_set, nc_set) + legend, pretty


def load_examples():
    ex = []
    kie = os.path.expanduser("~/dl/kie_hvqa/data")
    if os.path.exists(os.path.join(kie, "image_000164.png")):
        ex.append([os.path.join(kie, "image_000164.png"),
                   "What is the STAN number on the receipt from The Pancake Parlour?"])
    if os.path.exists(os.path.join(kie, "image_000021.png")):
        ex.append([os.path.join(kie, "image_000021.png"), "What is the time shown at the top of the receipt?"])
    rows = os.path.expanduser("~/data/degen_test_v2/rows.jsonl")
    if os.path.exists(rows):
        with open(rows, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ex.append([r["image"], r["problem"].replace("<image>", "").strip()])
                if len(ex) >= 6:
                    break
    return ex


HEAD = ("## KIE-HVQA 收据版式模型 · 字符级「看不清」演示\n"
        "Qwen3-VL-2B + LoRA（收据版式合成数据，本仓库 Avg 36.7%）。"
        "模型按要求把答案字符分成：**清晰**、**看不清但认得出**、**认不出（空格占位）**——这个三分类就是该基准对抗「看不清还硬编」幻觉的核心。")


def main():
    ex = load_examples()
    with gr.Blocks(title="KIE-HVQA Demo") as demo:
        gr.Markdown(HEAD)
        with gr.Row():
            with gr.Column():
                inp_img = gr.Image(type="pil", label="上传文档图片")
                inp_q = gr.Textbox(label="问题（英文，和基准一致的问法）",
                                   value="What is the STAN number on the receipt from The Pancake Parlour?")
                inp_mode = gr.Radio(["official", "strict", "plain"], value="official", label="提示模式")
                btn = gr.Button("读取", variant="primary")
                gr.Examples(examples=ex, inputs=[inp_img, inp_q])
            with gr.Column():
                out_html = gr.HTML(label="模型读取结果（逐字符）")
                out_json = gr.Textbox(label="官方五字段 JSON", lines=12)
        btn.click(predict, inputs=[inp_img, inp_q, inp_mode], outputs=[out_html, out_json])
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=True)


if __name__ == "__main__":
    main()
