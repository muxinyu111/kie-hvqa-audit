"""对 KIE-HVQA 每条样本读取多次，保存每次读到的字符串，供 kie_consistency.py 判断每个字符稳不稳。

读取方式沿用 plain 提示（不限格式，读不出的字符用空格占位）。每条样本读 1 + N_SAMPLES + len(SCALES) 次：
  greedy  原图，贪心解码
  sample  原图，带温度采样 N_SAMPLES 次
  greedy  缩小到 SCALES 里的各个比例，贪心解码
只做推理、保存原文，计分在 kie_eval.py。

用法: python kie_multi_read.py <输出jsonl> [模型目录] [起始] [结束] [数据集jsonl]
      环境变量 KIE_CPU_TEST=1 时在 CPU 上用 float32 跑，只用于冒烟测试。输出是追加写入的。
"""
import json
import os
import sys
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kie_run import DATA, MAX_PIXELS, PLAIN_SUFFIX, load_image  # noqa: E402

N_SAMPLES = 5
SCALES = (0.7, 0.5, 0.35)
MAX_NEW_TOKENS = 64


def generate(model, proc, img, text, n=1, sample=False):
    """同一张图、同一段提示，一次生成 n 个结果。采样时 n 个结果各不相同。"""
    inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
    # 同一张图复制 n 份。图片的 patch 在第 0 维上按图连续排列，要整块复制（repeat），
    # 不能逐行交错复制（repeat_interleave），否则每份图拿到的 patch 是错的
    inputs = {k: (v.repeat(n, *(1,) * (v.ndim - 1)) if isinstance(v, torch.Tensor) else v)
              for k, v in inputs.items()}
    kw = {"max_new_tokens": MAX_NEW_TOKENS}
    if sample:
        kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    with torch.inference_mode():
        out = model.generate(**inputs, **kw)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def scaled(img, s):
    r = s ** 0.5
    return img.resize((max(32, int(img.width * r)), max(32, int(img.height * r))), Image.LANCZOS)


def main():
    out_path = sys.argv[1]
    model_dir = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else os.path.expanduser("~/models/qwen3vl-2b")
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    dataset = os.path.expanduser(sys.argv[5]) if len(sys.argv) > 5 else os.path.join(DATA, "kie_hocr.jsonl")
    cpu_test = os.environ.get("KIE_CPU_TEST") == "1"

    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.float32 if cpu_test else torch.bfloat16,
        device_map="cpu" if cpu_test else "cuda:0")
    model.eval()

    rows = [json.loads(l) for l in open(dataset, encoding="utf-8")]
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
            text = proc.apply_chat_template([{"role": "user", "content": [
                {"type": "image", "image": img_path}, {"type": "text", "text": question + PLAIN_SUFFIX}]}],
                tokenize=False, add_generation_prompt=True)
            img = load_image(img_path)
            torch.manual_seed(1000 + i)  # 每条样本的采样结果可复现
            reads = [{"kind": "greedy", "scale": 1.0, "text": t} for t in generate(model, proc, img, text)]
            try:
                samples = generate(model, proc, img, text, N_SAMPLES, sample=True)
            except torch.cuda.OutOfMemoryError:  # 5 份一起放不下就一份一份来
                torch.cuda.empty_cache()
                print(f"[{i}] batch OOM, fall back to one-by-one sampling", flush=True)
                samples = [generate(model, proc, img, text, sample=True)[0] for _ in range(N_SAMPLES)]
            reads += [{"kind": "sample", "scale": 1.0, "text": t} for t in samples]
            for s in SCALES:
                reads.append({"kind": "greedy", "scale": s, "text": generate(model, proc, scaled(img, s), text)[0]})
            f.write(json.dumps({"index": i, "id": r["id"], "image": r["image"], "answer": r["answer"],
                                "reads": reads}, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if n_ok % 25 == 0:
                print(f"{n_ok} done, {(time.time() - t0) / n_ok:.1f}s/sample", flush=True)
    print(f"KIE_MULTI_READ_DONE ok={n_ok} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
