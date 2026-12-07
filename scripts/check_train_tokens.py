"""抽查训练样本的 token 长度，确认没有被 --max_length 截断（截掉的会是 system 提示词或答案的后半截）。

按处理器实际分词的结果统计，和训练时的分词方式一致。
用法: python check_train_tokens.py <train.jsonl> <模型目录> [抽查条数=300] [max_length=1280]
"""
import json
import os
import random
import sys

from PIL import Image
from transformers import AutoProcessor

path, model_dir = sys.argv[1], os.path.expanduser(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
proc = AutoProcessor.from_pretrained(model_dir)
pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
random.Random(0).shuffle(rows)
lens, imgs = [], []
for r in rows[:n]:
    img = Image.open(r["images"][0]).convert("RGB")
    # 训练数据里图片位置用 <image> 标记；HF 的聊天模板只认结构化的 {"type": "image"}，直接传字符串图片不会进输入
    msgs = [{"role": m["role"], "content": [{"type": "image"}, {"type": "text", "text": m["content"].replace("<image>", "")}]}
            if "<image>" in m["content"] else m for m in r["messages"]]
    ids = proc(text=[proc.apply_chat_template(msgs, tokenize=False)], images=[img],
               return_tensors="pt")["input_ids"][0]
    lens.append(len(ids))
    imgs.append(int((ids == pad_id).sum()))
lens.sort()
if max(imgs) == 0:
    sys.exit(f"检查脚本有问题：图片没有进入输入（image_pad 的 id={pad_id}）")
print(f"共 {len(rows)} 条，抽查 {len(lens)} 条 | 总长度 最小 {lens[0]} / 中位 {lens[len(lens) // 2]} / 最大 {lens[-1]} "
      f"| 其中图片 token 最小 {min(imgs)} / 最大 {max(imgs)} | max_length {limit} | "
      f"超限 {sum(x > limit for x in lens)} 条", flush=True)
