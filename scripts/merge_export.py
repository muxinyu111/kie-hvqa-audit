"""把第二轮 LoRA 适配器合并进基座，导出完整模型（供 Hugging Face Space / 离线部署使用）。

产出: ~/models/qwen3vl-2b-sftv2-merged/（约 4.4 GB，bf16）——收据版式 SFT 最终检查点（Avg 36.7%）。
用法: python merge_export.py   （服务器上跑，GPU 或 CPU 均可，约 3~5 分钟）
"""
import os

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_DIR = os.path.expanduser("~/models/qwen3vl-2b")
ADAPTER = os.path.expanduser("~/output/kie_sft_v2/v0-20261205-140451/checkpoint-1125")
OUT = os.path.expanduser("~/models/qwen3vl-2b-sftv2-merged")

proc = AutoProcessor.from_pretrained(MODEL_DIR)
base = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0")
merged = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
merged.save_pretrained(OUT)
proc.save_pretrained(OUT)
print("已导出 ->", OUT)
