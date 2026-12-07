---
title: KIE-HVQA Receipt Demo
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: true
license: apache-2.0
---

# KIE-HVQA 收据版式模型 · 字符级「看不清」演示

Qwen3-VL-2B + LoRA（收据版式合成数据）。模型把答案字符分成三类：清晰、看不清但认得出、认不出（空格占位）——用于对抗 OCR 幻觉（看不清还硬编）。

基准与训练详情见主仓库：KIE-HVQA 审计、49 条标注错误证据、带显著性检验的阶梯对照（Avg 14.4% → 36.7%）。

提示：免费 CPU 档推理约 1~2 分钟。
