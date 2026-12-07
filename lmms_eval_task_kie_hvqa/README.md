# lmms-eval 任务包：KIE-HVQA（容错计分 + 干净子集开关）

把 [KIE-HVQA](https://huggingface.co/datasets/bytedance-research/KIE-HVQA)（NeurIPS 2025，OCR 幻觉基准）接入 [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)，并修复官方评测的三个问题：`eval.py` 遇到非严格输出直接抛异常、标准答案里有 49 条已核实的错误、指标对空串标准答案恒记 0 分（满分上限 77.3%）。

## 目录

```
kie_hvqa.yaml          任务配置（数据直链、指标、提示变体）
utils.py               容错解析、官方计分、干净子集过滤、提示词变体
excluded_ids.json      49 条已核实坏样本清单（含逐条原因，"_说明"开头的是元数据）
selftest.py            无 GPU 自测（解析分级 / 计分 / 过滤 / 满分上限 / 提示变体）
```

## 用法

```bash
pip install lmms-eval                                    # 建议装在独立 venv
cp -r lmms_eval_task_kie_hvqa <lmms-eval仓库>/lmms_eval/tasks/kie_hvqa
python lmms_eval_task_kie_hvqa/selftest.py               # 先自测（不需要 GPU）

python -m lmms_eval --tasks kie_hvqa \
  --model qwen2_vl --model_args pretrained=Qwen/Qwen3-VL-2B-Instruct \
  --batch_size 1 --output_path results/
```

提示词变体（复现"格式占分"的阶梯）：

```bash
# 官方提示词（默认）
python -m lmms_eval --tasks kie_hvqa --model qwen2_vl \
  --model_args pretrained=Qwen/Qwen3-VL-2B-Instruct \
  --lmms_eval_specific_kwargs prompt=official
# 加一句"只输出 JSON"
python -m lmms_eval --tasks kie_hvqa ... --lmms_eval_specific_kwargs prompt=strict
```

## 指标说明

| 指标 | 含义 |
|---|---|
| `kie_avg_char_acc` | 官方口径：清晰 / 不清晰 / 最终结果三个字段字符准确率的平均，解析失败的输出按 0 分计。**425 条全量** |
| `kie_final_char_acc` | 最终结果字段的字符准确率 |
| `kie_similarity` | 三个字段的归一化编辑距离相似度平均 |
| `kie_json_ok` | 输出无回退即可解析的比例（"格式税"） |
| `*_clean` | 同名指标的干净子集版（49 条已核实坏样本返回 None，聚合时跳过，得到 376 条） |

## 验证记录（2026-12-05）

- `selftest.py` 本地与服务器双端通过（解析分级、计分边界、排除过滤、77.3% 满分上限复现、提示词变体）。
- 端到端：lmms-eval（qwen3_vl 模型类，Qwen3-VL-2B-Instruct，`--limit 30`）跑通，7 个指标正常产出；逐样本分数与本仓库独立计分管线 `kie_eval.py` **逐条完全一致**（29 条可评，1 条坏标准答案正确跳过）。
- 顺带观察：lmms-eval 的提示在 user 回合（非官方 system 角色），基座模型输出 JSON 的比例反而更高——详见主仓库 `results/kie-轻量基线.md` 2.1 节的格式阶梯。

## 与官方评测的差异

1. 数据不经过官方 `eval.py`（它对非严格输出直接抛异常，且 `<answer>` 标签截取与发布的 jsonl 不匹配）；数据从官方仓库 jsonl 直链加载，图片按 `data/<basename>` 惰性拉取（jsonl 里的 `./images/` 路径在官方仓库里不存在）。
2. 标准答案不合法的 3 条（card_1_14、wild_129、wild_232）不参与任何指标（返回 None），官方脚本会直接崩。
3. 官方推理脚本把指令放在 system 角色；lmms-eval 的任务提示在 user 回合内。我们在 Qwen3-VL-2B 上对比过两种方式，差异在噪声范围内，但严格复现请用官方 `infer_qwen.py`（本仓库 `scripts/kie_run.py`）。
4. 首次运行会从官方仓库拉取约 550 MB 图片，之后走 HF 缓存。

## 已知基准问题（为什么需要干净子集）

49 条样本的完整清单和逐条原因在 `excluded_ids.json`，证据图在主仓库 `results/kie/preview/`（card_2 系列）和 `results/kie/audit/`（wild）。要点：card_2 系列 21 条里 16 条答案与图像不符（答案取自相邻字段）；wild 里有标签片段当答案、一张带水印的图库照片、一个指向不存在行的价格问题；18 条三栏自相矛盾；3 条标准答案不是合法 JSON。

我们复测的关键数字（Qwen3-VL-2B/4B，六种设置）：见主仓库 `results/kie-轻量基线.md`。在干净子集上，各方法名次与全量一致。
