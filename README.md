# 多模态文档信息抽取：OCR 幻觉基准审计 + 中文票据解析（Qwen3-VL LoRA，单卡 12G 可跑）

> 一个人、一张 RTX 3080 Ti（12G）完成全部实验。两个子项目，共用的技术是 Qwen3-VL-2B/4B + LoRA 微调 + 程序合成带真值的数据 + 自建评测脚本。
> 子项目一（KIE-HVQA 审计与再评测）是重点；子项目三（对齐训练修复拒识）是它的延伸；子项目二（中文票据解析）是最初的练习。
> 仓库里的每个数字都能用 `scripts/` 从原始输出复算。没做成的、负面结果，照实写。

## 子项目一：KIE-HVQA 审计与再评测

[KIE-HVQA](https://huggingface.co/datasets/bytedance-research/KIE-HVQA) 是 NeurIPS 2025 的 OCR 幻觉基准（字节跳动，arXiv 2506.20168，CC BY 4.0）：给一张部分字符被模糊或遮挡的文档图，要求模型把"看得清的字符"和"看不清但认得出的字符"分开输出，认不出的不输出，用来测模型会不会"看不清还硬编"。

详细报告：[`results/kie-轻量基线.md`](results/kie-轻量基线.md)（基线与阶梯）、[`results/kie-hvqa-基线.md`](results/kie-hvqa-基线.md)（基座模型三种提示）、[`docs/kie-hvqa-调研.md`](docs/kie-hvqa-调研.md)（审计证据）。

### 1. 审计出 9 类问题，每条都有证据

- **答案和图上画的不一致**。card_2 系列 21 条样本里有 13 条：问 CLASS，答案是 C / B / A，图上 CLASS 栏画的是日期，答案其实是 LN 一栏的值；问 RSTR，答案是 Glasses / None，其实是 END 一栏的值。13 条逐张看图核对过（`results/kie/preview/card2_sheet.jpg`）。
- **答案是标签或表头片段**。wild_158 问 STAN number，图上是 `S AN: 030683`，答案是标签 `S AN:`，模型答出号码反而算错。
- **18 条三栏自相矛盾**：最终结果里的字符数 ≠ 清晰数 + 不清晰数。
- **官方字符准确率满分只有 77.3%**：2/3 的样本"不够清晰"栏是空串，官方公式对空串恒记 0 分。
- **认对了的"认不出"字符也算错**：card_3_2 图上是 Indonesia，模型读出 Indonesian，按位置比对得 0 分。wild 可疑样本的核对里，这一类约占三成。
- 另有 3 条标准答案不是合法 JSON、缺 1 张图、官方评测脚本没有容错等。

wild 子集筛出的 55 条、card/ocrbench 筛出的 21 条可疑样本已全部逐条看图核对（`results/kie/audit/`）：新确认 17 条标注错误（card_2 系列共 16 条错位；wild_238 问的商品行图上根本不存在；wild_237 是一张带水印的图库照片；ocrbench_884 问 Protein，GT 取的是 sugars 行），12 条疑似未剔除，其余为占位错位或模型自身读错。

剔除清单 **v2 共 49 条**已核实的坏样本（占 425 条的 11.5%），剔除后"干净子集"剩 376 条（清单 `results/kie/excluded_ids.json`）。各家分数上涨 1.1～4.5 个点，名次不变；报告主表用 v1 口径（393 条），v2 对照见 `results/kie/clean_subset_v2.md`。

### 2. 把"格式 / 识字 / 拒识"拆开评

同一个基座 Qwen3-VL-2B，每级只多一个因素。指标是官方字符准确率 Avg（清晰 / 不清晰 / 最终结果三项平均）：

| 做法 | 要不要训练 | Avg（425 条） | Avg（干净子集 376 条） |
|---|---|---|---|
| 官方提示词（论文口径） | — | 14.4% | 15.5% |
| 加一句"只输出 JSON" | 否 | 22.0% | 23.5% |
| few-shot（两个合成例子） | 否 | 32.2% | 34.5% |
| 不限格式读取，原样套进官方格式 | 否 | 32.1% | 33.7% |
| 上面的基础上做多次读取一致性拒识 | 否 | 32.5% | 34.0% |
| 合成数据 SFT（字段词图版式，约 2 小时） | 是 | 31.3% | 33.5% |
| **合成数据 SFT（收据版式，同配方同量）** | **是** | **36.7%** | **39.3%** |

![阶梯对照](results/kie/ladder_kie.png)

官方口径下基座模型的低分，绝大部分来自**输出格式**和**任务框架**，不是读不出字。只加一句格式要求涨 7.6 个点；换成"先自由读、再套格式"或者给两个例子，再涨 10 个点，完全不用训练。

**版式决定迁移**（自助法配对检验，`results/kie/bootstrap_v2.md`）：词图版式 SFT 与免训练做法分不出高下（−0.8 个点）；把合成版式换成收据版式（同配方、同数据量、同模型），**+5.4 个点 [+3.1, +7.8]，显著超过所有 2B 免训练做法**，涨的集中在 wild 收据子集（25.6% → 35.2%），与 4B 基座的最好免训练水平打平。

### 3. 几个基线，带显著性检验

- **合成数据 SFT**（`gen_degraded_kv.py` / `gen_receipt_style.py` + `run_kie_sft.sh`）：不用闭源模型数据，不用强化学习。程序生成带字符级退化标签的文档图，单卡 12G 约 2 小时。**版式决定迁移**：字段词图版式在自己分布内 6.8%→69.9% 但到真实基准只迁过格式（Avg 31.3%，与免训练做法打平）；换成收据版式后 36.7%，拒识查准 10.8%（历史最高），"官方格式下读字更差"的现象基本消失。
- **few-shot**（`kie_run_fewshot.py`）：两个合成例子就让解析失败从 120 条降到 6 条、Avg 到 32.2%。但它学会了格式，没学会拒识：标注为不够清晰的 167 个字符，一个都没标出来。
- **免训练的"多次读取一致性"**（`kie_multi_read.py` + `kie_consistency.py`）：让模型对同一张图读 9 次，把每次读取对齐，不稳的字符标成"看不清"。**不成立，2B 和 4B 都一样**：标注为不够清晰的字符里，56%（2B）和 62%（4B）被模型每次都读成同一个字符，按稳定性标出来的字符查准率只有 1%～8%。原因是人的视觉判断和模型的把握程度不是一回事，模型可以靠上下文把被遮挡的字符认对，而且认得很自信。

## 子项目三：对齐训练修复拒识行为（可验证奖励，RFT/DPO/KTO 阶梯）

审计发现"看不清还硬编"之后的问题：**对齐训练能不能修它、哪种奖励形式有效**。预注册判分与判据（[`docs/对齐训练-预注册.md`](docs/对齐训练-预注册.md)）在采样前锁死；完整结果与根因分析见 [`docs/对齐训练报告.md`](docs/对齐训练报告.md)。

- **做法**：复用子项目一的评测栈作程序化奖励（判分与 `kie_eval.py` 逐字同构），SFT v2 在 1500 条收据版式样本上每条采 8 个输出，按预注册公式构出 672 个偏好对，RFT → DPO（+3 消融 +1 探索臂）→ KTO 全阶梯，起点与参考模型均为冻结的 SFT v2。
- **主结果**（真基准，725 条合并池配对自助 4000 次做显著性）：拒识**查全**率随训练剂量可靠上涨（16.2% → 26.9% → 35.3%），Avg 全程不降（2ep 配置显著 +1.5）；但**查准率（主指标，基线 10.2%）没有配置达到 ≥20% 的成功判据**，且随剂量显著下滑（池查准 −7.6 ~ −13.9）。
- **根因（本轮的核心结论）**：奖励方向决定行为改变方向。判分函数的拒识加成只含查全项，而自采样闭环（RFT 的 Final==1.0 筛选、chosen/rejected 构对）天然不产生"惩罚误报"的梯度——beta、筛对、换训练目标（KTO）都救不回来。**要修查准需要反误报奖励项或外部示范者**，这也是对论文 GPT-4o 蒸馏路线优势的机制层解释。
- 复现链：`scripts/alignment/`（采样→判分构对→训练→固定评测轮→显著性）；数据在 `data/alignment/`（672 偏好对 + RFT/KTO 集）；逐样本结果在 `results/alignment/`。

## 子项目二：中文票据解析流水线

把外卖小票、自提单解析成结构化 JSON。schema 三层：L1 抄写（原样取字段）、L2 结构（条目归属、做法配料）、L3 计算（合计核对）。设计决策见 [`docs/schema-v1.md`](docs/schema-v1.md)。

| 模型 | 合成干净票（20 条） | 合成遮挡票（20 条） | 真实票据（12 条） |
|---|---|---|---|
| 原版 Qwen3-VL-2B | 96.7 / 45.0 / 50.0 | 68.3 / 41.2 / 52.5 | 38.0 / 22.9 / 31.3 |
| LoRA SFT（合成干净票 2500 条） | 100 / 100 / 100 | 80.0 / 100 / 100 | 46.3 / 27.1 / 20.8 |
| LoRA SFT（干净 2500 + 遮挡 600） | 100 / 100 / 100 | 99.4 / 100 / 100 | 48.1 / 25.0 / 27.1 |

三列是 L1 / L2 / L3 的通过率。前两列是同一个生成器产出的留出票，各 20 张。

**如实说明**：合成数据上接近满分，但迁移到真实票据效果差。原因是 12 张真实票据里只有 2 张属于 schema 覆盖的票种，其余是登机牌、电影票、快递单等。真实票据的标准答案由 GLM-4V-Flash 生成后人工清洗，未经独立核对。原计划的 GKD 在策略蒸馏**没有跑通**：4B 老师在遮挡票上的标签，按修正后的质检口径只有 16 / 200 条可用，而 Step5 实际训练时用的是旧口径留下的 7 条，之后没有重训。

## 目录结构

```
多模态项目/
├── README.md
├── requirements.txt
├── 多模态OPD项目-主线路线图.md          ← 最初的十周路线图，部分计划已调整
├── docs/
│   ├── kie-hvqa-调研.md                 ← KIE-HVQA 审计：9 类问题 + 证据 + 数据集取舍
│   ├── 对齐训练-预注册.md               ← 对齐训练：判分/判据/显著性规则（采样前锁死+偏离记录）
│   ├── 对齐训练报告.md                  ← 对齐训练主结果、根因分析、与 GRPO 路线对照
│   ├── schema-v1.md                     ← 票据 schema v1.1（决策 D1~D13）
│   └── step3-4-详解与时间账.md
├── scripts/
│   │  KIE-HVQA
│   ├── kie_run.py                       ← 推理：官方 / strict / plain 三种提示
│   ├── kie_eval.py                      ← 容错解析 + 分层计分
│   ├── kie_summary.py / kie_subset.py   ← 汇总成表 / 全量与干净子集对照
│   ├── kie_bootstrap.py                 ← 置信区间和配对显著性检验
│   ├── gen_degraded_kv.py               ← 带字符级退化标签的合成词图生成器
│   ├── run_kie_sft.sh                   ← LoRA 训练 + 六项评测
│   ├── kie_multi_read.py                ← 多次读取
│   ├── kie_consistency.py               ← 按字符稳定度分档
│   ├── kie_run_fewshot.py               ← few-shot 对照
│   ├── run_kie_curve.sh / run_consistency.sh / run_night_queue.sh
│   ├── check_train_tokens.py            ← 检查样本有没有被 max_length 截断
│   ├── kie_status.sh                    ← 查看长任务进度
│   └── plot_kie_loss.py / plot_kie_ladder.py / plot_kie_curve.py / make_contact_sheet.py
│   │  对齐训练（子项目三）
│   ├── alignment/build_pairs.py         ← 采样 + 预注册判分 + 偏好对构造（--fp-penalty 为修正轮）
│   ├── alignment/make_requests.py       ← 训练集抽样生成采样请求（种子 2026）
│   ├── alignment/train_rft.sh / train_dpo.sh / train_kto.sh
│   ├── alignment/run_eval_round.sh      ← 固定评测轮：合成300 + 真基准425 × 三提示
│   ├── alignment/kie_per_sample.py      ← 评测输出 → 逐样本指标（对接显著性）
│   └── alignment/bootstrap_compare.py   ← 查准率配对自助显著性（协议同 kie_bootstrap.py）
│   │  票据解析
│   ├── gen_synthetic.py                 ← 合成票据（图片 + 真值同步产出）
│   ├── train_step2.sh / run_step3.sh    ← 训练命令（先试跑再正式）
│   ├── eval_v0.py / run_occl_evals.sh   ← 字段级评测 + 遮挡评测
│   ├── gen_teacher.py / qc_distill.py   ← 4B 老师标注 + 质检
│   └── label_real.py / clean_real_labels.py / build_real_eval.py / run_real_eval.sh
├── artifacts/kie_sft_v1_checkpoint-1125/ ← 训练出来的 LoRA 权重（70 MB，不进 git）
├── data/
│   ├── synthetic/                      ← 100 条合成票据
│   ├── degen_train/                    ← KIE-HVQA 用的合成训练集 6000 张（种子 11）
│   ├── degen_test/                     ← 留出集 500 张（种子 12）
│   ├── degen_fewshot/                  ← few-shot 的两个例子（种子 99）
│   └── alignment/                      ← 偏好对 672 + RFT/KTO 集 + 构对统计（v1 预注册 + v2 修正轮）
└── results/
    ├── kie-轻量基线.md                  ← 主报告：阶梯、SFT、few-shot、一致性
    ├── kie-hvqa-基线.md                 ← 基座 2B/4B 三种提示
    ├── kie/                             ← 原始输出、剔除清单、训练日志、图
    ├── alignment/                       ← 对齐训练逐样本结果（8 个评测轮 + 基线）
    └── step1-baseline.md 等             ← 票据各阶段成绩单
```

## 学习路径

| 阶段 | 看什么 | 学什么 |
|---|---|---|
| 评测 | `scripts/kie_eval.py`、`kie_summary.py` | 官方指标怎么算、空串字段为什么恒记 0、查全查准怎么定义 |
| 显著性 | `scripts/kie_bootstrap.py` | 425 条样本上 1～2 个点的差距是噪声，怎么用自助法判断两种做法有没有区别 |
| 审计 | `docs/kie-hvqa-调研.md` | 怎么用规则粗筛、再用"多个模型读数一致"定位坏样本、最后看图核实 |
| 数据 | `scripts/gen_degraded_kv.py` | 字符级退化怎么做、真值怎么和图片同步保证一致 |
| 训练 | `scripts/run_kie_sft.sh`、`check_train_tokens.py` | ms-swift LoRA 配置、12G 显存下的参数、先试跑再正式 |
| 推理 | `scripts/kie_multi_read.py`、`kie_consistency.py` | 编辑距离对齐、按稳定度分档、默认口径要在看结果前定好 |
| 票据 | `docs/schema-v1.md`、`scripts/gen_synthetic.py` | 三层字段设计、合成数据怎么做遮挡增强 |

## 在线 Demo

模型能对一张文档图做字符级三分类读取（清晰 / 看不清但认出 / 认不出占位），界面上逐字符上色渲染。

![Demo 截图](results/kie/preview/demo_stan_screenshot.png)

*例：STAN 收据（KIE-HVQA），问题问 STAN number——该样本的标准答案其实是标签片段 `S AN:`（审计问题 7），模型按图读出的 `030683` 才是正确答案。*

- **临时**（周卡有效期至 2026-12-11）：`http://117.50.47.244:7860`（UCloud 防火墙需放行 7860），或随进程存活的 gradio.live 分享链接。代码 `scripts/demo_app.py`。
- **永久**（推荐）：魔搭创空间 `modelscope.cn/studios/muxinyu111/kie-hvqa-demo`（免费 CPU，国内直连；权重在 `muxinyu111/qwen3vl-2b-sftv2`）。部署步骤见 `hf_space/部署步骤.md` 与 `scripts/ms_deploy_studio.py`；HF Space 版代码在 `hf_space/`（HF 免费档已不再提供 Gradio 推理空间）。权重较大（4.0 GB）不进本仓库。

## 快速开始（Ubuntu + 12G 显卡）

```bash
# 1. 环境。torch 必须匹配驱动：驱动 550.x = CUDA 12.4，装 cu124 版本
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -i https://repo.huaweicloud.com/repository/pypi/simple ms-swift==4.6.1 modelscope faker pillow matplotlib
pip install "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ \
  -i https://repo.huaweicloud.com/repository/pypi/simple
python -c "import torch; assert torch.cuda.is_available()"      # 必须验证

# 2. 模型和基准（国内用 ModelScope 和 hf-mirror）
modelscope download --model Qwen/Qwen3-VL-2B-Instruct --local_dir ~/models/qwen3vl-2b
git lfs clone https://hf-mirror.com/datasets/bytedance-research/KIE-HVQA ~/dl/kie_hvqa

# 3. 合成数据 → 训练 → 评测（先试跑 5 步，再正式；正式约 3 小时）
python scripts/gen_degraded_kv.py --out ~/data/degen_train --n 6000 --seed 11
python scripts/gen_degraded_kv.py --out ~/data/degen_test  --n 500  --seed 12
bash scripts/run_kie_sft.sh v1 5
nohup bash scripts/run_kie_sft.sh v1 > ~/kie_sft_v1.log 2>&1 &

# 4. 不训练的对照：基座模型三种提示 + 多次读取一致性 + few-shot
python scripts/kie_run.py ~/results_kie/base2b_strict.jsonl none 0 429 strict
bash scripts/run_consistency.sh

# 5. 计分
python scripts/kie_summary.py 结果1.jsonl 结果2.jsonl                         # 汇总成表
python scripts/kie_subset.py results/kie/excluded_ids.json 结果1.jsonl      # 全量 / 干净子集对照
python scripts/kie_bootstrap.py --diff "甲=乙" 甲=结果1.jsonl 乙=结果2.jsonl   # 置信区间和配对检验
```

## 已踩过的坑

1. **SSH 一断，前台任务陪葬**。超过 1 分钟的任务一律 `nohup`，再用 `kie_status.sh` 这种脚本查进度。
2. **取"最后一个检查点"不能按字符串排序**。`checkpoint-1125` 会排在 `checkpoint-300` 前面，要 `sort -V`。
3. **训练日志重定向到文件后 stdout 有缓冲**，中途看不到损失。ms-swift 把记录实时写在输出目录的 `logging.jsonl` 里，读它。
4. **长任务跑着的时候不要改它要调用的脚本**。bash 是边读边执行的，改正在运行的脚本会出乱子。
5. **`pkill -f` 的模式会匹配到自己这条命令**。模式里每个字母都要用 `[x]` 写法，杀进程和启动新进程分开两条命令发。
6. **下载来的数据是不可信的**。单独放目录，脚本放别处，跑 Python 加 `-I`。
7. **torch 版本必须匹配驱动**，装完必跑 `cuda.is_available()`；清华镜像对有些机房只有 64KB/s，换华为云或阿里云。
8. **进度条日志里 grep 出来的"损失"可能是假的**（`\r` 把多行压成一行），要先 `tr "\r" "\n"`。
9. **HF 的聊天模板只认结构化的 `{"type": "image"}`**。直接把带 `<image>` 的字符串交给处理器，图片不会进输入，而且不报错。

## 相关工作

- KIE-HVQA：Zhang et al., *Seeing is Believing? Mitigating OCR Hallucinations in Multimodal Large Language Models*, NeurIPS 2025, arXiv 2506.20168。
- Consensus Entropy（arXiv 2504.11101）：用多个 VLM 之间的不一致程度给 OCR 输出打分，免训练。本仓库的一致性实验是它的单模型版本，结论是负面的。
- *Hallucination-aware evaluation and confidence-guided selective routing for hybrid VLM-OCR*（IJDAR 2026）：主张把识别准确率、视觉依据和弃答分开报。

## 许可

代码可自由使用。KIE-HVQA 的数据和图片版权归原作者，许可 CC BY 4.0；仓库里 `results/kie/preview/` 和 `results/kie/audit/` 下的图片取自该数据集，仅用于说明审计结论。
