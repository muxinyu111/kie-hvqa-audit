# 偏好对构造统计 (pairs_stats)

## 预注册判分函数 (采样前锁死)

```
score = 0.5*Final + 0.25*Clr + 0.25*Nc + 0.1*Bonus
Final/Clr/Nc = kie_eval.score() 字符准确率: 去空格按位置 zip 比对, 空 GT 记 0 (官方口径)
Bonus = 2 * (GT 不够清晰字符被标进预测 Nc 列表的比例) = 2 * '标为不清晰'/#GT不够清晰
解析 = kie_eval.parse_pred (容错 JSON), 解析失败按三字段全空计分
chosen = 解析成功且含非空字段中 score 最高; rejected = 其余中 score 最低且文本不同
拒识诊断: good = chosen 标为不清晰更多或误报更少且另一项不劣; bad = 反向
RFT 子集 = chosen Final==1.0; KTO label = 该输出 Final==1.0 (按 prompt+输出去重)
```

## 评测功效预注册 (与 docs/对齐训练-预注册.md 一致)

- 主指标 = 不够清晰字符的查准率与查全率; 基线 SFT v2 真基准查准 10.8%
- 实测合成留出 300 条的不够清晰字符实例 = 221 < 240, 预注册规则触发:
  单 split 不做显著性检验, 一切显著性结论基于合并评测池
- 合并评测池 = 合成留出 300 + KIE-HVQA 425 = 725 条 (388 个不够清晰字符实例)
- 检验方法: 配对自助法 4000 次重采样, 种子 0, 95% CI 完全不跨 0 才判定有差异
  (Avg 用 scripts/kie_bootstrap.py; 查准率用 scripts/alignment/bootstrap_compare.py)
- 门1: 查准 >=15% 且 Avg >=36% (真基准口径) -> 进 DPO
- 成功判据: 查准率 >=20% 且 Avg 下降 <=1 个点 (合并池配对检验确认)

## 数量

- samples_total: 1500
- samples_with_unclear_gt: 837
- pairs_constructed: 672
- pairs: 672
- rft_subset: 610
- drop_all_unparseable: 11
- drop_identical_8: 817
- drop_no_refusal_diff: 0

## 分差分布 (chosen - rejected, 按构对前统计)

- gap_min: 0.0
- gap_p25: 0.1
- gap_median: 0.3333
- gap_p75: 0.5368
- gap_max: 1.2
- pairs_gap_lt_0.05: 122

## 拒识信号诊断 (预注册)

- 拒识信号 good 对: 434 (64.6%)  <- 过低则需 --require-refusal-diff 筛对
- 拒识信号 bad 对 (方向反转): 46 (6.8%)  <- 过高说明对齐信号方向反转
- rejected 不可解析占比: 0 (0.0%)

## KTO

- positive (Final==1.0): 2172
- negative: 565
