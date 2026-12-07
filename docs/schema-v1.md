# 票据解析 Schema v1.1（定稿）

> v1.0 草案由助手起草；**v1.1 经用户审稿修订定稿（2026-12-04）**。
> 修订记录：①order 区拆分单号与双时间字段（解决"串了、冗杂"）②items 新增 prep 制作要求字段（解决"做法不全"）③电话掩码/虚拟号抄写规则+数据集脱敏铁律 ④Q1/Q2/Q4 决议落档 ⑤Q3 未答，按默认方案处理（可否决）。

## 设计总纲：字段按认知难度分三层

分层直接决定评测基准出题和蒸馏实验分析——L1/L2/L3 各自的准确率是三条独立故事线。

| 层 | 名称 | 考什么 | 例子 |
|---|---|---|---|
| L1 | 抄写层 | 看清并抄对 | 平台、商户名、电话、时间、单号 |
| L2 | 结构层 | 版面理解 | 商品明细数组、prep/extras、费用列表 |
| L3 | 推理层 | 计算/校验 | 明细加总=实付？优惠差额？paid_check |

## JSON Schema（v1.1）

```json
{
  "meta": {
    "ticket_type": "外卖小票 | 自提单 | 堂食清单",
    "platform": "开放文本（抄票面原文，如'淘宝闪购外卖'）",
    "order_mode": "外卖配送 | 到店自提 | 堂食"
  },
  "merchant": {
    "name": "商户名",
    "phone": "原样抄写；支持虚拟号'主号_分机'与'****'掩码格式"
  },
  "order": {
    "order_id": "电商订单号（'订单号'字样后），无则 null",
    "bill_no": "账单号（'账单号'字样后），无则 null",
    "pickup_no": "取餐号/尾号（大字号醒目数字），无则 null",
    "order_time": "下单/开单时间，ISO 格式，无则 null",
    "fulfill_time": "送达/自提/送餐时间，ISO 格式，无则 null",
    "remark": "备注栏全文，无则 null"
  },
  "items": [
    {
      "name": "品名",
      "spec": "规格（大杯/中份等），无则 null",
      "prep": ["少冰", "全糖", "微辣"],
      "qty": 1,
      "unit_price": 22.0,
      "amount": 22.0,
      "ambiguous": false,
      "extras": [
        {"name": "脆啵啵", "qty": 1, "amount": 2.0}
      ]
    }
  ],
  "fees": [
    {"name": "餐盒费", "amount": 1.0},
    {"name": "配送费", "amount": 0.0}
  ],
  "payment": {
    "original_total": 25.0,
    "discount_total": 12.0,
    "paid_total": 13.0,
    "paid_check": true
  },
  "quality": {
    "occlusion_level": 0,
    "occluded_fields": []
  }
}
```

## 决议记录（含你的审稿决策）

**D1 金额用数字**（维持）：L3 计算校验需要算术；输出恒为 number，禁止字符串。

**D2 缺失字段输出 null**（维持）：结构恒定，杜绝"偷懒跳字段"。

**D3 时间 ISO 格式**（维持）：`YYYY-MM-DD HH:MM:SS`。

**D8（v1.1 新增，你的决策）订单区三分 + 双时间**：
`order_id`/`bill_no`/`pickup_no` 各有明确锚定词；`order_time`=下单/开单，`fulfill_time`=送达/自提/送餐。票面哪个时间都没有时两者皆 null——宁可 null 不许猜。

**D9（v1.1 新增，你的决策）items[].prep 数组**：
制作要求（少冰/全糖/微辣/不要香菜）独立于 `spec`（大杯/中份）和 `extras`（加料收費项）。prep 免费故不进金额计算，extras 收费必须计入。

**D10（v1.1 新增，你的决策）Q1 歧义规则**：
数量/单价/金额混排分不清时，输出最可能的一组并在该 item 上标 `"ambiguous": true`，不许留空。

**D11（v1.1 新增，你的决策）Q2 平台开放文本**：
抄票面原文（"淘宝闪购外卖"就抄"淘宝闪购外卖"，不许归一成"淘宝"）。评测时做归一化映射，映射表属于评测脚本不属于 schema。

**D12（v1.1 新增，你的决策）Q4 遮挡分档量化**：
`occlusion_level`：0=无遮挡；1=遮挡 1~2 个字段；2=遮挡 ≥3 个字段或整块区域不可见。被遮字段名列入 `occluded_fields`，其值输出 null（不算错）。

**Q3（默认方案，可否决）**：不加独立 `arithmetic_anomaly` 字段；算术校验语义统一由 `payment.paid_check` 承担（明细+fees 加总 == paid_total）。

**D13 隐私铁律**：`merchant.phone` 及一切联系方式在**开源数据集中必须为 faker 合成值**；真实票进训练集前电话/姓名/地址脱敏。schema 定义"怎么抽"，脱敏规则定义"怎么存"，两者分离。

## 开放问题（已全部决议）

- Q1 歧义 → D10 ✅ | Q2 平台 → D11 ✅ | Q3 → 默认并入 paid_check（可否决） | Q4 → D12 ✅
