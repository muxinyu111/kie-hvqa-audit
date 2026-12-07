"""合成票据生成器：图片 + ground truth JSON 同步产出（零标注成本）。

按 docs/schema-v1.md 定稿格式生成三种版式（外卖小票/自提单/饮品单），
所有人名/电话/店名均为 faker 合成值，可公开发布。

用法:
  python gen_synthetic.py --out ~/data/synthetic --n 100     # 批量
  python gen_synthetic.py --out ~/data/synthetic --single    # 出 1 张预览
"""
import argparse
import json
import os
import random
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont
from faker import Faker

fake = Faker("zh_CN")

# ===== 训练/评测共用的任务指令（与 schema v1.1 对齐，勿随意改动） =====
PROMPT = (
    "解析这张票据，输出JSON，字段：meta(ticket_type,platform,order_mode), "
    "merchant(name,phone), order(order_id,bill_no,pickup_no,order_time,"
    "fulfill_time,remark), items(name,spec,prep,qty,unit_price,amount,ambiguous,"
    "extras(name,qty,amount)), fees(name,amount), payment(original_total,"
    "discount_total,paid_total,paid_check), quality(occlusion_level,occluded_fields)。"
    "金额用数字，缺失字段输出null，只输出JSON。"
)

FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

PLATFORMS = {
    "外卖小票": ["京东外卖", "美团", "淘宝闪购外卖", "饿了么"],
    "自提单": ["美团", "京东外卖"],
    "饮品单": ["茶百道小程序", "淘宝闪购外卖", "饿了么"],
    "堂食清单": ["美团到店", "店内点餐"],
}
MODE = {"外卖小票": "外卖配送", "自提单": "到店自提", "饮品单": "外卖配送", "堂食清单": "堂食"}
FOODS = ["招牌炸三拼", "牛肉石锅拌饭", "香辣鸡腿堡", "藤椒鸡排饭", "酸菜鱼套餐", "麻酱凉面",
         "小炒黄牛肉", "宫保鸡丁饭", "红烧肉套餐", "番茄牛腩面", "孜然羊肉盖饭", "鱼香肉丝饭",
         "口水鸡拌面", "酸菜白肉锅", "糖醋里脊饭", "回锅肉盖饭"]
DRINKS = ["杨枝甘露", "珍珠奶茶", "茉莉奶绿", "四季春茶", "芋泥波波", "柠檬水",
          "红豆奶茶", "抹茶拿铁", "黑糖珍珠鲜奶", "芒果酸奶昔"]
SPECS = ["大杯", "中杯", "中份", "大份"]
PREPS_FOOD = ["微辣", "中辣", "不要香菜", "少油"]
PREPS_DRINK = ["少冰", "去冰", "全糖", "五分糖", "三分糖"]
EXTRAS = [("脆啵啵", 2.0), ("芋圆", 3.0), ("奶盖", 4.0), ("椰果", 2.0)]
REMARKS = [None, "放门口", "不要辣", "顾客需要餐具", "尽快送达"]


def load_fonts():
    found = [p for p in FONT_PATHS if os.path.exists(p)]
    if not found:
        raise RuntimeError("未找到中文字体，先执行: sudo apt install -y fonts-noto-cjk")
    sizes = {"s": 22, "m": 26, "l": 34, "xl": 44}
    return {k: ImageFont.truetype(found[0], v) for k, v in sizes.items()}


def rand_phone(rng):
    r = rng.random()
    if r < 0.5:
        return "1" + rng.choice("3589") + "".join(rng.choices("0123456789", k=9))
    if r < 0.75:
        return "1" + rng.choice("3589") + "****" + "".join(rng.choices("0123456789", k=4))
    return "".join(rng.choices("0123456789", k=11)) + "_" + "".join(rng.choices("0123456789", k=3))


def make_gt(rng):
    ttype = rng.choice(list(PLATFORMS))
    mode = MODE[ttype]
    items, total = [], 0.0
    for _ in range(rng.randint(1, 4)):
        if ttype == "饮品单":
            name = rng.choice(DRINKS)
            prep = rng.sample(PREPS_DRINK, rng.randint(1, 2))
        else:
            name = rng.choice(FOODS)
            prep = rng.sample(PREPS_FOOD, rng.randint(0, 2))
        spec = rng.choice(SPECS) if rng.random() < 0.6 else None
        qty = rng.randint(1, 2)
        unit = float(rng.choice([rng.randint(6, 38), round(rng.uniform(9.5, 35), 1)]))
        amount = round(unit * qty, 2)
        extras = []
        if ttype == "饮品单" and rng.random() < 0.4:
            ename, eamount = rng.choice(EXTRAS)
            extras = [{"name": ename, "qty": 1, "amount": eamount}]
        total += amount + sum(e["amount"] for e in extras)
        items.append({"name": name, "spec": spec, "prep": prep, "qty": qty,
                      "unit_price": unit, "amount": amount, "ambiguous": False,
                      "extras": extras})
    fees = []
    if mode != "堂食" and rng.random() < 0.4:
        fees.append({"name": "餐盒费", "amount": float(rng.choice([1, 1.5, 2]))})
    if mode == "外卖配送" and rng.random() < 0.4:
        fees.append({"name": "配送费", "amount": float(rng.randint(2, 6))})
    original = round(total + sum(f["amount"] for f in fees), 2)
    discount = 0.0
    if rng.random() < 0.5:
        discount = round(min(original - 0.01, rng.choice([rng.uniform(0.5, 5), original * rng.uniform(0.2, 0.8)])), 2)
    paid = round(original - discount, 2)
    ot = datetime(2025, rng.randint(1, 12), rng.randint(1, 28),
                  rng.randint(9, 21), rng.randint(0, 59), rng.randint(0, 59))
    ft = ot + timedelta(minutes=rng.randint(15, 45))
    return {
        "meta": {"ticket_type": ttype, "platform": rng.choice(PLATFORMS[ttype]), "order_mode": mode},
        "merchant": {"name": fake.company()[:10], "phone": rand_phone(rng)},
        "order": {
            "order_id": "".join(rng.choices("0123456789", k=19)) if rng.random() < 0.8 else None,
            "bill_no": "".join(rng.choices("0123456789", k=16)) if rng.random() < 0.5 else None,
            "pickup_no": str(rng.randint(1, 99)) if rng.random() < 0.6 else None,
            "order_time": ot.strftime("%Y-%m-%d %H:%M:%S"),
            "fulfill_time": ft.strftime("%Y-%m-%d %H:%M:%S") if rng.random() < 0.7 else None,
            "remark": rng.choice(REMARKS),
        },
        "items": items, "fees": fees,
        "payment": {"original_total": original, "discount_total": discount,
                    "paid_total": paid, "paid_check": True},
        "quality": {"occlusion_level": 0, "occluded_fields": []},
    }


def render(gt, fonts, rng, path, mask_fields=()):
    W, LINE, PAD = 640, 38, 40
    o, pay, items = gt["order"], gt["payment"], gt["items"]
    lines = len(items) * 2 + len(gt["fees"]) + 17
    img = Image.new("RGB", (W, PAD * 2 + LINE * lines), "white")
    d = ImageDraw.Draw(img)
    pos = {}
    x_name, x_qty, x_unit, x_amt = PAD, 340, 430, 530

    def text(y, s, f="s", x=PAD, fill="black"):
        d.text((x, y), s, font=fonts[f], fill=fill)
        return y + LINE

    def dashes(y):
        d.text((PAD, y), "-" * 30, font=fonts["s"], fill="black")
        return y + LINE

    y = PAD
    y = text(y, gt["meta"]["platform"], "xl", x=(W - len(gt["meta"]["platform"]) * 44) // 2)
    y = text(y, gt["meta"]["ticket_type"] + "·消费清单", "m")
    y = dashes(y)
    if o["pickup_no"]:
        pos["pickup_no"] = y
        y = text(y, "取餐号: " + o["pickup_no"], "l", x=(W - 200) // 2)
    if o["order_id"]:
        pos["order_id"] = y
        y = text(y, "订单号: " + o["order_id"])
    if o["bill_no"]:
        pos["bill_no"] = y
        y = text(y, "账单号: " + o["bill_no"])
    y = text(y, "下单时间: " + o["order_time"])
    if o["fulfill_time"]:
        label = {"到店自提": "自提", "堂食": "出餐"}.get(gt["meta"]["order_mode"], "送达")
        y = text(y, label + "时间: " + o["fulfill_time"])
    if o["remark"]:
        pos["remark"] = y
        y = text(y, "备注: " + o["remark"])
    y = dashes(y)
    y = text(y, "品名            数量  单价  金额")
    for it in items:
        name = it["name"][:12] + ("/" + it["spec"] if it["spec"] else "")
        y = text(y, name, "s", x=x_name)
        d.text((x_qty, y - LINE), "x" + str(it["qty"]), font=fonts["s"], fill="black")
        d.text((x_unit, y - LINE), f"{it['unit_price']:.2f}", font=fonts["s"], fill="black")
        d.text((x_amt, y - LINE), f"{it['amount']:.2f}", font=fonts["s"], fill="black")
        if it["prep"]:
            y = text(y, "做法: " + ",".join(it["prep"]), "s", x=x_name + 20)
        for e in it["extras"]:
            y = text(y, f"配: {e['name']}  {e['amount']:.2f}", "s", x=x_name + 20)
    y = dashes(y)
    for f in gt["fees"]:
        y = text(y, f"{f['name']}", "s", x=x_name)
        d.text((x_amt, y - LINE), f"{f['amount']:.2f}", font=fonts["s"], fill="black")
    y = text(y, f"原价合计: {pay['original_total']:.2f}")
    if pay["discount_total"] > 0:
        y = text(y, f"优惠: -{pay['discount_total']:.2f}")
    y = text(y, f"实付: ¥{pay['paid_total']:.2f}", "l", x=(W - 260) // 2)
    y = dashes(y)
    pos["phone"] = y
    y = text(y, gt["merchant"]["name"] + "  " + gt["merchant"]["phone"])
    text(y, "谢谢惠顾", "s", x=(W - 120) // 2)
    # 遮挡：用灰色马克笔道盖住指定字段的行（困难子集）
    for f in mask_fields:
        if f in pos:
            yy = pos[f]
            for k in (4, 11, 18):
                d.line([PAD, yy + k, W - PAD - 20, yy + k], fill="#b0b0b0", width=6)
    img = img.crop((0, 0, W, y + LINE + 10))
    img = img.rotate(rng.uniform(-1.2, 1.2), expand=True, fillcolor="white")
    img.save(path, "JPEG", quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/data/synthetic")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single", action="store_true", help="只生成1张预览")
    ap.add_argument("--occluded", action="store_true", help="每张随机遮挡1~3个字段（困难子集，GT按D12置null）")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rng = random.Random(args.seed)
    fake.seed_instance(args.seed)
    fonts = load_fonts()
    n = 1 if args.single else args.n
    OCCL = {"pickup_no": ("order", "pickup_no"), "order_id": ("order", "order_id"),
            "bill_no": ("order", "bill_no"), "remark": ("order", "remark"),
            "phone": ("merchant", "phone")}
    labels = []
    for i in range(n):
        gt = make_gt(rng)
        mask = ()
        if args.occluded:
            present = [k for k, p in OCCL.items() if gt[p[0]][p[1]] is not None]
            k = min(len(present), rng.randint(1, 3))
            if k:
                mask = tuple(rng.sample(present, k))
        img_rel = f"images/ticket_{i:03d}.jpg"
        render(gt, fonts, rng, os.path.join(out, img_rel), mask_fields=mask)
        if mask:
            gt = json.loads(json.dumps(gt))
            for f in mask:
                sec, key = OCCL[f]
                gt[sec][key] = None
            gt["quality"] = {"occlusion_level": 1 if len(mask) <= 2 else 2,
                             "occluded_fields": [".".join(OCCL[f]) for f in mask]}
        labels.append(gt)
        sample = {
            "messages": [
                {"role": "user", "content": "<image>" + PROMPT},
                {"role": "assistant", "content": json.dumps(gt, ensure_ascii=False)},
            ],
            "images": [os.path.join(out, img_rel)],
        }
        with open(os.path.join(out, "train.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=1)
    print(f"OK: {n} 张合成票据 -> {out}")


if __name__ == "__main__":
    main()
