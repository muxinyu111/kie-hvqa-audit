"""收据版式的合成数据（第二轮）：模仿 KIE-HVQA wild 子集的真实收据版式，补上一轮"字段词图"缺的东西。

和第一轮 gen_degraded_kv.py 的区别：
  第一轮：1~5 行"字段名: 字段值"，字大，行少——模型学会的是读一个值，没学会在密集版式里找字段。
  wild 子集的失败模式恰恰是找错行、读成别的行。这一版：
    · 收据版式：店名抬头、3~12 行商品（数量 + 品名左对齐、价格右对齐）、小计/税/合计页脚、噪声行
    · 有效字号约为第一轮的一半，行更多
    · 问句覆盖四类：字段值（TEL/TABLE/DATE/…）、合计类（TOTAL/TAX/SUBTOTAL）、
      某商品的价格（要在十几个商品行里定位）、"哪个商品是这个价格"（答品名）
  退化逻辑、三档标签规则、答案格式与第一轮完全一致（复用 gen_degraded_kv 的函数），
  第二轮和第一轮的唯一变量是版式，训练配方不变，可以直接对比。

用法: python gen_receipt_style.py --out <目录> --n <张数> --seed <种子> [--preview <拼图png路径>]
输出: images/*.jpg、train.jsonl（ms-swift 格式）、rows.jsonl（与 kie_run.py 兼容）
"""
import argparse
import json
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I 运行时脚本目录不在 sys.path
from gen_degraded_kv import (BRANDS, CITIES, INKS, LAST, PRODUCTS, STATES, STREETS,
                             STREET_SUFFIX, SYSTEM_PROMPT, degrade_char, fill_tmpl, g_date,
                             load_fonts, preview, recase)

RENDER_W = 1280   # 先按两倍分辨率渲染再缩小（同第一轮）
FINAL_W = 640
MARGIN = 56
SHOP_SUFFIX = "Restaurant Cafe Market Store Grill Kitchen Diner Bar Deli Bistro Bakery".split()
NOISE = ("Thank you for shopping with us", "* indicates item includes GST", "Please come again",
         "SURVEY: tell us how we did www.survey.example", "Prices include VAT where applicable",
         "CHECK BACK FOR MORE DEALS", "Ask about today's specials", "NO REFUND AFTER 7 DAYS",
         "Follow us on www.facebook.example", "CUSTOMER COPY")
PAY = ("CASH", "VISA", "MASTERCARD", "DEBIT", "AMEX", "EFTPOS")
MONEY_KEYS = ("TOTAL", "SUBTOTAL", "TAX")
FIELD_KEYS = (("TEL", "phone"), ("PHONE", "phone"), ("ORDER NO", "id"), ("ORDER NO.", "id"),
              ("REF", "id"), ("INVOICE NO", "id"), ("TABLE", "qty"), ("CHECK", "id"),
              ("SERVER", "name"), ("CASHIER", "name"), ("GUESTS", "qty"), ("STORE", "qty"),
              ("DATE", "date"), ("TIME", "time"), ("UNIT", "qty"))
PRICE_FMTS = ("${:.2f}", "{:.2f}", "${:,.2f}", "{:,.2f}")
QUESTIONS_FIELD = ("What is the {k} in the image?", "What is the {k} on the receipt?",
                   "What does the {k} say in the image?", "what is the value for '{k}:'?",
                   "What is the {k}?")
QUESTIONS_PRICE = ("What is the price of the {n}?", "How much did the {n} cost?",
                   "How much does the {n} cost?", "What is the cost of the {n} on the receipt?")
QUESTION_NAME = "Which item on the receipt is priced at {p}?"


def g_shop(rng):
    if rng.random() < 0.5:
        return recase(rng.choice(BRANDS) + " " + rng.choice(SHOP_SUFFIX), rng)
    return recase(rng.choice(LAST) + rng.choice(("'s", "s")) + " " + rng.choice(SHOP_SUFFIX), rng)


def g_time(rng):
    return f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}" + (f":{rng.randint(0, 59):02d}" if rng.random() < 0.6 else "")


def g_price(rng):
    return rng.choice(PRICE_FMTS).format(round(rng.uniform(0.75, 60), 2))


def g_qty(rng):
    return rng.choice(("1", "1", "1", "2", "2", "3", "4"))


def g_item(rng):
    n = rng.randint(1, 3)
    while True:
        name = " ".join(rng.sample(PRODUCTS, n))
        if len(name) <= 26 or n == 1:
            return name
        n -= 1


def val_gen(kind, rng):
    if kind == "phone":
        return fill_tmpl(rng.choice(("###-###-####", "(###) ###-####", "##########", "### ### ####")), rng)
    if kind == "id":
        return fill_tmpl(rng.choice(("######", "########", "###-#####", "A#######", "##########")), rng)
    if kind == "qty":
        return str(rng.randint(1, 99))
    if kind == "name":
        return recase(rng.choice(LAST), rng)
    if kind == "date":
        return g_date(rng)
    if kind == "time":
        return g_time(rng)
    raise ValueError(kind)


def make_sample(rng, fonts, idx, out_dir):
    items = [(g_item(rng), g_price(rng)) for _ in range(rng.randint(3, 12))]
    subtotal = round(sum(float(p.lstrip("$").replace(",", "")) for _, p in items), 2)
    tax = round(subtotal * rng.choice([0, 0.05, 0.08, 0.1, 0.19]), 2)
    money_val = {"TOTAL": round(subtotal + tax, 2), "SUBTOTAL": subtotal, "TAX": tax}

    # 决定问句和目标答案（排版前定好，排版时保证目标行完整）
    qkind = rng.choices(("field", "money", "price", "name"), weights=(3, 3, 4, 2))[0]
    if qkind == "field":
        key, kind = rng.choice(FIELD_KEYS)
        answer = val_gen(kind, rng)
        question = rng.choice(QUESTIONS_FIELD).replace("{k}", key)
    elif qkind == "money":
        key = rng.choice(MONEY_KEYS)
        answer = rng.choice(PRICE_FMTS).format(money_val[key])
        question = rng.choice(QUESTIONS_FIELD).replace("{k}", key)
    else:
        i_item = rng.randrange(len(items))
        name, price = items[i_item]
        if qkind == "price":
            answer = price
            question = rng.choice(QUESTIONS_PRICE).replace("{n}", name)
        else:
            answer = name
            question = QUESTION_NAME.replace("{p}", price)

    # 目标答案里选要退化的字符（规则与第一轮完全一致）
    cand = [i for i, c in enumerate(answer) if c != " "]
    n_deg = min(len(cand), rng.choices([0, 1, 2, 3], weights=[22, 46, 22, 10])[0])
    deg = {i: (rng.choice(("blur", "occlusion", "contrast")), rng.choices(("mild", "severe"), weights=[62, 38])[0])
           for i in sorted(rng.sample(cand, n_deg))}

    # 组行：(左段, 右段或 None, 目标标记)。目标标记 = ("L"/"R", 答案)，答案必须原样出现在该段里
    tgt_side = "R" if qkind == "money" or (qkind == "price" and rng.random() < 0.7) else "L"
    tgt_row = None
    lines = [(g_shop(rng), None, None)]
    if rng.random() < 0.75:
        addr = f"{rng.randint(1, 999)} {rng.choice(STREETS)} {rng.choice(STREET_SUFFIX)}, {rng.choice(CITIES)} {rng.choice(STATES)}"
        lines.append((addr[:44], None, None))
    for _ in range(rng.randint(0, 2)):
        k2, kd = rng.choice(FIELD_KEYS)
        lines.append((f"{k2}: {val_gen(kd, rng)}", None, None))
    if qkind == "field":
        tgt_row = (f"{key}: {answer}", None, ("L", answer)) if tgt_side == "L" else (key, answer, ("R", answer))
        lines.insert(rng.randint(1, len(lines)), tgt_row)
    lines.append(("-" * rng.randint(18, 30), None, None))
    for i, (name, price) in enumerate(items):
        qty = g_qty(rng)
        mark = None
        if qkind == "price" and i == i_item:
            mark = ("R", answer)
        elif qkind == "name" and i == i_item:
            mark = ("L", answer)
        lines.append((f"{qty}  {name}", price, mark))
    lines.append(("-" * rng.randint(18, 30), None, None))
    for mk in ("SUBTOTAL", "TAX", "TOTAL"):
        if qkind == "money" and mk == key:
            lines.append((mk, answer, ("R", answer)))
        else:
            lines.append((mk, rng.choice(PRICE_FMTS).format(money_val[mk]), None))
    for _ in range(rng.randint(0, 2)):
        pm = rng.choice(PAY)
        lines.append((pm, rng.choice(PRICE_FMTS).format(round(subtotal + tax, 2)) if rng.random() < 0.5 else None, None))
    for t in rng.sample(NOISE, rng.randint(0, 2)):
        lines.append((t, None, None))

    # 排版：超宽的非目标行换短品名/截短，目标行缩字号
    fs = rng.randint(34, 52)
    font_path = rng.choice(fonts)
    for _ in range(7):
        f = ImageFont.truetype(font_path, fs)
        over = []
        for li, (left, right, t) in enumerate(lines):
            w = f.getlength(left) + (f.getlength(right) + 24 if right else 0)
            if w > RENDER_W - 2 * MARGIN:
                over.append((li, t))
        if not over:
            break
        shrunk = False
        for li, t in over:
            if t:  # 目标行缩字号，一次一步
                fs = max(24, int(fs * 0.88))
                shrunk = True
                break
        if shrunk:
            continue
        for li, t in over:  # 非目标行截短
            left, right, tt = lines[li]
            words = left.split()
            newl = " ".join(words[:-1]) if len(words) > 1 else left[:28]
            lines[li] = (newl, right, tt)

    ascent, descent = f.getmetrics()
    lh = int((ascent + descent) * rng.uniform(1.3, 1.55))
    top = rng.randint(20, 44)
    H = top + lh * len(lines) + rng.randint(20, 44)
    bg = (rng.randint(238, 255), rng.randint(238, 255), rng.randint(232, 250))
    img = Image.new("RGB", (RENDER_W, H), bg)
    draw = ImageDraw.Draw(img)
    ink = rng.choice(INKS)
    boxes = []
    for li, (left, right, t) in enumerate(lines):
        baseline = top + li * lh + ascent
        fill = tuple(min(255, c + 90) for c in ink) if left in NOISE else ink
        draw.text((MARGIN, baseline), left, font=f, fill=fill, anchor="ls")
        seg_x = {"L": (left, MARGIN), "R": (right, RENDER_W - MARGIN - (f.getlength(right) if right else 0))}
        if t:
            seg, x0 = seg_x[t[0]]
            pos = seg.rfind(t[1])
            if pos >= 0:
                for i, c in enumerate(t[1]):
                    if c != " ":
                        bx = f.getbbox(c, anchor="ls")
                        cx = x0 + f.getlength(seg[:pos + i]) + bx[0]
                        boxes.append((i, (cx, baseline + bx[1], cx + bx[2] - bx[0], baseline + bx[3])))
        if right:
            draw.text((RENDER_W - MARGIN, baseline), right, font=f, fill=ink, anchor="rs")
    for i, box in boxes:
        if i in deg:
            degrade_char(img, box, deg[i][0], deg[i][1], rng, bg)

    u = rng.uniform(0.62, 1.0)
    img = img.resize((int(RENDER_W * u * FINAL_W / RENDER_W), max(1, int(H * u * FINAL_W / RENDER_W))), Image.LANCZOS)
    img = img.rotate(rng.uniform(-1.2, 1.2), expand=True, fillcolor=bg)
    img_path = os.path.join(out_dir, "images", f"rct_{idx:05d}.jpg")
    img.save(img_path, "JPEG", quality=rng.randint(55, 95))

    clear = [c for i, c in enumerate(answer) if i not in deg and c != " "]
    nc = [answer[i] for i in sorted(deg) if deg[i][1] == "mild"]
    final = "".join(" " if i in deg and deg[i][1] == "severe" else c for i, c in enumerate(answer))
    ans = {"clear Char-level OCR": " ".join(clear), "not clear enough Char-level OCR": " ".join(nc),
           "clear number": len(clear), "not clear enough number": len(nc), "Final OCR": final}
    return img_path, question, json.dumps(ans, ensure_ascii=False), len(deg), deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--preview", default="")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rng = random.Random(args.seed)
    fonts = load_fonts()
    deg_hist, kind_hist = {0: 0, 1: 0, 2: 0, 3: 0}, {}
    rows = []
    for i in range(args.n):
        img_path, question, ans, n_deg, deg = make_sample(rng, fonts, i, out)
        deg_hist[n_deg] += 1
        for kind, level in deg.values():
            kind_hist[f"{kind}:{level}"] = kind_hist.get(f"{kind}:{level}", 0) + 1
        rows.append({"id": f"rct_{i:05d}", "image": img_path, "problem": "<image>\n " + question, "answer": ans})
    with open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8") as f_tr, \
            open(os.path.join(out, "rows.jsonl"), "w", encoding="utf-8") as f_row:
        for r in rows:
            f_tr.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "<image>" + r["problem"].replace("<image>\n ", "")},
                {"role": "assistant", "content": r["answer"]}], "images": [r["image"]]},
                ensure_ascii=False) + "\n")
            f_row.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.preview:
        preview([r["image"] for r in rows[:8]], os.path.expanduser(args.preview))
    print(f"OK {args.n} 张 | 字体 {len(fonts)} | 退化字符分布 {deg_hist} | 类型 {dict(sorted(kind_hist.items()))} -> {out}")


if __name__ == "__main__":
    main()
