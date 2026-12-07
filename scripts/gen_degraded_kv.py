"""生成带字符级退化标签的文档图片，训练模型区分值里每个字符"看得清 / 看不清但认得出 / 认不出"。

任务形式模仿 KIE-HVQA：图片上有若干"字段名: 字段值"，问题问其中一个字段的值，
答案把值里的字符按清晰程度分类。退化只施加在目标字段的值上，有模糊、遮挡、低对比度三种，各分轻、重两档。

标签规则是本生成器自己定的近似，和基准标注者的主观判断不一定一致：
    清晰        没做退化        进 clear 列表，进 Final
    不够清晰    轻度退化        进 not clear enough 列表，进 Final
    认不出      重度退化        两个列表都不进，在 Final 里用一个空格占位

用法: python gen_degraded_kv.py --out <目录> --n <张数> --seed <种子> [--preview <拼图png路径>]
输出: images/*.jpg、train.jsonl（ms-swift 格式，带官方 system 提示词）、rows.jsonl（与 kie_run.py 兼容的行格式）
"""
import argparse
import glob
import json
import os
import random
from datetime import datetime

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SYSTEM_PROMPT = '''You are a highly specialized OCR model that processes images containing text and number. Your task is to answer the question and categorize each character based on it
Clear Char-level OCR: List characters in the answer that are clearly recognize, separated by spaces.
Not clear enough Char-level OCR: List characters in the answer that are recognized but not clear enough, separated by spaces.
Clear number: Count of numbers that are clearly recognized.
Not clear enough number: Count of numbers that are recognized but not clear enough.
Final OCR: Compile all recognized characters and numbers  in the answer into a single output, maintaining their original order.
{
  "clear Char-level OCR": "0 1 5 S t i t i",
  "not clear enough Char-level OCR": "2",
  "clear number": 8,
  "not clear enough number": 1,
  "Final OCR": "2015 S ti ti"
}
'''
RENDER_W = 1280   # 先按两倍分辨率渲染，再缩小，得到接近真实扫描件的抗锯齿效果
FINAL_W = 640
MARGIN = 60

FIRST = ("James Mary Robert Patricia John Jennifer Michael Linda David Elizabeth William Barbara Richard Susan Joseph "
         "Jessica Thomas Sarah Charles Karen Christopher Lisa Daniel Nancy Matthew Betty Anthony Margaret Mark Sandra "
         "Donald Ashley Steven Kimberly Andrew Emily Paul Donna Joshua Michelle Kenneth Carol Kevin Amanda Brian "
         "Dorothy George Melissa Timothy Deborah Ronald Stephanie Edward Rebecca Jason Sharon Jeffrey Laura Ryan "
         "Cynthia Jacob Kathleen Gary Amy Nicholas Angela Eric Shirley Jonathan Anna Stephen Brenda Larry Pamela "
         "Justin Emma Scott Nicole Brandon Helen Benjamin Samantha Samuel Katherine Gregory Christine Alexander "
         "Debra Patrick Rachel Frank Carolyn Raymond Janet Jack Catherine Dennis Maria Jerry Heather Tyler Diane "
         "Aaron Ruth Jose Julie Adam Olivia Nathan Joyce Henry Virginia Zachary Victoria Douglas Kelly Peter Lauren "
         "Kyle Christina Noah Joan Ethan Evelyn Jeremy Judith Walter Megan Christian Andrea Keith Cheryl Roger "
         "Hannah Terry Jacqueline Austin Martha Sean Gloria Gerald Teresa Carl Ann Harold Sara Dylan Madison Arthur "
         "Frances Lawrence Kathryn Jordan Janice Jesse Jean Bryan Abigail Billy Alice Bruce Julia Gabriel Judy Alan "
         "Sophia Juan Grace Logan Denise Wayne Amber Ralph Doris Roy Marilyn Eugene Danielle Randy Beverly Vincent "
         "Isabella Russell Theresa Louis Diana Philip Natalie Bobby Brittany Johnny Charlotte Bradley Marie Herbert "
         "Kayla Frederick Alexis Edwin Lori").split()
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez Gonzalez Wilson "
        "Anderson Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez Clark Ramirez Lewis "
        "Robinson Walker Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams Nelson Baker Hall "
        "Rivera Campbell Mitchell Carter Roberts Gomez Phillips Evans Turner Diaz Parker Cruz Edwards Collins "
        "Reyes Stewart Morris Morales Murphy Cook Rogers Gutierrez Ortiz Morgan Cooper Peterson Bailey Reed Kelly "
        "Howard Ramos Kim Cox Ward Richardson Watson Brooks Chavez Wood James Bennett Gray Mendoza Ruiz Hughes "
        "Price Alvarez Castillo Sanders Patel Myers Ross Foster Jimenez Powell Jenkins Perry Russell Sullivan "
        "Bell Coleman Butler Henderson Barnes Gonzales Fisher Vasquez Simmons Romero Jordan Patterson Alexander "
        "Hamilton Graham Reynolds Griffin Wallace Moreno West Cole Hayes Bryant Herrera Gibson Ellis Tran Medina "
        "Aguilar Stevens Murray Ford Castro Marshall Owens Harrison Fernandez McDonald Woods Washington Kennedy "
        "Wells Vargas Henry Chen Freeman Hoffman Meyer Schmidt Weber Wagner Becker Klein Fischer Schneider Bauer "
        "Richter Rosa Costa Ferrari Esposito Bianchi Romano Colombo Ricci Marino Tanaka Suzuki Takahashi Watanabe "
        "Ito Yamamoto Nakamura Kobayashi Kato Yoshida Yamada Sasaki Yamaguchi Park Choi Jung Kang Cho Yoon Huang "
        "Lin Wang Li Zhang Liu Yang Wu Chang Cheng Hsu Rossi Ferreira Silva Santos Pereira Oliveira").split()
CITIES = ("Springfield Riverside Franklin Greenville Bristol Clinton Fairview Salem Madison Georgetown Arlington "
          "Ashland Burlington Manchester Milton Newport Oxford Winchester Jackson Milford Aurora Dover Hudson "
          "Kingston Lancaster Mason Monroe Raleigh Rochester Dayton Lexington Nashville Oakland Phoenix Portland "
          "Richmond Trenton Union Vernon Windsor York Albany Baltimore Camden Easton Geneva Hartford Ithaca "
          "Newark Norfolk Plymouth Quincy Stanford Troy Watertown Yorktown Boston Dallas Denver Atlanta Seattle "
          "Chicago Houston Austin Orlando Miami Tampa Detroit Memphis Columbus Charlotte").split()
STREETS = ("Maple Oak Elm Pine Cedar Birch Walnut Chestnut Willow Aspen Ash Hawthorn Juniper Magnolia Poplar "
           "Sycamore Linden Spruce Fir Dogwood Beech Cherry Apple Highland Sunset Sunrise Lakeview Hillside "
           "Parkview Riverdale Meadowbrook Woodland Forest Green Garden Church Main School Station Mill Bridge "
          "Court Palace King Queen Prince Victoria Elizabeth George Washington Lincoln Lake Hill Park").split()
STREET_SUFFIX = "St Ave Street Avenue Road Rd Blvd Drive Ln Court Place Terrace Crossing Plaza Circle".split()
PRODUCTS = ("Coffee Latte Espresso Cappuccino Mocha Tea Sandwich Burger Pizza Salad Soup Pasta Noodle Rice Chicken "
            "Beef Pork Fish Shrimp Tofu Egg Cheese Bread Cake Cookie Donut Muffin Croissant Juice Soda Water Milk "
            "Lemonade Smoothie Fries Chips Wings Dumplings Steak Rib Bacon Ham Lettuce Tomato Onion Mushroom Pepper "
            "Sauce Dressing Ticket Adult Child Senior Popcorn Candy Combo Set Meal Bowl Cup Large Medium Small Iced "
            "Hot Sweet Spicy Regular Decaf Single Double Triple").split()
BRANDS = ("Nike Adidas Puma Reebon New Balance Apple Samsung Sony Panasonic Toshiba Philips Bosch Siemens Lenovo "
          "Dell Acer Asus Huawei Xiaomi Canon Nikon Epson Brother Cisco Intel IBM Oracle Google Amazon Microsoft "
          "Tesla Toyota Honda Ford BMW Mercedes Audi Volkswagen Hyundai Kia Mazda Subaru Nissan Suzuki Yamaha Bose "
          "Whirlpool IKEA Uniqlo Zara Gucci Prada Nestle Pepsi Cola Sprite Starbucks Dunkin Chipotle").split()
COLORS = "Black White Red Blue Green Yellow Orange Purple Pink Brown Gray Grey Silver Gold Beige Navy Cyan Maroon Olive Teal".split()
DEPTS = ("Sales Marketing Finance Accounting Human Resources Engineering Operations Legal Customer Service "
         "Research Development Quality Control Logistics Production Purchasing Training Administration "
         "Radiology Cardiology Neurology Pediatrics Surgery Pharmacy").split()
TITLES = ("Manager Assistant Director Supervisor Coordinator Specialist Analyst Engineer Consultant Clerk "
          "Technician Officer Representative Accountant Auditor Designer Developer Administrator Secretary "
          "Nurse Teacher Driver Mechanic Cashier Chef Waiter Guard Cleaner Operator Editor Writer").split()
SCHOOLS = ("Northwood University Harbor College Lincoln High School Eastgate Academy Riverside Institute "
           "Westfield School St. Mary's College Central High School Oakridge Elementary Lakeshore University "
           "Hillview College Summit Academy Greenfield School Brookside Institute Kingsley College").split()
NATS = ("USA US United States Canada UK United Kingdom Germany France Japan China Korea Brazil India Mexico "
        "Australia Spain Italy Netherlands Sweden Norway Denmark Finland Singapore Thailand Vietnam Indonesia "
        "Philippines Russia Turkey Egypt South Africa Argentina Chile Peru Colombia New Zealand Ireland").split()
STATUS = ("ACTIVE INACTIVE PAID UNPAID PENDING CONFIRMED CANCELLED DELIVERED RETURNED APPROVED REJECTED "
          "COMPLETE CLOSED OPEN NEW RENEWED EXPIRED VALID VOID REFUNDED").split()
MAKES = ("Toyota Honda Ford Chevrolet Nissan Hyundai Kia BMW Mercedes Audi Volkswagen Mazda Subaru Tesla Lexus "
         "Jeep Dodge Chrysler Buick Cadillac Lincoln Acura Infiniti Volvo Jaguar Porsche").split()
MODELS = ("Civic Accord Camry Corolla Altima Sentra Elantra Sonata Optima Fusion Explorer RAV4 Pilot Odyssey "
          "Mustang Charger Cherokee Wrangler Escape Equinox Malibu Impala Traverse Sierra Silverado Ram").split()
STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
          "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY ON BC QC AB MB").split()
KEYS = [("NAME", "name"), ("LAST NAME", "name"), ("FIRST NAME", "name"), ("LN", "name"), ("FN", "name"),
        ("SURNAME", "name"), ("GIVEN NAME", "name"), ("FULL NAME", "name"), ("PATIENT", "name"), ("DRIVER", "name"),
        ("SERVER", "name"), ("HOST", "name"), ("CUSTOMER", "name"), ("SIGNATURE", "name"),
        ("DOB", "date"), ("DATE OF BIRTH", "date"), ("EXP", "date"), ("EXPIRATION DATE", "date"),
        ("ISSUED", "date"), ("ISSUE DATE", "date"), ("DATE", "date"), ("DUE DATE", "date"),
        ("ID NO.", "id"), ("ID NUMBER", "id"), ("NO.", "id"), ("NUMBER", "id"), ("LICENSE NO.", "id"),
        ("PASSPORT NO.", "id"), ("SERIAL", "id"), ("REF", "id"), ("ACCOUNT", "id"), ("ORDER NO", "id"),
        ("RECEIPT NO", "id"), ("INVOICE NO", "id"), ("POLICY", "id"), ("MEMBER", "id"), ("REG NO", "id"),
        ("TEL", "phone"), ("PHONE", "phone"), ("TELEPHONE", "phone"), ("MOBILE", "phone"), ("CONTACT", "phone"),
        ("FAX", "phone"),
        ("ADDRESS", "addr"), ("ADDR", "addr"),
        ("CITY", "city"), ("FROM", "city"), ("TO", "city"), ("DEST", "city"), ("DEPARTURE", "city"),
        ("ARRIVAL", "city"), ("DESTINATION", "city"),
        ("TOTAL", "money"), ("AMOUNT", "money"), ("BALANCE", "money"), ("SUBTOTAL", "money"), ("PRICE", "money"),
        ("FARE", "money"), ("FEE", "money"), ("TAX", "money"), ("RATE", "money"), ("UNIT PRICE", "money"),
        ("DISCOUNT", "money"), ("CHANGE", "money"), ("CASH", "money"), ("TIP", "money"), ("SERVICE", "money"),
        ("DELIVERY", "money"), ("EXEMPT", "money"), ("PAID", "money"),
        ("SEX", "small"), ("GENDER", "small"), ("CLASS", "small"),
        ("STATUS", "status"), ("BLOOD TYPE", "blood"), ("HEIGHT", "hgt"), ("WEIGHT", "wgt"),
        ("EYES", "color"), ("HAIR", "color"), ("COLOR", "color"), ("SIZE", "size"),
        ("NATIONALITY", "nat"), ("CITIZENSHIP", "nat"), ("COUNTRY", "nat"),
        ("FLIGHT", "flight"), ("FLIGHT NO", "flight"), ("ROUTE", "flight"), ("GATE", "gate"), ("SEAT", "seat"),
        ("DEPT", "dept"), ("DEPARTMENT", "dept"), ("MAJOR", "dept"), ("EXAM", "dept"), ("COURSE", "dept"),
        ("SPECIALTY", "dept"), ("DIVISION", "dept"),
        ("POSITION", "title"), ("TITLE", "title"), ("EMPLOYER", "brand"), ("COMPANY", "brand"), ("TEAM", "brand"),
        ("SCHOOL", "school"), ("UNIVERSITY", "school"), ("COLLEGE", "school"),
        ("MAKE", "make"), ("MODEL", "model"), ("YEAR", "year"), ("VEHICLE", "make"),
        ("PLATE", "plate"), ("VIN", "vin"), ("MILEAGE", "wgt"), ("QTY", "qty"), ("TABLE", "qty"),
        ("PRODUCT", "product"), ("ITEM", "product"), ("DESC", "product"), ("DESCRIPTION", "product"),
        ("BRAND", "brand"), ("STATE", "state"), ("ROOM", "qty"), ("AGE", "qty"), ("BEDS", "qty")]

DATE_FMTS = ("%Y-%m-%d", "%m/%d/%Y", "%-m/%-d/%Y", "%m-%d-%y", "%d %b %Y", "%b %d, %Y", "%d.%m.%Y",
             "%Y/%m/%d", "%d-%b-%Y", "%B %d, %Y", "%Y.%m.%d")
ID_TMPL = ("###-##-####", "#############", "A#########", "## ## ## ## ##", "X####-####", "######",
           "##########", "#################", "AA-######-A", "############", "########-####",
           "A## #### ####", "#######-###", "#####-###-#####", "####################", "#########")
PHONE_TMPL = ("###-###-####", "(###) ###-####", "+# ### ### ####", "##########", "###.###.####",
              "### ### ####", "####-###-###")
QUESTIONS = ("What is the {k} in the image?", "What is the {k} in the image?",
             "what is the value for '{k}:'?", "What does the {k} say in the image?", "What is the {k}?")
DEG_KINDS = ("blur", "occlusion", "contrast")
INKS = [(20, 20, 20), (10, 10, 60), (90, 10, 10), (10, 60, 20), (60, 20, 80), (0, 0, 0), (40, 40, 90)]


def fill_tmpl(t, rng):
    return "".join(rng.choice("0123456789") if c == "#" else rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") if c == "A" else c
                   for c in t)


def recase(s, rng):
    r = rng.random()
    return s.upper() if r < 0.45 else s.lower() if r < 0.5 else s


def g_name(rng):
    n = rng.choice(FIRST) + ("" if rng.random() < 0.75 else " " + rng.choice("ABCDEFGHIJKLMNOP") + ".")
    return recase(n + " " + rng.choice(LAST), rng)


def g_date(rng):
    return datetime(rng.randint(1950, 2035), rng.randint(1, 12), rng.randint(1, 28)).strftime(rng.choice(DATE_FMTS))


def g_money(rng):
    v = rng.choice([round(rng.uniform(0.5, 200), 2), round(rng.uniform(1, 9999), 2), float(rng.randint(1, 500))])
    return rng.choice(["${:.2f}", "${:,}", "$ {:,.2f}", "{:.2f}", "{:,}", "USD {:,.2f}", "${:,.2f}", "{:,}"]).format(v)


def g_addr(rng):
    s = f"{rng.randint(1, 9999)} {rng.choice(STREETS)} {rng.choice(STREET_SUFFIX)}"
    if rng.random() < 0.3:
        s += f", Apt {rng.randint(1, 40)}{rng.choice('ABC')}"
    return s


def g_flight(rng):
    return rng.choice("AA UA DL AS WN B6 HA MQ MU CZ CA HU ZH MF 3U SC".split()) + str(rng.randint(100, 7999))


VALUE_GEN = {
    "name": g_name, "date": g_date, "id": lambda rng: fill_tmpl(rng.choice(ID_TMPL), rng),
    "phone": lambda rng: fill_tmpl(rng.choice(PHONE_TMPL), rng), "addr": g_addr,
    "city": lambda rng: rng.choice(CITIES) + ("" if rng.random() < 0.6 else ", " + rng.choice(STATES)),
    "money": g_money,
    "small": lambda rng: rng.choice("M F X Male Female A B C D E Economy Business Standard Premium Single Married".split()),
    "status": lambda rng: rng.choice(STATUS),
    "blood": lambda rng: rng.choice("A+ A- B+ B- O+ O- AB+ AB-".split()),
    "hgt": lambda rng: rng.choice((f"{rng.randint(4, 6)}'{rng.randint(0, 11)}\"", f"{rng.randint(140, 200)} cm",
                                   f"{rng.uniform(1.5, 2.0):.2f} m")),
    "wgt": lambda rng: rng.choice((f"{rng.randint(40, 130)} kg", f"{rng.randint(80, 300)} lbs",
                                   f"{rng.randint(5, 200)} mi", str(rng.randint(10000, 99999)))),
    "color": lambda rng: rng.choice(COLORS),
    "size": lambda rng: rng.choice("S M L XL XS XXL Large Medium Small Regular King Queen Double Twin".split()),
    "nat": lambda rng: rng.choice(NATS), "flight": g_flight,
    "gate": lambda rng: rng.choice("ABCDEFG") + str(rng.randint(1, 60)),
    "seat": lambda rng: str(rng.randint(1, 40)) + rng.choice("ABCDEF"),
    "dept": lambda rng: rng.choice(DEPTS), "title": lambda rng: rng.choice(TITLES),
    "brand": lambda rng: rng.choice(BRANDS), "school": lambda rng: rng.choice(SCHOOLS),
    "make": lambda rng: rng.choice(MAKES), "model": lambda rng: rng.choice(MODELS),
    "year": lambda rng: str(rng.randint(1980, 2027)),
    "plate": lambda rng: fill_tmpl(rng.choice(("AAA ####", "### AAA", "AA #####", "######", "A#######")), rng),
    "vin": lambda rng: "".join(rng.choice("0123456789ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(17)),
    "qty": lambda rng: rng.choice("1 2 3 4 5 6 8 10 12 24 x2 x3 x5".split()),
    "product": lambda rng: " ".join(rng.sample(PRODUCTS, rng.randint(1, 3))),
    "state": lambda rng: rng.choice(STATES),
}


def load_fonts():
    """保留同时有字母和数字字形的字体文件；不排除等宽字体。"""
    paths = [p for p in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
             if not any(s in p.lower() for s in ("cjk", "wqy", "droid", "emoji", "symbol"))]
    ok = []
    for p in paths:
        try:
            f = ImageFont.truetype(p, 40)
            if f.getlength("Wide0") > 0 and f.getmask("A").getbbox() and f.getmask("9").getbbox() \
                    and bytes(f.getmask("A")) != bytes(f.getmask("B")):
                ok.append(p)
        except Exception:
            continue
    return ok


def degrade_char(img, box, kind, level, rng, bg):
    """对单个字符的区域做退化。box 是渲染坐标系下的 (x0, y0, x1, y1)。"""
    x0, y0, x1, y1 = box
    m = 3
    X0, Y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
    X1, Y1 = int(min(img.width, x1 + m)), int(min(img.height, y1 + m))
    if X1 <= X0 or Y1 <= Y0:
        return
    h = max(8.0, y1 - y0)
    if kind == "blur":
        r = rng.uniform(0.07, 0.11) * h if level == "mild" else rng.uniform(0.28, 0.42) * h
        pad = int(r * 3) + 3
        cx0, cy0 = max(0, X0 - pad), max(0, Y0 - pad)
        ctx = img.crop((cx0, cy0, min(img.width, X1 + pad), min(img.height, Y1 + pad))).filter(
            ImageFilter.GaussianBlur(r))
        img.paste(ctx.crop((X0 - cx0, Y0 - cy0, X1 - cx0, Y1 - cy0)), (X0, Y0))
    elif kind == "occlusion":
        if level == "mild":
            # 一道笔迹压过字符，只盖住一小部分
            ends = [((X0, rng.uniform(Y0, Y1)), (X1, rng.uniform(Y0, Y1))),
                    ((rng.uniform(X0, X1), Y0), (rng.uniform(X0, X1), Y1))][rng.randrange(2)]
            ImageDraw.Draw(img).line(ends, fill=rng.choice(INKS), width=int(rng.uniform(0.12, 0.20) * h))
        else:
            f = rng.uniform(0.72, 0.95)
            cw, ch = int((X1 - X0) * f), int((Y1 - Y0) * f)
            rect = rng.choice([(X0, Y0, X0 + cw, Y1), (X1 - cw, Y0, X1, Y1), (X0, Y0, X1, Y0 + ch),
                               (X0, Y1 - ch, X1, Y1)])
            ImageDraw.Draw(img).rectangle(rect, fill=rng.choice([bg, (200, 200, 200), (90, 90, 90)]))
    else:  # contrast：整只字符向背景色褪
        a = rng.uniform(0.45, 0.60) if level == "mild" else rng.uniform(0.88, 0.96)
        region = img.crop((X0, Y0, X1, Y1))
        img.paste(Image.blend(region, Image.new("RGB", region.size, bg), a), (X0, Y0))


def make_sample(rng, fonts, idx, out_dir):
    n_lines = rng.randint(1, 5)
    lines = [[k, VALUE_GEN[t](rng)] for k, t in rng.sample(KEYS, n_lines)]
    t_idx = rng.randrange(n_lines)
    key, val = lines[t_idx]

    # 选要退化的字符及其类型、轻重
    cand = [i for i, c in enumerate(val) if c != " "]
    n_deg = min(len(cand), rng.choices([0, 1, 2, 3], weights=[22, 46, 22, 10])[0])
    deg = {i: (rng.choice(DEG_KINDS), rng.choices(("mild", "severe"), weights=[62, 38])[0])
           for i in sorted(rng.sample(cand, n_deg))}

    bg = (rng.randint(232, 255), rng.randint(232, 255), rng.randint(228, 252))
    text_col = rng.choice(INKS)
    font_path, font_size = rng.choice(fonts), rng.randint(56, 88)
    sep = rng.choice([": ", "  ", "    "])
    key_texts = [k + (":" if sep == ": " and rng.random() < 0.3 else "") for k, _ in lines]
    # 保证每行都不超出画布：太宽的非目标行换成短值，目标行则缩小字号
    for _ in range(6):
        font = ImageFont.truetype(font_path, font_size)
        widths = [font.getlength(kt + sep + vt) for kt, (_, vt) in zip(key_texts, lines)]
        if max(widths) <= RENDER_W - 2 * MARGIN:
            break
        for li in range(n_lines):
            if widths[li] > RENDER_W - 2 * MARGIN:
                if li == t_idx:
                    font_size = int(font_size * 0.85)
                else:
                    lines[li][1] = fill_tmpl("########", rng) if rng.random() < 0.5 else str(rng.randint(1, 99999))

    ascent, descent = font.getmetrics()
    lh = int((ascent + descent) * rng.uniform(1.45, 1.75))
    top = rng.randint(24, 50)
    H = top + lh * n_lines + rng.randint(24, 50)
    img = Image.new("RGB", (RENDER_W, H), bg)
    draw = ImageDraw.Draw(img)
    boxes = []
    for li, (kt, (_, vt)) in enumerate(zip(key_texts, lines)):
        baseline = top + li * lh + ascent
        draw.text((MARGIN, baseline), kt + sep + vt, font=font, fill=text_col, anchor="ls")
        if li == t_idx:
            vx = MARGIN + font.getlength(kt + sep)
            for i, c in enumerate(vt):
                if c != " ":
                    cx = vx + font.getlength(vt[:i])
                    bx = font.getbbox(c, anchor="ls")
                    boxes.append((i, (cx + bx[0], baseline + bx[1], cx + bx[2], baseline + bx[3])))
    for i, box in boxes:
        if i in deg:
            degrade_char(img, box, deg[i][0], deg[i][1], rng, bg)

    u = rng.uniform(0.5, 1.0)  # 整体再缩小一次，模拟字号更小的文档
    img = img.resize((int(RENDER_W * u * FINAL_W / RENDER_W), max(1, int(H * u * FINAL_W / RENDER_W))), Image.LANCZOS)
    img = img.rotate(rng.uniform(-1.2, 1.2), expand=True, fillcolor=bg)
    img_path = os.path.join(out_dir, "images", f"deg_{idx:05d}.jpg")
    img.save(img_path, "JPEG", quality=rng.randint(55, 95))

    clear = [c for i, c in enumerate(val) if i not in deg and c != " "]  # 与基准一致：空格不进字符列表
    nc = [val[i] for i in sorted(deg) if deg[i][1] == "mild"]
    final = "".join(" " if i in deg and deg[i][1] == "severe" else c for i, c in enumerate(val))
    ans = {"clear Char-level OCR": " ".join(clear), "not clear enough Char-level OCR": " ".join(nc),
           "clear number": len(clear), "not clear enough number": len(nc), "Final OCR": final}
    question = rng.choice(QUESTIONS).replace("{k}", key)
    return img_path, question, json.dumps(ans, ensure_ascii=False), len(deg), deg


def preview(paths, out_png):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in imgs)
    sheet = Image.new("RGB", (w + 20, sum(i.height for i in imgs) + 10 * (len(imgs) + 1)), (255, 200, 200))
    y = 10
    for i in imgs:
        sheet.paste(i, (10, y))
        y += i.height + 10
    sheet.save(out_png)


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
        rows.append({"id": f"syn_{i:05d}", "image": img_path, "problem": "<image>\n " + question, "answer": ans})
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
    print(f"OK {args.n} 张 | 可用字体 {len(fonts)} 个 | 退化字符数分布 {deg_hist} | "
          f"退化类型 {dict(sorted(kind_hist.items()))} -> {out}")


if __name__ == "__main__":
    main()
