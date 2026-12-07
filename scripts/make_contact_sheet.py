"""把若干张图拼成一张带文字说明的大图，用于人工核对标注。

用法: python make_contact_sheet.py <输出jpg> <每行列数> <单格宽> "<图片路径>|<第一行说明>|<第二行说明>" ...
每格上方是图（等比缩到单格宽），下方两行说明。图片按路径读入，脚本本身不放在图片所在的目录里运行。
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
                   "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")


def main():
    out, ncol, cell_w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    font = None
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            font = ImageFont.truetype(p, 22)
            break
    cells = []
    for spec in sys.argv[4:]:
        path, *lines = spec.split("|")
        img = Image.open(path).convert("RGB")
        img = img.resize((cell_w, int(img.height * cell_w / img.width)), Image.LANCZOS)
        cells.append((img, lines))
    n_lines = max(3, max(len(c[1]) for c in cells))
    cell_h = max(c[0].height for c in cells) + 30 * n_lines + 12
    nrow = -(-len(cells) // ncol)
    sheet = Image.new("RGB", (ncol * (cell_w + 16) + 16, nrow * (cell_h + 16) + 16), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for k, (img, lines) in enumerate(cells):
        x = 16 + (k % ncol) * (cell_w + 16)
        y = 16 + (k // ncol) * (cell_h + 16)
        sheet.paste(img, (x, y))
        for j, line in enumerate(lines[:n_lines]):
            draw.text((x + 6, y + img.height + 6 + 30 * j), line, fill=(20, 20, 20), font=font)
    sheet.save(out, quality=90)
    print(f"已保存 {out}，{len(cells)} 格，尺寸 {sheet.size}")


if __name__ == "__main__":
    main()
