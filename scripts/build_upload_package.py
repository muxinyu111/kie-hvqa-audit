"""把桌面仓库打包成一个可直接上传的 zip（排除权重、可再生的训练图片和缓存）。

用法: python build_upload_package.py [仓库根目录] [输出zip]
默认: 仓库根 = D:/Users/Administrator/Desktop/多模态项目，输出 = 桌面上的 多模态项目-开源包.zip
"""
import os
import sys
import zipfile

ROOT = sys.argv[1] if len(sys.argv) > 1 else "D:/Users/Administrator/Desktop/多模态项目"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(ROOT.rstrip("/")), "多模态项目-开源包.zip")

EXCLUDE_DIRS = {"artifacts", "__pycache__", ".git", "degen_train_v2", "degen_test_v2", "degen_train", "degen_test"}
EXCLUDE_FILES = {".DS_Store", "nohup.out", "PR描述.md", "model.safetensors", ".ms_upload_cache"}  # 个人提交指南，不进公开包
EXCLUDE_EXT = {".pyc", ".pyo", ".log.tmp", ".zip", ".docx"}


def wanted(path):
    rel = os.path.relpath(path, ROOT).replace("\\", "/")
    parts = rel.split("/")
    if any(p in EXCLUDE_DIRS for p in parts[:-1]) or parts[-1] in EXCLUDE_DIRS:
        return False
    if parts[-1] in EXCLUDE_FILES or os.path.splitext(parts[-1])[1] in EXCLUDE_EXT:
        return False
    return True


def main():
    n, total = 0, 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for cur, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            for name in sorted(files):
                p = os.path.join(cur, name)
                if not wanted(p):
                    continue
                arc = os.path.relpath(p, ROOT)
                z.write(p, arc)
                n += 1
                total += os.path.getsize(p)
    print(f"打包 {n} 个文件，原始 {total / 1e6:.1f} MB -> {OUT}（{os.path.getsize(OUT) / 1e6:.1f} MB）")
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    tops = sorted({"多模态项目/" + n.split("/")[0] + ("/" + n.split("/")[1] if n.count("/") > 1 and n.split("/")[1] else "") for n in names})
    print("顶层内容:")
    for t in tops:
        print("  ", t)


if __name__ == "__main__":
    main()
