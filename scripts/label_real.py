"""真实票标注：调用 GLM-4V-Flash（免费视觉模型）给真实票打 GT 标签。

API key 从服务器 ~/.zhipu_key 读取（不入仓库、不入 Git）。
用法: python label_real.py <图片路径或目录...> <输出jsonl>
"""
import base64
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synthetic import PROMPT  # 与训练/评测完全一致的指令

API = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
KEY_PATH = os.path.expanduser("~/.zhipu_key")


def main():
    args = sys.argv[1:]
    out = args[-1]
    inputs = args[:-1]
    key = open(KEY_PATH).read().strip()
    files = []
    for p in inputs:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p))
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        else:
            files.append(p)
    print(f"待标注 {len(files)} 张")
    ok = fail = 0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for i, fp in enumerate(files):
            b64 = base64.b64encode(open(fp, "rb").read()).decode()
            payload = {"model": "glm-4v-flash",
                       "messages": [{"role": "user", "content": [
                           {"type": "image_url", "image_url": {"url": b64}},
                           {"type": "text", "text": PROMPT}]}],
                       "temperature": 0.01, "max_tokens": 2048}
            try:
                r = requests.post(API, json=payload,
                                  headers={"Authorization": f"Bearer {key}"}, timeout=180)
                if r.status_code != 200:
                    print(f"[{i}] HTTP {r.status_code}: {r.text[:200]}")
                    fail += 1
                    continue
                content = r.json()["choices"][0]["message"]["content"]
                f.write(json.dumps({"image": fp, "gt": content}, ensure_ascii=False) + "\n")
                f.flush()
                ok += 1
                print(f"[{i + 1}/{len(files)}] {os.path.basename(fp)} -> {content[:100]}")
            except Exception as e:
                print(f"[{i}] 异常: {e}")
                fail += 1
            time.sleep(1)
    print(f"完成: 成功 {ok} 失败 {fail} -> {out}")


if __name__ == "__main__":
    main()
