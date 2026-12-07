"""魔搭部署：上传创空间文件（权重上传由 ms_push_model.py 负责）→ 创建创空间 → 触发部署 → 轮询状态。

前置: ms_push_model.py 已把权重传到 muxinyu111/qwen3vl-2b-sftv2。
用法: python ms_deploy_studio.py
"""
import os
import time

from modelscope.hub.api import HubApi

token = open(os.path.expanduser("~/ms_token"), encoding="utf-8").read().strip()
api = HubApi()
api.login(token)
OWNER, NAME = "muxinyu111", "kie-hvqa-demo"
studio = f"{OWNER}/{NAME}"
local = os.path.join(os.path.dirname(os.path.abspath(__file__)))

# 1) 上传创空间文件
api.upload_folder(repo_id=studio, repo_type="studios", folder_path=os.path.join(local, "ms_space"))
print("创空间文件已上传")

# 2) 触发部署（create 已由网页/首次配置完成；若不存在，deploy 会报错，此时需要先在网页创建）
try:
    api.deploy_studio(OWNER, NAME)
    print("部署已触发")
except Exception as e:
    print("deploy_studio 失败:", str(e)[:300])
    print("请到网页创建创空间（SDK 选 Gradio，硬件选免费档），或把此输出发给协助者。")
    raise SystemExit(1)

# 3) 轮询状态
for i in range(60):
    info = api.get_studio(OWNER, NAME)
    status = info.get("Data", {}).get("Status") or info.get("Status") or str(info)[:80]
    print(f"[{i}] {status}")
    if str(status).upper() in ("RUNNING", "RUNNING_WITH_ERROR", "SLEEPING"):
        break
    time.sleep(30)
print("创空间地址: https://www.modelscope.cn/studios/", studio, sep="")
