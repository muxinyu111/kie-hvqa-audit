"""魔搭部署第一步：登录、检查 SDK 能力、创建模型仓库。"""
import os

from modelscope.hub.api import HubApi

token = open(os.path.expanduser("~/ms_token"), encoding="utf-8").read().strip()
api = HubApi()
api.login(token)
print("登录成功")

methods = [m for m in dir(api) if any(k in m.lower() for k in ("studio", "upload", "create", "push"))]
print("相关方法:", methods)

try:
    from modelscope.hub.constants import ModelVisibility
    print("可见性枚举:", [(v.name, v.value) for v in ModelVisibility])
except Exception as e:
    print("枚举读取失败:", e)

repo = "muxinyu111/qwen3vl-2b-sftv2"
try:
    api.create_model(repo)
    print("模型仓库已创建:", repo)
except Exception as e:
    print("create_model 结果:", str(e)[:200])
