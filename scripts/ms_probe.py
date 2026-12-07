"""探测魔搭 API 签名：push_model / deploy_studio / SDK 版本与硬件列表。"""
import inspect
import os

from modelscope.hub.api import HubApi

token = open(os.path.expanduser("~/ms_token"), encoding="utf-8").read().strip()
api = HubApi()
api.login(token)
for name in ("push_model", "deploy_studio", "create_studio", "upload_folder", "upload_file"):
    fn = getattr(api, name, None)
    print(name, ":", inspect.signature(fn) if fn else "不存在")
print("SDK 版本:", api.list_studio_sdk_versions()[:6])
print("硬件:", api.list_studio_hardware()[:6])
