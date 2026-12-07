"""上传 4 GB 合并模型到魔搭仓库 muxinyu111/qwen3vl-2b-sftv2。"""
import os

from modelscope.hub.api import HubApi

token = open(os.path.expanduser("~/ms_token"), encoding="utf-8").read().strip()
api = HubApi()
api.login(token)
api.push_model(model_id="muxinyu111/qwen3vl-2b-sftv2",
               model_dir=os.path.expanduser("~/models/qwen3vl-2b-sftv2-merged"))
print("MS_PUSH_MODEL_DONE")
