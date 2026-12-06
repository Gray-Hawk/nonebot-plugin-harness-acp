"""初始化离线单测驱动；使用真实仓库包路径。"""

from __future__ import annotations

import os
import nonebot

# Offline fixtures accept plain WebSocket only on loopback. Production does not
# get any implicit peer; each wire case may supply a different fixture endpoint.
os.environ.setdefault("AGENT_ACP_BACKEND", "standard")
os.environ.setdefault("AGENT_ACP_URL", "ws://127.0.0.1:1/acp")
try:
    nonebot.get_driver()
except ValueError:
    nonebot.init()
