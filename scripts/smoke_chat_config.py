"""聊天配置消费端的离线 smoke 测试。

跑法（中立目录执行）：
    python -B /path/to/repo/scripts/smoke_chat_config.py

覆盖：
  1. ChatConfig 字段形态 + 三链历史统一（perception_buffer / keyword_soft_context /
     proactive_max_messages 三键撤并，只剩 history_message_limit）。
  2. 改名（reply_delay_for_bot_sec / active_session_timeout_sec）与解析映射。
  3. 手动重载机制：commit 新快照后 load_chat_config() 立即反映。
  4. bot 延迟：_is_reply_delayed 只认 known_bots，reply_delay_users 额外名单已删。
  5. IM 巡查与统一闲置扫描分别注册。
  6. 消费端源码静态断言：旧键零读点、新键读点到位。
"""

import inspect
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nonebot

# 沙箱化 localstore 数据目录，避免冒烟运行往生产数据目录（messages.db 同目录）写模板。
os.environ["LOCALSTORE_DATA_DIR"] = tempfile.mkdtemp(prefix="nph_smoke_data_")
os.environ["AGENT_PLUGIN_CUSTOM_DIR"] = tempfile.mkdtemp(prefix="nph_smoke_config_")
os.environ["AGENT_ACP_BACKEND"] = "standard"
os.environ["AGENT_ACP_URL"] = "ws://127.0.0.1:1/acp"

nonebot.init()

assert nonebot.load_plugin("nonebot_plugin_harness_acp") is not None
import nonebot_plugin_harness_acp  # noqa: E402

from nonebot_plugin_harness_acp.core import chat_config as cc  # noqa: E402
from nonebot_plugin_harness_acp.core import user_lists as ul  # noqa: E402
from nonebot_plugin_harness_acp.core.chat_config import (  # noqa: E402
    ChatConfig,
    load_chat_config,
    parse_chat_config,
)
from nonebot_plugin_harness_acp.handlers import message as msg  # noqa: E402

FAILS = []
SKIPS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def skip(name: str, detail: str = "") -> None:
    print("SKIP " + name + (f" | {detail}" if detail else ""))
    SKIPS.append(name)


SRC = Path(nonebot_plugin_harness_acp.__file__).parent


def src_has_no(relpath: str, token: str) -> bool:
    return token not in (SRC / relpath).read_text(encoding="utf-8")


# --- 1. ChatConfig 关键字段 + 三链历史统一 + 改名 ---
from dataclasses import fields as _fields  # noqa: E402

names = {f.name for f in _fields(ChatConfig)}
check("统一闲置动作键完整",
      {"session_idle_reset_sec", "session_idle_reset_exempt", "session_auto_compress_sec",
       "session_cache_keepalive_sec"} <= names)
check("统一防抖仅一个键", {n for n in names if n.startswith("reply_debounce")} == {"reply_debounce_sec"})
check("三链统一: history_message_limit 存在", "history_message_limit" in names)
check("三链统一: perception_buffer 已撤", "perception_buffer" not in names)
check("三链统一: keyword_soft_context 已撤", "keyword_soft_context" not in names)
check("三链统一: proactive_max_messages 已撤", "proactive_max_messages" not in names)
check("改名: reply_delay_for_bot_sec 存在", "reply_delay_for_bot_sec" in names)
check("改名: reply_delay_sec 已撤", "reply_delay_sec" not in names)
check("改名: active_session_timeout_sec 存在", "active_session_timeout_sec" in names)
check("改名: active_session_t5_sec 已撤", "active_session_t5_sec" not in names)

c = ChatConfig()
check("默认 history_message_limit=10", c.history_message_limit == 10)
check("默认 reply_delay_for_bot_sec=0.0", c.reply_delay_for_bot_sec == 0.0)
check("默认 reply_debounce_sec=3.0", c.reply_debounce_sec == 3.0)
check("默认 active_session_timeout_sec=0", c.active_session_timeout_sec == 0)
check("默认 task_anchor_enabled=True", c.task_anchor_enabled is True)

p = parse_chat_config(
    {
        "history_message_limit": 7,
        "reply_delay_for_bot_sec": 1.5,
        "reply_debounce_sec": 4.0,
        "active_session_timeout_sec": 120,
        "session_idle_reset_sec": 42,
        "proactive_interval_sec": 99,
        "task_anchor_enabled": False,
    }
)
check("parse: history_message_limit 生效", p.history_message_limit == 7)
check("parse: reply_delay_for_bot_sec 生效", p.reply_delay_for_bot_sec == 1.5)
check("parse: reply_debounce_sec 生效", p.reply_debounce_sec == 4.0)
check("parse: active_session_timeout_sec 生效", p.active_session_timeout_sec == 120)
check("parse: task_anchor_enabled=false 生效", p.task_anchor_enabled is False)

# --- 2. 手动重载机制 ---
cc._store.commit(
    parse_chat_config({"session_idle_reset_sec": 42, "proactive_interval_sec": 99, "history_message_limit": 5})
)
reloaded = load_chat_config()
check("重载: session_idle_reset_sec 生效", reloaded.session_idle_reset_sec == 42)
check("重载: proactive_interval_sec 生效", reloaded.proactive_interval_sec == 99)
check("重载: history_message_limit 生效", reloaded.history_message_limit == 5)
cc._store.commit(ChatConfig())
check("重载: 恢复默认后回到 10", load_chat_config().history_message_limit == 10)
check("重载: 恢复默认后 task_anchor_enabled=True", load_chat_config().task_anchor_enabled is True)

# --- 3. bot 延迟: 只认 known_bots, reply_delay_users 已删 ---
_orig_is_known_bot = ul.is_known_bot
ul.is_known_bot = lambda uid: uid == "90000001"
try:
    check("bot延迟: known_bot 命中", msg._is_reply_delayed("90000001") is True)
    check("bot延迟: 非 bot 不延迟", msg._is_reply_delayed("12345") is False)
finally:
    ul.is_known_bot = _orig_is_known_bot
_sig = inspect.signature(msg._is_reply_delayed)
check("bot延迟: 签名只收 user_id(无 adapter_name)", list(_sig.parameters) == ["user_id"], str(list(_sig.parameters)))

# --- 4. IM 巡查注册与闲置扫描分离 ---
try:
    from nonebot_plugin_apscheduler import scheduler as _sch

    from nonebot_plugin_harness_acp.tasks.proactive_activation import register_proactive_activation


    _before = len(_sch.get_jobs())
    register_proactive_activation()
    _after = len(_sch.get_jobs())
    check("IM 巡查固定 tick 注册(0 不早退)", _after == _before + 1, f"before={_before} after={_after}")
except Exception as _e:  # noqa: BLE001
    skip("IM 巡查注册器运行断言", f"调度器不可用: {type(_e).__name__}: {_e}")
check("ACP 启动自动注册闲置动作", not src_has_no("__init__.py", "register_idle_actions()"))

# --- 5. 消费端源码静态断言: 旧键零读点、新键读点到位 ---
check("三链: message_turns 无 plugin_config.agent_perception_buffer",
      src_has_no("handlers/message_turns.py", "plugin_config.agent_perception_buffer"))
check("三链: message 无 plugin_config.agent_keyword_soft_context",
      src_has_no("handlers/message.py", "plugin_config.agent_keyword_soft_context"))
check("三链: proactive 无 plugin_config.agent_proactive_max_messages",
      src_has_no("tasks/proactive_activation.py", "plugin_config.agent_proactive_max_messages"))
check("T1: 无 plugin_config.agent_session_idle_reset_sec",
      src_has_no("tasks/idle_actions.py", "plugin_config.agent_session_idle_reset_sec"))
check("proactive: 无 plugin_config.agent_proactive_interval_sec",
      src_has_no("tasks/proactive_activation.py", "plugin_config.agent_proactive_interval_sec"))
check("bot延迟: 无 plugin_config.agent_reply_delay_users",
      src_has_no("handlers/message.py", "plugin_config.agent_reply_delay_users"))
check("bot延迟: 无 plugin_config.agent_reply_delay_sec",
      src_has_no("handlers/message.py", "plugin_config.agent_reply_delay_sec"))
check("三链: proactive tick 现读 load_chat_config",
      "load_chat_config()" in (SRC / "tasks/proactive_activation.py").read_text(encoding="utf-8"))
check("闲置扫描每拍读取配置快照",
      "cfg = self._config_loader()" in (SRC / "tasks/idle_actions.py").read_text(encoding="utf-8"))

print()
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS" + (f" (skipped {len(SKIPS)})" if SKIPS else ""))
