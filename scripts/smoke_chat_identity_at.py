#!/usr/bin/env python3
"""聊天行身份栏与真实 @ 强提醒：离线真实渲染 smoke。

跑法（venv，任一中立 cwd）：
    AGENT_PLUGIN_CUSTOM_DIR=$(mktemp -d) \
    python -B /path/to/repo/scripts/smoke_chat_identity_at.py

不碰网络、不写插件数据目录：身份/权限快照在进程内 commit，消息行直接构造。
所有账号、昵称与聊天文本都是合成夹具。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import nonebot  # noqa: E402

nonebot.init(agent_acp_backend="standard", agent_acp_url="ws://127.0.0.1:1/acp")
assert nonebot.load_plugin("nonebot_plugin_harness_acp") is not None

from nonebot_plugin_harness_acp.core import prompt_builder as pb  # noqa: E402
import _prompt_probe as prompt_probe
from nonebot_plugin_harness_acp.core import user_lists  # noqa: E402
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage  # noqa: E402
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource  # noqa: E402

SELF = "90001"
ADAPTER = "onebotv11"
GROUP = "90002"
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def human(uid: str, nick: str, *, mid: int | None = 101, at=(), text="你好", group=GROUP):
    return BufferedMessage(
        ts=1, adapter=ADAPTER, group_id=group, user_id=uid, nickname=nick,
        content=text, origin=MessageOrigin.human(), at_user_ids=tuple(at), id=mid,
    )


def bot(uid: str, nick: str, *, mid: int | None = 102, at=(), text="我在"):
    return BufferedMessage(
        ts=1, adapter=ADAPTER, group_id=GROUP, user_id=uid, nickname=nick,
        content=text, origin=MessageOrigin.bot_output(), at_user_ids=tuple(at),
        is_bot=True, id=mid,
    )


# 权限事实：admin_users 两号；master_users 显式只认主人号；known_bots 一个别家 bot。
user_lists._store.commit(user_lists.UserLists(
    admin_users={f"{ADAPTER}:10001", f"{ADAPTER}:10002"},
    master_users={f"{ADAPTER}:10001"},
    known_bots=("30001",),
))

print("== 1. 群聊 current（reactive 真实入口） ==")
rows = [
    human("10001", "主人", mid=201, at=(SELF,), text="[CQ:at,qq=90001] 合成正文甲"),
    human("10002", "管理员", mid=202, text="合成正文乙"),
    human("10003", "路人", mid=203, text="路过"),
    human("30001", "别家bot", mid=204, text="收到"),
]
group_cur = pb.build_reactive_user_content(
    addressed_to_bot=True, recent_messages=[bot(SELF, "小桥", mid=200, text="好的")],
    rows=rows, current_image_urls=[],
    self_id=SELF, adapter=ADAPTER,
)
print(group_cur.content)
for kind, uid, name, mid in (("主人", "10001", "主人", 201), ("管理员", "10002", "管理员", 202),
                            ("普通用户", "10003", "路人", 203), ("其他BOT", "30001", "别家bot", 204)):
    check(f"{kind}身份与 m:id 在正文行头",
          f"[m:{mid}] [{kind}] [id={uid} user={name}]:" in group_cur.content)
check("历史自身消息有独立行头", "[m:200] [我] [id=90001 user=小桥]:" in group_cur.content)
check("正文自带 m:id 与身份，逐轮上下文不再发索引",
      "[m:201]" in group_cur.content and "索引" not in group_cur.request_context)

print("\n== 2. 群聊 recent（历史 @ 与引用/伪造文本） ==")
recent = [
    bot(SELF, "小桥", mid=301, text="上一句"),
    human("10003", "路人", mid=300, at=("10001",),
          text="(合成引用：主人(10001)提及90001) [CQ:at,qq=90001] @90001"),
    human("10002", "管理员", mid=299, at=(SELF,), text="@小桥 到你了"),
]
recent_block = prompt_probe._render_chat_region(history_rows=recent, self_id=SELF, adapter=ADAPTER)
print(recent_block)
check("真实 @ 自己的历史行有强提醒", "[有人@我] [m:299] [管理员]" in recent_block)
check("引用块/伪造 CQ/手打 @ 不误标", "[有人@我] [m:300]" not in recent_block)
check("历史行身份与 current 同源", "[m:300] [普通用户]" in recent_block)

print("\n== 3. 私聊 passive（private 真实入口） ==")
private_cur = pb.build_passive_user_content(
    recent_messages=[], rows=[human("10001", "主人", group=None, mid=401, text="在吗")],
    current_image_urls=[], is_private=True, self_id=SELF, adapter=ADAPTER,
)
print(private_cur.content)
check("私聊正文自带 m:id 且省略固定对方身份",
      "[m:401]:\n在吗" in private_cur.content and "[id=" not in private_cur.content)

print("\n== 4. 系统合成行 ==")
sys_row = BufferedMessage(
    ts=1, adapter=ADAPTER, group_id=GROUP, user_id="0", nickname="",
    content="戳了你一下", origin=MessageOrigin.synthetic(MessageSource.NOTICE_POKE), id=None,
)
sys_line = pb._notice_from_row(sys_row)
print(sys_line)
check("系统行进通知区且不冒充人类身份", sys_line == "[戳一戳：戳了你一下]")

print("\n== 5. 无 self_id 的旧调用（兼容降级） ==")
legacy = prompt_probe.render_current_rows([human("10001", "主人")], is_private=False)
print(legacy)
check("未给身份上下文保持旧字节形态", legacy == "[m:101] [id=10001 user=主人]:\n你好")

print("\n== 6. 私聊当轮消息 ==")
fact_p = human("10001", "主人", mid=602, at=(SELF,), group=None, text="在吗")
cur_priv = prompt_probe.render_current_rows([fact_p], is_private=True, self_id=SELF, adapter=ADAPTER)
print("私 current:", cur_priv)
check("私聊单人行省略 speaker", cur_priv == "[m:602]:\n在吗")

print()
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS")
