"""Live ACP approval registration, exact-token lookup and private admin notices.

Pending entries follow the lifetime of the live connection and permission
request, not the lifetime of a local file. Notifications are best-effort.
"""

from __future__ import annotations

import asyncio
import itertools
import re
import time
from dataclasses import dataclass, field

from nonebot import logger

from . import platform_compat, qqtpc_api
from .misc_config import load_misc_config, startup_command_prefix


def is_acp_approval_id(run_id: str) -> bool:
    return re.fullmatch(r"acp-[0-9a-f]{32}", run_id) is not None


def _approval_expiry_sec() -> int:
    """本条超时秒数(现读 misc_config 缓存)。与上游 gateway approvals.timeout 孪生,无同步机制。"""
    return load_misc_config().approval_expiry_sec


@dataclass
class PendingApproval:
    approval_id: int
    run_id: str
    adapter: str
    scope_desc: str
    command: str
    choices: list[str]
    is_private: bool = False
    group_id: str | None = None  # 应答路由(resolve_target 用)
    # Exact token for the live ACP permission.
    request_id: str = ""
    ts: float = field(default_factory=time.time)

    @property
    def expired(self) -> bool:
        return time.time() - self.ts > _approval_expiry_sec()


_pending: dict[int, PendingApproval] = {}
_seq = itertools.count(1)


# Serialize command lookup, response and removal.
answer_lock = asyncio.Lock()


def add_pending(
    *, run_id: str, adapter: str, scope_desc: str, command: str, choices: list[str],
    is_private: bool = False, group_id: str | None = None, request_id: str = "",
) -> PendingApproval:
    """登记一条挂起审批,返回条目(通知文本引用其序号)。"""
    entry = PendingApproval(
        approval_id=next(_seq), run_id=run_id, adapter=adapter,
        scope_desc=scope_desc, command=command, choices=choices,
        is_private=is_private, group_id=group_id, request_id=request_id,
    )
    _pending[entry.approval_id] = entry
    return entry


def peek_acp_permission(token: str) -> PendingApproval | None:
    """An ACP admin response is scoped to an exact live correlation token."""
    if not is_acp_approval_id(token):
        return None
    for entry in _pending.values():
        if entry.run_id == entry.request_id == token:
            if entry.expired:
                acknowledge(entry.approval_id)
                return None
            return entry
    return None


def peek_by_approval_id(approval_id: int) -> PendingApproval | None:
    """按审批短序号（如 #1）查找未过期的挂起审批。"""
    entry = _pending.get(approval_id)
    if entry is None:
        return None
    if entry.expired:
        acknowledge(entry.approval_id)
        return None
    return entry


def list_active_pending() -> list[PendingApproval]:
    """清理过期条目后按序号升序返回全部活跃挂起审批。"""
    drop_expired()
    return [entry for _, entry in sorted(_pending.items())]


def acknowledge(approval_id: int) -> None:
    """应答成功后删单(不存在的 id 安全 no-op)。"""
    _pending.pop(approval_id, None)


def settle_permission(*, run_id: str, request_id: str) -> None:
    """Remove only the exact local permission, with no await between lookup and removal."""
    for approval_id, entry in tuple(_pending.items()):
        if (entry.run_id, entry.request_id) == (run_id, request_id):
            del _pending[approval_id]


def pending_count() -> int:
    return len(_pending)


def drop_expired() -> int:
    """Remove expired local notices."""
    expired = [aid for aid, entry in _pending.items() if entry.expired]
    for aid in expired:
        del _pending[aid]
    return len(expired)


def _approve_prefix() -> str:
    """与 handlers.commands 注册前缀同源（启动期定型），通知里的命令必须能直接照抄执行。

    不能读 ``load_misc_config()`` 的实时快照：``/reload-config`` 会提交含新 bot_name
    的快照，而命令 matcher 在启动注册期已定型，重启前旧命令才是真正能执行的那条。
    """
    prefix = startup_command_prefix()
    return f"/{prefix} " if prefix else "/"


def build_admin_notice(entry: PendingApproval) -> str:
    """管理员私聊通知文本(纯函数,离线可测)。"""
    prefix = _approve_prefix()
    commands: list[str] = []
    hint = ""
    if entry.run_id == entry.request_id and is_acp_approval_id(entry.request_id):
        choice_set = set(entry.choices)
        aid = entry.approval_id
        if "answer" in choice_set:
            commands = [
                f"{prefix}allow #{aid} <JSON 对象>",
                f"{prefix}deny #{aid}",
            ]
        else:
            if "once" in choice_set or "session" in choice_set or "always" in choice_set:
                commands.append(f"{prefix}allow #{aid}")
            if "session" in choice_set or "always" in choice_set or len(choice_set) > 1:
                commands.append(f"{prefix}allow all")
            if "deny" in choice_set or "deny_all" in choice_set:
                commands.append(f"{prefix}deny #{aid}")
                commands.append(f"{prefix}deny all")
            if "session" in choice_set or "deny_all" in choice_set:
                hint = f"说明: #{aid} 仅本次，all 作用于本次会话 24h"
            elif commands:
                hint = f"说明: #{aid} 仅本次，all 作用于全部当前挂起"
    lines = [
        f"⚠️ 审批请求 #{entry.approval_id}",
        f"来源: {entry.scope_desc}",
        f"命令: {entry.command or '(无命令详情)'}",
    ]
    if commands:
        lines.append("回复以下命令：")
        lines.extend(commands)
    if hint:
        lines.append(hint)
    lines.append(f"(约 {_approval_expiry_sec()}s 不答自动超时拒绝)")
    return "\n".join(lines)


def admin_user_ids(admin_users: set[str], adapter_name: str) -> list[str]:
    """从 ``{adapter}:{user_id}`` 白名单里筛出当前会话域的管理员裸 id 列表。

    adapter 段按业务会话域比较——同一个 QQ 管理员写在 onebotv11 / milky / qqtpc
    任一条目下，在当前驱动下都命中；官方 QQ 与其它平台仍各自隔离。
    """
    from .session import composite_target_ids

    return composite_target_ids(admin_users, adapter_name)


def _send_adapter(bot, adapter_name: str | None) -> str:
    """真实发送 adapter：优先 bot 自身协议；取不到时回退会话身份标签。"""
    real = platform_compat.adapter_name_of(bot)
    if real and real != "unknown":
        return real
    return str(adapter_name or "")


async def notify_admins(*, bot, adapter_name: str, entry: PendingApproval, admin_users: set[str]) -> int:
    """给所有管理员发审批私聊通知,返回送达数。

    能不能发由**真实 bot** 的能力位 ``approval_notify`` 裁决(官方 QQ 恒 False,
    零平台调用);怎么发由 ``qqtpc_api.send_private_text`` 按真实 bot 协议选原语。
    管理员身份仍按 ``entry``/``adapter_name`` 的业务会话域筛——台账记的是到达
    时的 transport,协议切换后同域管理员照样命中。单个管理员发送失败不影响其余。
    """
    send_adapter = _send_adapter(bot, adapter_name)
    if not platform_compat.capabilities(send_adapter).approval_notify:
        logger.info(f"[ACP approval] 适配器 {send_adapter} 无审批私聊通知能力,跳过")
        return 0
    text = build_admin_notice(entry)
    sent = 0
    for uid in admin_user_ids(admin_users, adapter_name):
        try:
            await qqtpc_api.send_private_text(
                bot, adapter_name=send_adapter, user_id=uid, text=text
            )
            sent += 1
        except Exception as exc:
            logger.warning(f"[ACP approval] 审批通知发送失败 admin={uid}: {exc}")
    return sent
