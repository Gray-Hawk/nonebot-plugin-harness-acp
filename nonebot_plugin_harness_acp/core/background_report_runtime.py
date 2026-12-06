"""只读后台任务的会话归属。"""

from __future__ import annotations

import re
from typing import Any, Iterable

from .session import LOCAL_SESSION_PREFIX, normalize_domain_tag, session_domain


# 历史键只在外部任务登记的读侧匹配，不参与生成会话键。
BACKGROUND_READ_PREFIXES = (LOCAL_SESSION_PREFIX, "hermes")


def parse_session_key(
    origin_session_id: str, *, prefixes: Iterable[str] = BACKGROUND_READ_PREFIXES
) -> dict[str, Any] | None:
    """解析 ``{prefix}-{adapter|domain}+{scope}+{target}[-gN]`` 会话键语法。

    只解析持久会话键的身份字段，不解析实际投递路由。QQTPC 的 ``qqtpc``
    是业务会话域，不是 adapter。
    """
    joined = "|".join(re.escape(prefix) for prefix in prefixes if prefix)
    if not joined or not origin_session_id:
        return None
    match = re.fullmatch(
        rf"(?:{joined})-(?P<adapter>[^+]+)\+(?P<scope>private|group)\+"
        r"(?P<target>[^+]+?)(?:-g\d+)?",
        origin_session_id,
    )
    if match is None:
        return None
    is_private = match.group("scope") == "private"
    target = match.group("target")
    if not target:
        return None
    return {
        "adapter": match.group("adapter"),
        "is_private": is_private,
        "user_id": target if is_private else None,
        "group_id": None if is_private else target,
    }


def platform_family(adapter_tag: str | None) -> str:
    """会话键里的 adapter/域标签 → **平台族**（身份归属的唯一平台维度）。

    当前部署 QQ 侧两条链路：QQTPC（OneBot v11/v12、Milky、icqq 的统一会话域）与
    官方 QQ。transport 名不是身份——同一群的 ``onebotv11`` / ``milky`` /
    ``qqtpc`` 都归 ``qqtpc`` 一族。只有已登记的 QQTPC transport 归一；其它
    adapter 各属自己的平台族，不会被 QQTPC 查询串域。
    """
    from . import platform_compat

    tag = normalize_domain_tag(adapter_tag)
    if platform_compat.is_official_qq(tag):
        return platform_compat.OFFICIAL_QQ_ADAPTER
    return session_domain(tag)


def conversation_identity(
    adapter: str | None, is_private: bool, user_id, group_id
) -> tuple[str, str, str] | None:
    """调用方会话 → ``(平台族, scope, target)``；缺目标标识返回 None。"""
    target = str(user_id or "") if is_private else str(group_id or "")
    if not target:
        return None
    return (platform_family(adapter), "private" if is_private else "group", target)


def report_identity(
    origin_session_id: str, *, prefixes: Iterable[str] = BACKGROUND_READ_PREFIXES
) -> tuple[str, str, str] | None:
    """已登记/持久化的 session key → ``(平台族, scope, target)``。

    仅接受 ``parse_session_key`` 认得的会话键；不在 ``prefixes`` 中的
    命名空间不匹配。
    """
    parsed = parse_session_key(origin_session_id, prefixes=prefixes)
    if parsed is None:
        return None
    return (
        platform_family(parsed["adapter"]),
        "private" if parsed["is_private"] else "group",
        str(parsed["user_id"] if parsed["is_private"] else parsed["group_id"]),
    )


def identity_matches(
    origin_session_id: str,
    identity: tuple[str, str, str] | None,
    *,
    prefixes: Iterable[str] = BACKGROUND_READ_PREFIXES,
) -> bool:
    """``origin_session_id`` 是否属于该会话身份（同一平台族+scope+target）。"""
    if identity is None:
        return False
    return report_identity(origin_session_id, prefixes=prefixes) == identity
