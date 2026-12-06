"""list_active_sessions: 列出所有活跃群。"""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from ...core.routing import CallerScope


class ListActiveSessionsInput(BaseModel):
    adapter: str | None = Field(default=None, description="筛选适配器,None 返回所有")


class ActiveSessionView(BaseModel):
    adapter: str
    group_id: str
    triggered_by: str
    started_at: int = Field(..., description="Unix timestamp (ms)")
    last_active_at: int = Field(..., description="Unix timestamp (ms)")
    expires_at: int = Field(..., description="Unix timestamp (ms); only unexpired sessions are returned")


class ListActiveSessionsResult(BaseModel):
    sessions: list[ActiveSessionView]


async def list_active_sessions_impl(
    inp: ListActiveSessionsInput,
    *,
    active_sessions,
    scope: CallerScope | None,
    now_ms: int | None = None,
) -> ListActiveSessionsResult:
    """列出未过期的活跃 session。

    `ActiveSessionManager.list()` 本身不做 TTL 过滤(它是裸 dict 扫描);
    Task 16 的 cron sweep_expired 周期性清理(默认 30s/次),意味着 list 与 sweep
    之间存在最长 30s 的“陈旧条目”窗口。本工具在工具层主动按 `is_alive_with_lease` 过滤，
    避免把已过期但尚未被定时清理的会话返回给调用方；实际 push_message 校验还会额外检查路由与范围。反过来同样重要：正在跑
    长 turn 的群带着 turn 租约(窗口不判过期),这里必须跟着算活的,否则 Agent 会
    被告知"窗口关了"、而 push_message 其实正接受这个群。

    `now_ms` 参数主要用于测试注入;生产调用走 `time.time()`。
    """
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    rows = active_sessions.list(adapter=inp.adapter)
    from ...core.session import session_manager

    def _display_adapter(session) -> str:
        # 窗口 identity 是业务会话域；展示/后续工具调用的 adapter 必须是当前真实驱动。
        resolved = session_manager.resolve_adapter_for_domain(
            session.adapter, False, "", session.group_id
        )
        return resolved or session.adapter

    views = [
        ActiveSessionView(
            adapter=_display_adapter(r),
            group_id=r.group_id,
            triggered_by=r.triggered_by,
            started_at=r.started_at,
            last_active_at=r.last_active_at,
            expires_at=r.expires_at,
        )
        for r in rows
        # 这是发现工具,越权目标**过滤**掉而不是报错:调用方只该看见自己名下的群,
        # 别群的 triggered_by 本身就是不该外流的信息。
        # scope=None(认不出调用方)过滤掉一切。
        # 本部署补丁: 租约改 key 级,判活换管理器口径(TTL+租约)
        if active_sessions.is_alive_with_lease(r.adapter, r.group_id, now_ms) and scope is not None and scope.allows(r.adapter, r.group_id)
    ]
    return ListActiveSessionsResult(sessions=views)
