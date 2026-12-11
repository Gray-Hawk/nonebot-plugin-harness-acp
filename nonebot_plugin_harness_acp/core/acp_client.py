"""ACP chat entry point."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
import functools
from typing import Any, Literal

from nonebot import logger

from ..config import acp_backend, plugin_config
from .approvals import is_acp_approval_id
from .chat_result import ChatResult as ChatResult

UserContent = str | list[dict[str, Any]]
ApprovalCallback = Callable[[dict], Awaitable[None]]


def preview_raw(text: str, *, head: int = 220, tail: int = 220) -> str:
    """给日志用的回复预览:**头尾都取**,中间省略。

    只取头部难以排查末尾截断或闭合标记缺失的问题。先切片再转义:内联大图时 text 是 MB 级,
    反过来做会白拷一遍整串。
    """
    if not text:
        return ""

    def _esc(s: str) -> str:
        return s.replace("\n", "\\n").replace("\r", "\\r")

    if len(text) <= head + tail:
        return _esc(text)
    return f"{_esc(text[:head])}…[省略 {len(text) - head - tail} 字符]…{_esc(text[-tail:])}"


class _SessionKeyMutex:
    """按 session key 的进程内互斥:给同一业务会话的 ACP 请求串行使用。

    * 条目在最后一个使用者退出时删除——clear 频繁换代不会让锁表无界增长,
      也不需要定期清理;
    * 每批并发用一个自己的 ``asyncio.Lock``,不跨事件循环复用绑定在旧循环上的锁;
    * 等待发生在客户端入口,handler 的 inflight 槽与既有排队链照原样工作,不需要
      新消息队列,也不改 Bot/_refire。
    """

    def __init__(self) -> None:
        self._slots: dict[str, list] = {}

    @asynccontextmanager
    async def hold(self, key: str):
        slot = self._slots.get(key)
        if slot is None:
            slot = [asyncio.Lock(), 0]
            self._slots[key] = slot
        slot[1] += 1
        try:
            async with slot[0]:
                yield
        finally:
            slot[1] -= 1
            if slot[1] <= 0 and self._slots.get(key) is slot:
                del self._slots[key]

_session_mutex = _SessionKeyMutex()


def _serialized_per_session(method):
    """把公共方法的整个调用按 ``session_key`` 串行(装饰器,不动函数体缩进)。"""

    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        key = kwargs.get("session_key")
        if not isinstance(key, str) or not key:
            return await method(self, *args, **kwargs)
        async with _session_mutex.hold(key):
            return await method(self, *args, **kwargs)

    return wrapper


class ACPClient:
    def __init__(self) -> None:
        self._acp_host = None

    def _get_acp_host(self):
        if self._acp_host is None:
            from .acp.host import ProductionHost

            self._acp_host = ProductionHost(plugin_config)
        return self._acp_host

    async def close_acp(self) -> None:
        if self._acp_host is not None:
            await self._acp_host.close()
            self._acp_host = None

    async def cancel_acp(self, session_key: str) -> bool:
        return self._acp_host is not None and await self._acp_host.cancel_current(session_key)

    async def steer_acp(self, session_key: str, content: UserContent) -> bool:
        """向在跑 ACP 会话中途插入消息（绕过单会话串行锁，仅在适配器声明 steer 时生效）。"""
        if self._acp_host is None:
            return False
        return await self._acp_host.steer(session_key, content)

    async def clear_acp_session(self, session_key: str, *, cancel: bool) -> bool:
        if self._acp_host is None:
            return True  # No process-local attachment; do not connect just to clear.
        return await self._acp_host.candidate.clear_session(session_key, cancel=cancel)

    @_serialized_per_session
    async def idle_acp(self, *, session_key: str, action: Literal['compress', 'keepalive'],
                       is_current: Callable[[], bool], reminder: str = '') -> None:
        from .acp.candidate import CandidateRefusal

        if self._acp_host is None or not is_current():
            raise CandidateRefusal('没有当前可用的 ACP 会话')
        await self._acp_host.candidate.idle_turn(session_key, action, reminder=reminder, is_current=is_current)

    @_serialized_per_session
    async def chat(
        self,
        *,
        text: str,
        image_urls: list[str] | None = None,
        session_key: str,
        user_id: str,
        group_id: str | None,
        adapter_name: str,
        is_private: bool,
        mode: Literal["reactive", "passive"] = "passive",
        expect_structured: bool = False,
        user_content_override: UserContent | None = None,
        bot_self_id: str | None = None,
        approval_callback: "ApprovalCallback | None" = None,
        delivery_generation: int | None = None,
        source_event_id: str | None = None,
        activity_callback: Callable[[], None] | None = None,
        acp_prompt_blocks: list[dict] | None = None,
        acp_message_id: str | None = None,
        acp_project_policy: bool = False,
        acp_memory_block: str = "",
        acp_turn_context: dict[str, str] | None = None,

        acp_native_command: str | None = None,
        acp_relay_parent: str | None = None,
        stream_callback=None,
    ) -> ChatResult:
        """Submit one serialized ACP turn; configuration errors never open a transport."""
        try:
            acp_backend(plugin_config)
        except ValueError as exc:
            logger.error(f'[ACP] {exc}')
            return ChatResult(raw_text='', parse_failed=True, parse_failed_reason=str(exc), is_local_refusal=True)

        if user_content_override is not None:
            content: Any = user_content_override
        else:
            cur_imgs = image_urls or []
            if not cur_imgs:
                content = text
            else:
                parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
                for u in cur_imgs:
                    parts.append({"type": "image_url", "image_url": {"url": u}})
                content = parts

        from .. import mcp as _mcp

        host = self._get_acp_host()
        with host.candidate.reserve_chat(session_key) as lifetime:
            result = await host.chat(
                tracker=_mcp.delivery_ledger, session_key=session_key, content=content,
                prompt_blocks=acp_prompt_blocks,
                scope=dict(adapter=adapter_name, is_private=is_private, user_id=user_id, group_id=group_id,
                           bot_self_id=bot_self_id, mode=mode, expect_structured=expect_structured,
                           delivery_generation=delivery_generation, source_event_id=source_event_id),
                approval_callback=approval_callback, activity_callback=activity_callback,
                project_policy=acp_project_policy,
                memory_block=acp_memory_block,
                **({'turn_context': acp_turn_context} if acp_turn_context else {}),

                memory_ingest=bool((acp_message_id or acp_native_command)
                                   and getattr(plugin_config, 'agent_memory_enabled', False)),
                **({'native_command': acp_native_command} if acp_native_command else {}),
                **({'relay_parent': acp_relay_parent} if acp_relay_parent else {}),
                **({'stream_callback': stream_callback} if stream_callback is not None else {}),
            )
            if lifetime.retired:
                # Includes RPC failures before the Candidate took ownership.
                return ChatResult(
                    raw_text='', parse_failed=True, is_interrupted=True,
                    run_id=result.run_id, streamed_decisions=result.streamed_decisions,
                )
            return result


    async def respond_approval(self, *, run_id: str, choice: str,
                               request_id: str = "") -> tuple[bool, str]:
        """Only the live ACP owner can accept an approval token."""
        if not is_acp_approval_id(run_id) or self._acp_host is None:
            return False, "没有该 ACP 挂起审批"
        return self._acp_host.respond(run_id, request_id, choice)

    async def health_check(self) -> bool:
        """Probe the configured ACP connection without submitting a turn."""
        return await self._get_acp_host().health_check()

acp_client = ACPClient()
