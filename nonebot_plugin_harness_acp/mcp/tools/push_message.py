"""Deliver a proactive IM message to an authorized, routable target."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from nonebot import get_bot, logger
from pydantic import BaseModel, Field, field_validator, model_validator

from ...core.decision_contract import parse_reply_to
from ...core.inflight import make_inflight_key
from ...core.media_whitelist import is_image_path
from ...core.message_buffer import BufferedMessage
from ...core.message_origin import MessageOrigin
from ...core.outbound import (
    get_bot_nickname,
    send_result_history,
    send_result_sticker_count,
    send_text_with_media,
)
from ...core.reply_resolution import resolve_reply
from ...core.routing import CallerScope
from ...core.session import session_manager
from ..auth import PushContextError, validate_push_context

if TYPE_CHECKING:
    from ...core.message_buffer import MessageBuffer


class PushMessageInput(BaseModel):
    adapter: str = Field(..., description="Adapter name (lowercased), e.g. 'ob11'")
    group_id: str | None = Field(default=None, description="Group ID (mutually exclusive with user_id)")
    user_id: str | None = Field(
        default=None,
        description="Private-chat target user id (mutually exclusive with group_id; "
        "must be listed in private_allow / the admin set)",
    )
    text: str = Field(..., description="Reply text. Empty allowed only if image_urls non-empty. Mention people inline with `@QQ号` (ASCII digits, 5-12, e.g. `@10001 你那边呢`) — the plugin converts it in place into an At segment; nicknames, `@all` and other CQ codes stay literal. Poking is not a text marker: call the poke_user tool.")
    image_urls: list[str] = Field(default_factory=list, description="Image URLs")
    reply_to: str | None = Field(default=None, description="Optional message to quote, exactly m:<positive integer> from this chat")
    task_id: str | None = Field(default=None, description="Optional correlation field for the send log")

    @field_validator("reply_to")
    @classmethod
    def _reply_to_uses_unified_mid(cls, value: str | None) -> str | None:
        if value is not None and parse_reply_to(value) is None:
            raise ValueError("reply_to must be exactly m:<positive integer>")
        return value

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "PushMessageInput":
        if bool(self.group_id) == bool(self.user_id):
            raise ValueError("exactly one of group_id / user_id must be given")
        return self


class PushMessageResult(BaseModel):
    ok: bool
    error: str | None = None
    warning: str | None = None
    """部分投递:文本发出去了,但有 image_urls 无法投递(见 skipped_images)。"""

    skipped_images: list[str] = Field(default_factory=list)
    """被跳过的图片引用。bot 侧只能投递 http(s) 与 data: URL;主机本地路径取不到字节。"""

    note: str | None = None
    """送达回执或建议，不是错误。"""
    """Optional reference to acknowledged group text in an overlapping ACP execution."""


_SPOKEN_NOTE = "The proactive message was delivered to the group."
_PRIVATE_SPOKEN_NOTE = "The proactive message was delivered in private."

# bot 侧能真正投递的 scheme。本地路径不在其中:MCP 调用方与 Bot 可能不在同一台主机,
# 即使同机,按调用方给的任意路径去读文件也是一条不该开的洞。
_DELIVERABLE_PREFIXES = ("http://", "https://", "data:")


def _partition_image_urls(urls: list[str]) -> tuple[list[str], list[str]]:
    """拆成 (可投递, 需跳过)。"""
    ok: list[str] = []
    skipped: list[str] = []
    for u in urls:
        (ok if u.startswith(_DELIVERABLE_PREFIXES) else skipped).append(u)
    return ok, skipped


def _resolve_private_push(adapter: str, user_id: str, *, rate_limited: bool = True):
    """Apply the private target's rate limit and resolve its IM route."""
    # Delayed import: handlers depend on the MCP runtime singleton.
    from ...handlers import message_relay as _relay

    if rate_limited:
        denied = _relay._wake_rate_limited(adapter, "private", user_id)
        if denied is not None:
            logger.warning(f"[MCP push_message] 私聊直发被限频: {adapter}/{user_id}")
            return denied
    route = _relay._resolve_wake_route(adapter, "private", user_id)
    if isinstance(route, str):
        logger.warning(f"[MCP push_message] 私聊直发路由失败: {route}")
        return route
    bot, target = route
    return bot, target, str(getattr(bot, "self_id", "") or "")


@dataclass(frozen=True)
class ResolvedPushTarget:
    """一次出站目标的解析结果，供 push_message 与 send_file 共用。"""

    bot: Any
    target: Any
    bot_self_id: str
    target_id: str
    group_id: str
    is_private: bool


def resolve_push_target(
    *,
    adapter: str,
    group_id: str | None,
    user_id: str | None,
    active_sessions,
    bot_registry,
    scope: CallerScope | None,
    rate_limited: bool = True,
) -> tuple[ResolvedPushTarget | None, str | None]:
    """校验并解析出站目标（范围／活跃窗口／私聊白名单／路由）。

    返回 ``(target, None)`` 或 ``(None, 给调用方看的错误)``。push_message 与
    send_file 共用这一份判定；调用方只负责把错误包装成各自的 result 模型。
    ``rate_limited`` 只控制私聊主动下行的令牌桶：push_message 保持限频，
    send_file（当前会话内的文件交付）与回复通道一样不额外计费。
    """
    is_private = user_id is not None
    target_id: str = user_id or group_id or ""
    gid: str = "" if is_private else (group_id or "")

    now_ms = int(time.time() * 1000)
    try:
        validate_push_context(
            adapter=adapter,
            group_id=group_id,
            user_id=user_id,
            active_sessions=active_sessions,
            bot_registry=bot_registry,
            now_ms=now_ms,
            scope=scope,
        )
    except PushContextError as exc:
        logger.warning(f"[MCP outbound] context invalid: {exc}")
        return None, str(exc)

    if is_private:
        route = _resolve_private_push(adapter, target_id, rate_limited=rate_limited)
        if isinstance(route, str):
            return None, route
        bot, target, bot_self_id = route
    else:
        # 防御:即使 validate 通过了,这里二次 get 之间存在理论 TOCTOU 窗口
        # (registry 没 TTL,短期内不会自动 evict,但 python -O 下 assert 会被剥除,
        # 走 if 而非 assert 保错误面收敛在各自 result 里)
        entry = bot_registry.get(adapter, "group", gid)
        if entry is None:
            logger.warning(
                f"[MCP outbound] registry entry disappeared after context check: {adapter}/{gid}"
            )
            return None, f"bot registry entry not found: ({adapter}, {gid})"
        try:
            bot = get_bot(entry.bot_self_id)
        except (KeyError, ValueError) as exc:
            logger.warning(f"[MCP outbound] bot offline self_id={entry.bot_self_id}: {exc}")
            return None, f"bot offline: {entry.bot_self_id}"
        target = entry.target
        bot_self_id = entry.bot_self_id

    return ResolvedPushTarget(
        bot=bot, target=target, bot_self_id=bot_self_id,
        target_id=target_id, group_id=gid, is_private=is_private,
    ), None


async def push_message_impl(
    inp: PushMessageInput,
    *,
    active_sessions,
    bot_registry,
    scope: CallerScope | None,
    message_buffer: MessageBuffer | None = None,
) -> PushMessageResult:
    """scope 是调用方的可操作范围,**没有默认值**:漏传会是 TypeError 而不是静默放行。
    None = 认不出调用方,一律拒(见 auth.assert_scope_allows)。"""
    if not inp.text and not inp.image_urls:
        return PushMessageResult(ok=False, error="text and image_urls both empty")

    is_private = inp.user_id is not None
    # ACP owns the current reply; push_message is for proactive notices.
    from ... import mcp as _mcp

    key = make_inflight_key(inp.adapter, is_private, inp.user_id or "", inp.group_id)
    if _mcp.inflight is not None and _mcp.inflight.is_inflight(key):
        return PushMessageResult(
            ok=False,
            error="this target has a turn in progress; use the current turn for reply text",
            note="push_message is only for out-of-turn proactive notices.",
        )
    # 互斥校验(schema model_validator + validate_push_context 双层保证)确保
    # 私侧 user_id / 群侧 group_id 恰好一个非 None；目标解析与 send_file 共用。
    resolved, resolve_error = resolve_push_target(
        adapter=inp.adapter,
        group_id=inp.group_id,
        user_id=inp.user_id,
        active_sessions=active_sessions,
        bot_registry=bot_registry,
        scope=scope,
    )
    if resolved is None:
        return PushMessageResult(ok=False, error=resolve_error)
    bot = resolved.bot
    target = resolved.target
    bot_self_id = resolved.bot_self_id
    target_id = resolved.target_id
    gid = resolved.group_id
    # 私聊回写缓冲用发送前的时间快照；群侧在发送完成后另取 wall clock。
    now_ms = int(time.time() * 1000)

    # 无法投递的引用要在这里就摘掉并如实回报:直接交给 outbound 只会被静默跳过,
    # 调用方拿到 ok=true 以为图发了,用户却什么也没看到 —— agent 通常会因此重发一遍,
    # 于是群里出现两条一样的文本。
    deliverable, skipped = _partition_image_urls(inp.image_urls)
    warning: str | None = None
    if skipped:
        logger.warning(
            f"[MCP push_message] {len(skipped)} 个 image_urls 无法投递(需要 http(s)/data:): {[u[:80] for u in skipped]}"
        )
        warning = (
            f"{len(skipped)} image(s) were NOT delivered: only http(s):// and data: URLs can be sent. "
            "A local path on the Agent host is not an image URL the bot can fetch. To send a locally generated "
            "image from an active turn, put a MEDIA:<absolute path> tag inside the reply section instead — "
            "whitelisted local images are inlined and shipped as real image messages. "
            "Do not retry this push with the same path."
        )
        if any(not is_image_path(url) for url in skipped):
            warning += (
                " For a non-image file (zip/txt/md/…), call the send_file tool with absolute "
                "paths inside the bridge's allowlisted roots instead."
            )
    if not inp.text and not deliverable:
        return PushMessageResult(
            ok=False,
            error="nothing deliverable: text empty and all image_urls unsupported",
            warning=warning,
            skipped_images=skipped,
        )

    resolved_reply = resolve_reply(
        message_buffer,
        adapter=inp.adapter,
        group_id=None if is_private else gid,
        owner_user_id=target_id if is_private else None,
        reply_to=inp.reply_to,
        log_tag="MCP push_message",
    )
    def current_generation() -> int:
        return session_manager.get_delivery_generation(
            inp.adapter, is_private, target_id if is_private else '', inp.group_id,
        )

    generation = current_generation()
    receipt_ids = await send_text_with_media(
        bot=bot,
        target=target,
        text=inp.text,
        media_urls=deliverable,
        reply_qq_message_id=resolved_reply.qq_message_id if resolved_reply else None,
        reply_at_user_id=resolved_reply.reply_at_user_id if resolved_reply else None,
        adapter_name=inp.adapter,
    )
    primary_qq_message_id = getattr(receipt_ids, "primary_qq_message_id", None)
    logger.info(f"[MCP push_message] send adapter={inp.adapter} target={target_id} "
                f"ok={bool(receipt_ids)} task_id={inp.task_id!r}")
    if not receipt_ids:
        return PushMessageResult(ok=False, error="send failed (see nonebot log)", skipped_images=skipped)
    spoken_note = _PRIVATE_SPOKEN_NOTE if is_private else _SPOKEN_NOTE
    nickname = ''
    if message_buffer is not None and current_generation() == generation:
        nickname = await get_bot_nickname(bot)
    if current_generation() != generation:
        # Clear can race either the platform ACK or the nickname lookup. The
        # send already started; report success without retry or local effects.
        return PushMessageResult(ok=True, warning=warning, skipped_images=skipped, note=spoken_note)

    # 一个逻辑 m:id 只保存主回执，不假装能逐片寻址合并转发。
    if is_private:
        # 私侧无窗体系:无 mark_activity/touch/mark_bot_replied(都是群窗机制);
        # 只回写 buffer，形态与群侧同构（group_id=None 的自身条目）——
        # 防后续 turn 拉到历史时 LLM“以为自己没说”而重复作答。
        if message_buffer is not None:
            message_buffer.append(
                BufferedMessage(
                    ts=now_ms,
                    adapter=inp.adapter,
                    group_id=None,
                    user_id=bot_self_id,
                    # 与群侧回写同一约定:用平台账号名,别写字面 "Bot"。
                    nickname=nickname,
                    content=send_result_history(receipt_ids, inp.text),
                    origin=MessageOrigin.bot_output(),
                    image_urls=list(deliverable),
                    is_bot=True,
                    qq_message_id=primary_qq_message_id,
                    private_owner_id=inp.user_id,
                )
            )
        return PushMessageResult(
            ok=True, warning=warning, skipped_images=skipped, note=_PRIVATE_SPOKEN_NOTE
        )

    # T1 活动基准:LLM 主动发话也算活动,防止“agent 长任务期间只 push 不说话”
    # 被空闲重置误判。群级标记,share_group / per-user 两种会话形态一起覆盖。
    session_manager.mark_activity_group(inp.adapter, gid)

    # 滑动续期。注:用 send 前的 now_ms 而非 send 后的 wall clock,
    # 慢 send(图片上传等)情况下 TTL 续期会比 wall clock 略短(<10s 量级,
    # 300s TTL 下可忽略)。如未来需要精确续期,在此重新读 time.time()。
    active_sessions.touch(inp.adapter, gid, now_ms=now_ms)

    # 标记群窗活动；IM 历史由下方 buffer 写入。
    if not active_sessions.mark_bot_replied(
        inp.adapter, gid, now_ms=now_ms, media_count=len(deliverable) + send_result_sticker_count(receipt_ids), text=inp.text
    ):
        logger.warning(
            f"[MCP push_message] mark_bot_replied landed nowhere: no active session "
            f"for {inp.adapter}/{gid}"
        )
    if message_buffer is not None:
        message_buffer.append(
            BufferedMessage(
                ts=now_ms,
                adapter=inp.adapter,
                group_id=gid,
                user_id=bot_self_id,
                # 与 reactive 回写同一约定:用平台账号名,别写字面 "Bot" —— 那行会
                # 进下一轮 <recent_messages>,角色名不叫 Bot 时读起来像另一个 bot。
                nickname=nickname,
                content=send_result_history(receipt_ids, inp.text),
                origin=MessageOrigin.bot_output(),
                image_urls=list(deliverable),
                is_bot=True,
                qq_message_id=primary_qq_message_id,
            )
        )
    return PushMessageResult(ok=True, warning=warning, skipped_images=skipped, note=_SPOKEN_NOTE)
