"""Semantic notice dispatch: synthesize an input or enrich an attachment."""
from __future__ import annotations

import time

import nonebot_plugin_alconna as alconna
from nonebot import logger, on_notice
from nonebot.adapters import Bot, Event

from .. import mcp as _mcp
from ..core import qqtpc_api
from ..core.chat_config import load_chat_config
from ..core.fault_breaker import group_fault_breaker
from ..core.message_origin import MessageSource
from ..utils import check_isolation, get_adapter_name
from .message import route_synthesized_input

notice_handler = on_notice(priority=1, block=False)


def _now_ms() -> int:
    return int(time.time() * 1000)


@notice_handler.handle()
async def dispatch(bot: Bot, event: Event):
    notice = qqtpc_api.decode_notice(bot, event)
    if isinstance(notice, qqtpc_api.AttachmentNotice):
        if (store := _mcp.message_store) is not None:
            qqtpc_api.record_attachment_notice(store, notice)
        return
    if isinstance(notice, qqtpc_api.PokeNotice):
        source = MessageSource.NOTICE_POKE
        addressed = True
    elif isinstance(notice, qqtpc_api.MemberJoinNotice) and load_chat_config().greet_on_join:
        source = MessageSource.NOTICE_JOIN
        addressed = False
    else:
        return
    user_id, group_id = notice.user_id, notice.group_id
    if user_id == str(bot.self_id):
        return
    adapter_name = get_adapter_name(bot)
    target = _build_target(adapter_name=adapter_name, user_id=user_id, group_id=group_id)
    if not check_isolation(event, target):
        return
    if group_id and group_fault_breaker.is_tripped():
        logger.debug(
            f"[ACP notice] skip group={group_id} while group_fault_breaker is tripped"
        )
        return
    nickname = await _resolve_nickname(
        bot, adapter_name=adapter_name, user_id=user_id, group_id=group_id
    )
    speaker = f"{nickname}({user_id})"
    text = f"[poke] {speaker} 戳了你一下" if addressed else f"[event=member_join] {speaker} 加入了群"
    await route_synthesized_input(
        bot=bot,
        target=target,
        adapter_name=adapter_name,
        user_id=user_id,
        group_id=group_id,
        nickname=nickname,
        text=text,
        source=source,
        addressed_to_bot=addressed,
        allow_passive=addressed,
        now_ms=_now_ms(),
    )


# 昵称解析短 TTL 缓存(本部署补丁):戳一戳/入群事件此前每次都实时打 API
# (no_cache=True),刷屏/入群潮时调用放大。TTL 内同一 (adapter, 群, 用户) 复用结果;
# 失败回退不落缓存,下次事件自然重试。
_NICKNAME_TTL_S = 300.0
_NICKNAME_CACHE_MAX = 512
_nickname_cache: dict[tuple[str, str, str], tuple[str, float]] = {}


async def _resolve_nickname(
    bot: Bot, *, adapter_name: str, user_id: str, group_id: str | None
):
    """按协议取群名片/昵称(见 ``core/qqtpc_api.resolve_display_name``),失败回退 user_id。"""
    key = (adapter_name, str(group_id) if group_id else "", user_id)
    now = time.monotonic()
    cached = _nickname_cache.get(key)
    if cached is not None and cached[1] > now:
        return cached[0]
    try:
        nickname = await qqtpc_api.resolve_display_name(
            bot, adapter_name=adapter_name, user_id=user_id, group_id=group_id
        )
    except Exception as e:
        logger.debug(f"[ACP notice] nickname resolve failed for {user_id}: {e}")
        return user_id
    if not nickname:
        return user_id
    if len(_nickname_cache) >= _NICKNAME_CACHE_MAX:
        for k in [k for k, (_n, exp) in _nickname_cache.items() if exp <= now]:
            _nickname_cache.pop(k, None)
        if len(_nickname_cache) >= _NICKNAME_CACHE_MAX:
            for k in list(_nickname_cache)[: _NICKNAME_CACHE_MAX // 4]:
                _nickname_cache.pop(k, None)
    _nickname_cache[key] = (nickname, now + _NICKNAME_TTL_S)
    return nickname


def _build_target(*, adapter_name: str, user_id: str, group_id: str | None):
    """构造 alconna.Target——notice handler 不在 alconna 消息上下文里,要自己造。"""
    if group_id:
        return alconna.Target(id=group_id, private=False, adapter=adapter_name)
    return alconna.Target(id=user_id, private=True, adapter=adapter_name)
