"""Build ACP turns and deliver their terminal replies through the NB outbox."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from time import monotonic

from nonebot import logger
from nonebot.adapters import (
    Bot,
    Event,
)

from .. import mcp as _mcp  # lazy access to runtime singletons
from ..config import plugin_config, resolve_custom_dir
from ..core.active_session import (
    ActiveSession,
    AnchorRecord,
    Participant,
)
from ..core.approvals import admin_user_ids
from ..core.bg_tasks import spawn_bg_task
from ..core.group_profile import build_group_profile_block
from ..core import identity
from ..core import platform_compat

from ..core.acp_client import (
    ChatResult,
    acp_client,
    preview_raw,
)
from ..core.image_inline import (
    inline_gif_frames,
    inline_image_frames,
)
from ..core.media_config import load_media_config
from ..core.delivery_ledger import make_scope_key
from ..core.inflight import make_inflight_key
from ..core import delivery_plan
from ..core.delivery_plan import TerminalPlanError
from ..core.message_buffer import (
    BufferedMessage,
    build_media_address_index,
)
from ..core.message_origin import MessageOrigin
from ..core import task_notes
from ..core import user_lists
from ..core import control_intent
from ..core.chat_config import load_chat_config
from ..core.fault_breaker import (
    format_private_fault_reply,
    group_fault_breaker,
    is_circuit_breaking_fault,
    is_opaque_upstream_failure,
    notify_masters_fault,
)
from ..core.misc_config import load_misc_config
from ..core.outbound import (
    get_bot_nickname,
    send_local_files,
    send_result_history,
    send_result_sticker_count,
    send_text_with_media,
)
from ..core.reply_resolution import resolve_reply

from ..core.prompt_builder import (
    QuoteContext,
    build_passive_user_content,
    build_reactive_user_content,
    split_unpushed_messages,
)
from ..core.steer_seen import _steer_seen_filter

from ..core.session import session_domain, session_manager
from ..utils import strict_master_allowed
from .message_media import (
    _absent_media_note,
    _collect_inline_image_urls,
    _label_groups,
)
from .message_ingress import (
    _is_blacklisted,
    _now_ms,
)
from .message_perception import UNSPECIFIED_TRIGGER

_PARTIAL_STREAM_INTERRUPTED_NOTICE = "连接意外中断，本轮未完成且未自动重发，请直接发下一句继续"


async def _send_partial_stream_interrupted_notice(
    *,
    bot: Any,
    target: Any,
    adapter_name: str,
    misc_cfg: Any,
    delivery_generation: int,
    is_private: bool,
    user_id: str,
    group_id: str | None,
    mode: str,
) -> None:
    """本轮已流式发过部分内容后中途发生传输中断：补发一句显式中断提醒。

    保留 ``transport_error_fallback_text`` 置空即静默的逃生口，并校验
    ``delivery_generation`` 防跨 ``/clear`` 串代；发送失败（例如 NB 正在停机）仅记日志。
    """
    if not getattr(misc_cfg, "transport_error_fallback_text", ""):
        return
    if delivery_generation != _current_delivery_generation(adapter_name, is_private, user_id, group_id):
        return
    try:
        await send_text_with_media(
            bot=bot,
            target=target,
            text=_PARTIAL_STREAM_INTERRUPTED_NOTICE,
            media_urls=[],
            adapter_name=adapter_name,
        )
    except Exception:
        logger.warning(
            f"[ACP {mode}] 部分流式中断提醒发送失败 (group={group_id} is_private={is_private})",
            exc_info=True,
        )


async def _handle_transport_fault(
    *,
    result: ChatResult,
    bot: Any,
    target: Any,
    adapter_name: str,
    is_private: bool,
    user_id: str,
    group_id: str | None,
    delivery_generation: int,
) -> bool:
    """处理结构性故障／限额熔断与显式主人脱敏报错原文。

    返回 True 表示本次错误已由熔断告警链处理（调用方无需再发通用兜底文本）。
    临时繁忙、请求过多与单次超时返回 False，保持原有静默／兜底策略。
    """
    code = getattr(result, "transport_error_code", None)
    detail = str(getattr(result, "transport_error_detail", "") or "")
    if not is_circuit_breaking_fault(code, detail):
        if not (is_opaque_upstream_failure(code, detail) and group_fault_breaker.record_opaque_failure()):
            return False
    first_trip = group_fault_breaker.trip(
        adapter_name=adapter_name,
        group_id=None if is_private else group_id,
        error_code=code,
        error_detail=detail,
    )
    logger.warning(
        f"[ACP fault] 触发上游故障熔断 (first_trip={first_trip} is_private={is_private} "
        f"group={group_id} code={code})"
    )
    if not is_private:
        if first_trip:
            await notify_masters_fault(
                bot=bot,
                adapter_name=adapter_name,
                group_id=group_id,
                error_code=code,
                error_detail=detail,
            )
        return True
    if not strict_master_allowed(adapter_name, user_id):
        return False
    if delivery_generation != _current_delivery_generation(adapter_name, True, user_id, group_id):
        return True
    reply_text = format_private_fault_reply(
        first_trip=first_trip,
        error_code=code,
        error_detail=detail,
    )
    try:
        await send_text_with_media(
            bot=bot,
            target=target,
            text=reply_text,
            media_urls=[],
            adapter_name=adapter_name,
        )
    except Exception as exc:
        logger.warning(f"[ACP fault] 私聊故障原文发送失败 (user={user_id}): {exc}")
    return True


async def _maybe_auto_recover_group_fault(
    *,
    bot: Any,
    target: Any,
    adapter_name: str,
    is_private: bool,
    user_id: str,
    group_id: str | None,
    delivery_generation: int,
) -> None:
    """显式主人在私聊跑通一轮正常对话后，自动解除群聊故障熔断并附带恢复提醒。"""
    group_fault_breaker.note_success()
    if not is_private or not group_fault_breaker.is_tripped():
        return
    if not strict_master_allowed(adapter_name, user_id):
        return
    if not group_fault_breaker.reset():
        return
    logger.info(f"[ACP fault] 主人私聊恢复正常对话，已自动解除群聊故障熔断 (user={user_id})")
    if delivery_generation != _current_delivery_generation(adapter_name, True, user_id, group_id):
        return
    try:
        await send_text_with_media(
            bot=bot,
            target=target,
            text="【熔断解除】私聊已恢复正常对话，已自动重新开启群聊激活～",
            media_urls=[],
            adapter_name=adapter_name,
        )
    except Exception as exc:
        logger.warning(f"[ACP fault] 熔断自动恢复提醒发送失败 (user={user_id}): {exc}")


def _build_quote_context(
    adapter_name: str,
    is_private: bool,
    user_id: str,
    group_id: str | None,
    rows,
) -> QuoteContext:
    """本轮引用改写所需事实：压缩下界、推送水位、本轮号集合、被引消息媒体号。

    全部取自会话状态与消息库，不新增第二套状态；边界未知时 floor 为 None，
    渲染层据此一律回退完整引文。
    """
    floor = session_manager.get_context_floor(
        adapter_name, user_id, group_id, is_private=is_private
    )
    watermark = session_manager.get_push_watermark(
        adapter_name, user_id, group_id, is_private=is_private
    )
    rows = list(rows)
    current_ids = frozenset(r.id for r in rows if r.id is not None)
    quoted_ids = sorted({r.reply_to_msg_id for r in rows if r.reply_to_msg_id is not None})
    media: dict[int, str] = {}
    store = _mcp.message_store
    if quoted_ids and store is not None:
        media = store.quoted_media_facts(
            adapter_name, group_id, quoted_ids,
            owner_user_id=user_id if is_private else None,
        )
    return QuoteContext(
        floor_msg_id=floor,
        push_watermark=watermark,
        current_msg_ids=current_ids,
        quoted_media=media,
    )


def _memory_service():
    from ..memory.service import memory_service
    return memory_service


def _cross_scope_recall_params(service, *, adapter_name, is_private, user_id, group_id, scope):
    """跨域召回开启时，为当前发言者装配同平台域下的非隐私召回范围。

    返回 ``(extra_shareable_scopes, cross_scope_subject_id)``：
    - 开关关闭（默认）或缺少发言者 ID 时返回 ``((), None)``，保持严格单域隔离；
    - 开关打开时，任意用户在任意群聊或私聊发言均可带入本人名下的 ``shareable`` 记忆：
      1) 同平台域内其它群聊／私聊中 ``subject_id == f"u:{user_id}"`` 且 ``visibility == "shareable"``；
      2) 发言者本人私聊域（若不同于当前域）中 ``visibility == "shareable"`` 且归属本人或未挂他人的事实。
    红线由召回层二次校验与索引过滤双重锁死：任何 ``private`` 事实与他人事实一律拦截。
    """
    uid = str(user_id or "").strip()
    if not uid:
        return (), None
    if not getattr(getattr(service, 'config', None), 'cross_scope_enabled', False):
        return (), None
    cross_subject = f'u:{uid}'
    private_scope = make_scope_key(adapter_name, True, uid, None)
    extra = (private_scope,) if private_scope and private_scope != scope else ()
    return extra, cross_subject


async def _recall_memory(text, *, adapter_name, is_private, user_id, group_id, natural):
    text = text.strip()
    if not natural or not text or not getattr(plugin_config, 'agent_memory_enabled', False):
        return ''
    service = _memory_service()
    if not service.started:
        return ''
    scope = make_scope_key(adapter_name, is_private, user_id, group_id)
    extra, cross_subject = _cross_scope_recall_params(
        service,
        adapter_name=adapter_name,
        is_private=is_private,
        user_id=user_id,
        group_id=group_id,
        scope=scope,
    )
    try:
        # 跨域关闭时不传额外参数：老服务替身与单域调用路径保持逐字节兼容。
        if extra or cross_subject:
            block = await service.recall_block(
                text,
                scope=scope,
                extra_shareable_scopes=extra,
                cross_scope_subject_id=cross_subject,
            )
        else:
            block = await service.recall_block(text, scope=scope)
        return block if isinstance(block, str) else ''
    except Exception as exc:
        logger.warning(f'[ACP] Memory recall unavailable ({type(exc).__name__})')
        return ''


async def _pull_memory_sources(service, scope, sources, current):
    from ..memory.acp_sources import CurrentSource

    for key, source in sources:
        if not current():
            break
        try:
            await service.ingest_session(key, logical_scope=scope, source=CurrentSource(source, current))
        except Exception as exc:
            logger.warning(f'[ACP] Memory ingest unavailable ({type(exc).__name__})')


_MEMORY_BATCH_THRESHOLD = 300
_MEMORY_FLUSH_TIMEOUT_SEC = 60.0
_memory_flushing: set[str] = set()


def _resolve_memory_after_id(service, key: str, scope: str) -> int:
    """取本会话与本业务域跨世代已提交游标的最大值；未启动或桩对象安全回落 0。"""
    getter = getattr(service, 'get_cursor_row_id', None)
    session_cursor = getter(key) if callable(getter) else None
    scope_getter = getattr(service, 'get_scope_cursor_row_id', None)
    scope_cursor = scope_getter(scope) if callable(scope_getter) else None
    return max(
        session_cursor if isinstance(session_cursor, int) else 0,
        scope_cursor if isinstance(scope_cursor, int) else 0,
    )


async def flush_scope_memory(
    *,
    session_key: str,
    adapter_name: str,
    is_private: bool,
    user_id: str,
    group_id: str | None,
    min_messages: int = 1,
    upto_id: int | None = None,
    current_guard=None,
    extra_sources=(),
    timeout_sec: float | None = None,
) -> bool:
    """按游标增量提炼本 scope 未归档消息；可由 /clear、/compact、自动压缩与攒批共用。

    同步快路径：当记忆关闭、服务未启动或未达门槛条数时零 await 立即返回 False，
    保证 /clear 在无待提炼消息时同步推进世代，不引入额外事件循环让出。
    """
    if not getattr(plugin_config, 'agent_memory_enabled', False):
        return False
    service = _memory_service()
    if not service.started:
        return False
    scope = make_scope_key(adapter_name, is_private, user_id, group_id)
    store = _mcp.message_store
    key = f'nb-transcript:{session_key}' if session_key else ''

    if extra_sources:
        guard = current_guard if current_guard is not None else (lambda: True)
        work = _pull_memory_sources(service, scope, extra_sources, guard)
        try:
            if timeout_sec is not None:
                await asyncio.wait_for(work, timeout=timeout_sec)
            else:
                await work
        except asyncio.TimeoutError:
            logger.warning(f'[ACP] Memory flush timed out after {timeout_sec}s (scope={scope})')
            return False
        except Exception as exc:
            logger.warning(f'[ACP] Memory flush unavailable ({type(exc).__name__})')
            return False
        if store is not None and key and hasattr(service, 'advance_cursor_only'):
            after_id = _resolve_memory_after_id(service, key, scope)
            max_id = store.max_message_id(
                adapter_name,
                None if is_private else group_id,
                owner_user_id=user_id if is_private else None,
            )
            if max_id is not None and max_id > after_id:
                try:
                    await service.advance_cursor_only(key, logical_scope=scope, last_row_id=max_id)
                except Exception as exc:
                    logger.warning(f'[ACP] Memory cursor sync unavailable ({type(exc).__name__})')
        return True

    if store is None or not key or key in _memory_flushing:
        return False
    after_id = _resolve_memory_after_id(service, key, scope)
    if upto_id is not None and upto_id <= after_id:
        return False
    count = store.count_scope_rows_after(
        adapter_name,
        None if is_private else group_id,
        owner_user_id=user_id if is_private else None,
        after_id=after_id,
        upto_id=upto_id,
    )
    if count <= 0 or count < min_messages:
        return False

    from ..memory.acp_sources import CurrentSource, scope_batch_rows

    source, max_row_id, _raw_count = scope_batch_rows(
        store,
        key=key,
        adapter=adapter_name,
        is_private=is_private,
        user_id=user_id,
        group_id=group_id,
        after_id=after_id,
        upto_id=upto_id,
    )
    if max_row_id is None:
        return False

    _memory_flushing.add(key)
    try:
        if source is None:
            advance = getattr(service, 'advance_cursor_only', None)
            if callable(advance):
                coro = advance(key, logical_scope=scope, last_row_id=max_row_id)
                if timeout_sec is not None:
                    await asyncio.wait_for(coro, timeout=timeout_sec)
                else:
                    await coro
            return True
        wrapped = CurrentSource(source, current_guard) if current_guard is not None else source
        coro = service.ingest_session(key, logical_scope=scope, source=wrapped)
        if timeout_sec is not None:
            await asyncio.wait_for(coro, timeout=timeout_sec)
        else:
            await coro
        return True
    except asyncio.TimeoutError:
        logger.warning(f'[ACP] Memory flush timed out after {timeout_sec}s (scope={scope} key={key})')
        return False
    except Exception as exc:
        logger.warning(f'[ACP] Memory flush unavailable ({type(exc).__name__})')
        return False
    finally:
        _memory_flushing.discard(key)


def _schedule_memory_ingest(
    *,
    result,
    natural,
    scope,
    message_id=None,
    adapter_name: str | None = None,
    is_private: bool | None = None,
    user_id: str | None = None,
    group_id: str | None = None,
):
    if not natural or not getattr(plugin_config, 'agent_memory_enabled', False):
        return
    tracker = _mcp.delivery_ledger
    run_id = result.run_id
    if not run_id or tracker is None or not (service := _memory_service()).started:
        return

    def current():
        return tracker.is_delivery_current(run_id, include_suppressed=True)

    try:
        row = tracker.get_delivery(run_id)
        if row is None or row['scope_key'] != scope or not current():
            return
        sources = result.acp_memory_sources
        if sources:
            spawn_bg_task(_pull_memory_sources(service, scope, sources, current), name='acp-memory-ingest')
            return
        if row['transport'] != 'standard':
            return
        session_key = row['session_key']
        if adapter_name is not None and is_private is not None and user_id is not None:
            store = _mcp.message_store
            key = f'nb-transcript:{session_key}'
            if store is None or key in _memory_flushing:
                return
            auto_compacted = bool(getattr(result, 'auto_compacted', False))
            threshold = 1 if auto_compacted else _MEMORY_BATCH_THRESHOLD
            after_id = _resolve_memory_after_id(service, key, scope)
            pending_count = store.count_scope_rows_after(
                adapter_name,
                None if is_private else group_id,
                owner_user_id=user_id if is_private else None,
                after_id=after_id,
            )
            if pending_count < threshold:
                return
            spawn_bg_task(
                flush_scope_memory(
                    session_key=session_key,
                    adapter_name=adapter_name,
                    is_private=is_private,
                    user_id=user_id,
                    group_id=group_id,
                    min_messages=threshold,
                    current_guard=current,
                ),
                name='acp-memory-ingest',
            )
            return
        from ..memory.acp_sources import committed_rows
        key = f"nb-transcript:{session_key}"
        if source := committed_rows(_mcp.message_store, key, scope, message_id):
            spawn_bg_task(_pull_memory_sources(service, scope, ((key, source),), current), name='acp-memory-ingest')
    except Exception as exc:
        logger.warning(f'[ACP] Memory ingest could not be queued ({type(exc).__name__})')


def _turn_context_kwargs(rendered):
    # 逐轮事实各走自己的 wire 字段：时钟只投影 request_context 的标题行一次。
    # recentReferences 只保留在配置与宿主 4 字段白名单里；本轮不再产生该类内容。
    clock = getattr(rendered, 'request_context', '').partition('\n\n')[0]
    fields = {'taskNotes': getattr(rendered, 'task_notes', ''),
              'pinnedTasks': getattr(rendered, 'pinned_tasks', ''),
              'requestClock': clock,
              'contextNotices': getattr(rendered, 'context_notices', ''),
              'closingReminder': getattr(rendered, 'closing_reminder', '')}
    context = {key: text for key, text in fields.items() if text}
    return {'acp_turn_context': context} if context else {}


def _speaker_name_resolver(adapter_name: str):
    """当前与历史行共用的发言者正主名 resolver。

    身份事实只有一份:custom_dir 下的 memory/<adapter>/identities.csv。配置目录
    优先,而且只要配置目录里的这张表**已经有条目**,它就是唯一权威源——表里缺某个
    用户就是“没有这条事实”,返回 None,绝不拿别的目录里同名账号的旧名字补上
    (那会把上一个目录/上一个配置的身份带进当前呈递)。

    只有整张表都还不存在/没有条目时(定制目录搬迁、预览环境未重新初始化配置),
    才沿用本进程刚加载过的同一适配器身份表:身份事实仍是同一份表,不新建档案、
    不猜身份。当前与历史行共用这一份接线,避免同一个用户
    在不同呈递通道里一段有正主名、一段没有。
    """
    custom_dir = resolve_custom_dir()

    def resolve(user_id: str) -> str | None:
        name = identity.resolve_display_name(custom_dir, adapter_name, user_id)
        if name:
            return name
        if identity.has_identity_entries(custom_dir, adapter_name):
            # 当前权威表已经有条目:缺这一行就是没有事实,不跨目录借。
            return None
        for alt in identity.loaded_identity_dirs(adapter_name):
            if custom_dir is not None and str(alt) == str(custom_dir):
                continue
            name = identity.resolve_display_name(alt, adapter_name, user_id)
            if name:
                return name
        return None

    return resolve


def _filter_current_rows(recent: list[BufferedMessage], current_rows) -> list[BufferedMessage]:
    """Rows rendered in the current batch must not appear twice."""
    ids = {row.id for row in (current_rows or ()) if row.id is not None}
    return [row for row in recent if row.id not in ids] if ids else recent


def _quote_anchor_starter(adapter_name: str, group_id: str, message_id) -> str | None:
    """Shared windows do not make native reply numbers interchangeable."""
    sessions, store = _mcp.active_sessions, _mcp.message_store
    if sessions is None or store is None or message_id is None:
        return None
    if (session := sessions.get(adapter_name, group_id)) is None:
        return None
    for anchor in (session.anchor_master, session.anchor_guest):
        if anchor is None or not anchor.m_id or anchor.msg_id is None or str(anchor.msg_id) != str(message_id):
            continue
        if store.get_message_owners([anchor.m_id]).get(anchor.m_id) == (adapter_name, group_id):
            return anchor.commissioner_id
    return None


def _current_delivery_generation(adapter_name, is_private, user_id, group_id):
    """旧测试/外部包装可替换 session_manager；缺新 getter 时保持无 token 兼容。"""
    getter = getattr(session_manager, "get_delivery_generation", None)
    if getter is None:
        return None
    return getter(adapter_name, is_private, user_id, group_id)


async def _dispatch_chat(
    *,
    bot: Bot,
    event: Event,
    target,
    adapter_name: str,
    user_id: str,
    nickname: str | None,
    group_id: str | None,
    msg_text: str,
    image_urls: list[str],
    sticker_urls: list[str],
    is_direct: bool,
    addressed_to_bot: bool,
    now_ms: int,
    ephemeral: bool = False,
    context_limit: int | None = None,
    replied_msg_id=None,
    # 拆批 fragments 序列:防抖合并后的有序完整碎片,
    # None=无拆批信息(旧路径单行)。
    fragments=None,
    delivery_generation: int | None = None,
    trigger_db_id=UNSPECIFIED_TRIGGER,
):
    """passive/reactive 分叉(原 handle_message 末段,防抖批抽出以便
    防抖到期后与防抖关闭路径共用同一 dispatch)。"""
    if not target.private and group_fault_breaker.is_tripped():
        logger.debug(
            f"[ACP skip] group_fault_breaker_tripped at dispatch "
            f"adapter={adapter_name} group={group_id} user={user_id}"
        )
        return
    if delivery_generation is None:
        # 合成/旧调用没有入场章时在 dispatch 补盖；真人消息在 message.py 更早盖章。
        delivery_generation = _current_delivery_generation(
            adapter_name, target.private, user_id, group_id
        )
    trigger = {"trigger_db_id": trigger_db_id} if trigger_db_id is not UNSPECIFIED_TRIGGER else {}
    if target.private:
        await _handle_passive_path(
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            user_id=user_id,
            nickname=nickname,
            group_id=group_id,
            delivery_generation=delivery_generation,
            text=msg_text,
            image_urls=image_urls,
            sticker_urls=sticker_urls,
            is_private=target.private,
            now_ms=now_ms,
            event_msg_id=platform_compat.platform_message_id(
                event, adapter_name=adapter_name
            ),
            origin=MessageOrigin.human(),
            rows=fragments,
            **trigger,
        )
        return

    # 群聊 + 活跃态启用 → reactive 决策
    await _handle_reactive_path(
        bot=bot,
        target=target,
        adapter_name=adapter_name,
        user_id=user_id,
        nickname=nickname,
        group_id=group_id,
        delivery_generation=delivery_generation,
        text=msg_text,
        image_urls=image_urls,
        sticker_urls=sticker_urls,
        is_direct=is_direct,
        addressed_to_bot=addressed_to_bot,
        now_ms=now_ms,
        event_msg_id=platform_compat.platform_message_id(event, adapter_name=adapter_name),
        origin=MessageOrigin.human(),
        # keyword-soft 窗口外命中:跑无窗口临时 turn(不开窗);窗口内则正常跑,
        # 两种都推 N1 条上下文(不用续发轮裁剪)。
        ephemeral=ephemeral,
        context_limit=context_limit,
        replied_msg_id=replied_msg_id,
        rows=fragments,
        **trigger,
    )

async def _chat_with_activity(**chat_kwargs) -> ChatResult:
    """Submit once, recording ACP turn start, progress, and exit activity."""
    def _mark(*, force: bool = True) -> None:
        session_manager.mark_activity(
            chat_kwargs["adapter_name"],
            chat_kwargs["is_private"],
            chat_kwargs["user_id"],
            chat_kwargs.get("group_id"),
            force=force,
        )

    chat_kwargs["activity_callback"] = lambda: _mark(force=False)
    _mark()
    result = None
    try:
        result = await acp_client.chat(**chat_kwargs)
        return result
    finally:
        if result is not None and getattr(result, "is_stale_generation", False):
            # 提交前取消没有真实 run。撤销入场时打开的闲置动作资格，避免空会话触发后续闲置动作；下一次真实 chat 会重新武装。
            session_manager.disarm_idle(
                chat_kwargs["adapter_name"],
                chat_kwargs["is_private"],
                chat_kwargs["user_id"],
                chat_kwargs.get("group_id"),
            )
        else:
            # 正常完成、失败结果与异常出口都留下最后状态。
            _mark()

def _delivery_identity(result) -> tuple[object, str | None]:
    """Locate the NB-owned delivery observation, if the turn has one."""
    return getattr(_mcp, "delivery_ledger", None), getattr(result, "run_id", None)


def _settle(result, expected_state: str, reason: str) -> None:
    """业务销账:把本轮不发送的事实落到台账;未入账 run 安全无操作。"""
    tracker, run_id = _delivery_identity(result)
    delivery_plan.settle_expected(tracker=tracker, run_id=run_id, expected_state=expected_state, reason=reason)


def _fail_terminal(result, mode: str, group_id: str | None) -> None:
    reason = result.parse_failed_reason or "parse_failed"
    logger.error(f"[ACP {mode}] ACP terminal refused, no output (group={group_id} reason={reason!r})")
    _settle(result, "failed", reason)


def _observed_terminal_contexts(result, pairs, *, mode: str, group_id: str | None):
    tracker, run_id = _delivery_identity(result)
    try:
        return delivery_plan.observed_batch_contexts(
            tracker=tracker, run_id=run_id, units=[unit for _, unit in pairs],
        )
    except TerminalPlanError as exc:
        logger.error(f"[ACP {mode}] ACP plan mismatch; no send (group={group_id} delivery={run_id}): {exc}")
        _settle(result, "failed", "terminal_plan_failed")
        return None


def _history_component(index: int) -> str:
    return f"history:{index}"


def _batch_file_prefix(index: int) -> str:
    return f"{index}:"


def _skip_projected_component(result, component_id: str) -> None:
    tracker, run_id = _delivery_identity(result)
    if tracker is not None and run_id:
        try:
            tracker.mark_component_not_required(run_id=run_id, component_id=component_id)
        except Exception as exc:
            logger.warning(f"[NB delivery] Could not settle projected component {run_id}/{component_id}: {exc}")


async def _send_terminal_primary(result, index, unit, *, delivery, **kwargs):
    if not unit['body'] and not unit['media_urls'] and unit['file_paths']:
        # A file card has its own receipt. There is neither a text send nor a text history row.
        _skip_projected_component(result, delivery.component_id)
        _skip_projected_component(result, _history_component(index))
        return None
    return await send_text_with_media(text=unit['body'], media_urls=unit['media_urls'], delivery=delivery, **kwargs)


def _mark_history_component(
    tracker, run_id: str | None, sent, *, wrote_history: bool, component_id: str
) -> None:
    """history 组件回执：写库的记 sent，本就不写历史的记免发。"""
    if tracker is None or not run_id or not sent:
        return
    try:
        if wrote_history:
            tracker.mark_component_sent(
                run_id=run_id, component_id=component_id,
                msg_ids=list(getattr(sent, "msg_ids", []) or []),
            )
        else:
            tracker.mark_component_not_required(run_id=run_id, component_id=component_id)
    except Exception as exc:
        logger.warning(f"[NB delivery] history 组件回执失败 run={run_id}: {exc}")


def _finish_history(result, sent, *, wrote_history: bool, component_id: str) -> None:
    """Record the history receipt for this reply unit."""
    if not sent:
        return
    tracker, run_id = _delivery_identity(result)
    _mark_history_component(
        tracker, run_id, sent, wrote_history=wrote_history, component_id=component_id,
    )


def _finalize_delivery(result) -> None:
    """Mark the live plan complete when its components are terminal."""
    tracker, run_id = _delivery_identity(result)
    if tracker is None or not run_id:
        return
    try:
        tracker.mark_delivery_terminal(run_id)
    except Exception as exc:
        logger.warning(f"[ACP delivery] 交付收尾失败 id={run_id}: {exc}")


def _turn_system_kwargs(kind, **kwargs):
    from ..core.acp import prompt_blocks

    project = prompt_blocks.passive if kind == "passive" else prompt_blocks.reactive
    return {"acp_prompt_blocks": project(**kwargs), "acp_project_policy": True}


def _turn_input_kwargs(rows, *, adapter, group_id, user_id=None):
    from ..core.acp.authority import message_id

    identity = message_id(_mcp.message_store, rows, adapter=adapter, group_id=group_id, owner_user_id=user_id)
    return {"acp_message_id": identity}


class _SegmentPacer:
    """从上一段实际发送完成计时，不重复计算回执后的处理耗时。"""

    def __init__(self, interval, is_current):
        self.interval = interval
        self.is_current = is_current
        self.completed_at = None

    async def before_segment(self):
        if not self.is_current():
            return False
        if self.interval > 0 and self.completed_at is not None:
            remaining = self.completed_at + self.interval - monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
        return self.is_current()

    def sent(self):
        self.completed_at = monotonic()


def _build_stream_deliverer(
    *,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    is_private: bool,
    delivery_generation: int,
    fb_key: str,
    deferred_relay: list,
    suppresses_feedback: bool,
    self_nickname: str | None = None,
    log_tag: str = "ACP live",
):
    """构造单轮流式即时投递回调（prepare 同步落账／deliver 串行外发／state 终态去重）。

    - prepare(decision, run_id)：段落刚闭合即同步增量落账（append_stream_unit），
      失败直接抛出让 StreamDeliveryQueue 停用即时发送并回退终态统一交付；
    - deliver(decision, run_id)：在串行队列中走同一套 primary/files/history/feedback 发送，
      不执行开窗／收窗／任务锚等轮级控制（留给终态按完整决策顺序统一执行）；
    - state：sent_any / outcomes / last_sent_at，供终态去重与衔接条间节流。
    """
    from types import SimpleNamespace

    state: dict = {"sent_any": False, "outcomes": {}, "last_sent_at": None}
    prepared: dict[int, tuple[int, object]] = {}
    key = make_inflight_key(adapter_name, is_private, user_id, group_id)

    def delivery_is_current() -> bool:
        return delivery_generation == _current_delivery_generation(
            adapter_name, is_private, user_id, group_id,
        )

    def prepare(decision: dict, run_id: str) -> None:
        if not delivery_is_current():
            raise delivery_plan.TerminalPlanError("delivery generation stale before stream prepare")
        pairs = delivery_plan.units_from_decisions([decision])
        if pairs:
            prepared[id(decision)] = delivery_plan.append_stream_unit(
                tracker=_mcp.delivery_ledger, run_id=run_id, unit=pairs[0][1],
            )

    def set_busy(busy: bool) -> None:
        inflight = getattr(_mcp, "inflight", None)
        if inflight is not None:
            inflight.set_reply_batch_busy(key, busy)

    async def on_drained() -> None:
        from .message_relay import _release_acp_batch_inputs

        try:
            await _release_acp_batch_inputs(key, adapter_name, is_private, user_id, group_id)
        except Exception:
            logger.warning("[ACP] 发送批后 steer 释放失败，输入留在原接力槽", exc_info=True)

    async def deliver(decision: dict, run_id: str) -> None:
        if not delivery_is_current():
            return
        pairs = delivery_plan.units_from_decisions([decision])
        if not pairs:
            return
        _, unit = pairs[0]
        entry = prepared.pop(id(decision), None)
        if entry is None:
            entry = delivery_plan.append_stream_unit(
                tracker=_mcp.delivery_ledger, run_id=run_id, unit=unit,
            )
        index, delivery = entry
        body = unit["body"]
        media_urls = list(unit["media_urls"])
        file_paths = list(unit["file_paths"])
        resolved_reply = resolve_reply(
            _mcp.message_buffer,
            adapter=adapter_name,
            group_id=None if is_private else group_id,
            owner_user_id=user_id if is_private else None,
            reply_to=control_intent.control_value(decision, "reply_to"),
            log_tag=log_tag,
        )
        run_ref = SimpleNamespace(run_id=run_id)
        sent = await _send_terminal_primary(
            run_ref, index, unit,
            bot=bot, target=target,
            reply_qq_message_id=resolved_reply.qq_message_id if resolved_reply else None,
            reply_at_user_id=resolved_reply.reply_at_user_id if resolved_reply else None,
            adapter_name=adapter_name,
            delivery=delivery,
        )
        if not delivery_is_current():
            return
        files = await send_local_files(
            bot=bot, target=target, file_paths=file_paths, adapter_name=adapter_name,
            component_prefix=_batch_file_prefix(index), delivery=delivery,
        )
        if not delivery_is_current():
            return
        if sent or files:
            state["sent_any"] = True
            state["last_sent_at"] = monotonic()
        wrote_history = False
        if sent and _mcp.message_buffer is not None:
            buffered_content = send_result_history(sent, body)
            if media_urls:
                buffered_content = f"{buffered_content} [图片]".strip()
            bot_nick = self_nickname if self_nickname is not None else await get_bot_nickname(bot)
            if not delivery_is_current():
                return
            _mcp.message_buffer.append(
                BufferedMessage(
                    ts=_now_ms(),
                    adapter=adapter_name,
                    group_id=None if is_private else group_id,
                    user_id=str(bot.self_id),
                    nickname=bot_nick,
                    content=buffered_content,
                    origin=MessageOrigin.bot_output(),
                    image_urls=[],
                    is_bot=True,
                    qq_message_id=getattr(sent, "primary_qq_message_id", None),
                    private_owner_id=user_id if is_private else None,
                )
            )
            wrote_history = True
        _mark_history_component(
            _mcp.delivery_ledger, run_id, sent,
            wrote_history=wrote_history,
            component_id=_history_component(index),
        )
        if sent and not is_private and group_id is not None and _mcp.active_sessions is not None:
            reply_now = _now_ms()
            _mcp.active_sessions.touch(adapter_name, group_id, now_ms=reply_now)
            _mcp.active_sessions.mark_bot_replied(
                adapter_name, group_id, now_ms=reply_now,
                media_count=len(media_urls) + send_result_sticker_count(sent),
                text=body,
            )
        if sent:
            await _post_send_feedback(
                key=fb_key, reply_text=body, bot=bot, target=target,
                adapter_name=adapter_name, user_id=user_id, group_id=group_id,
                is_private=is_private,
                suppress_recursion=suppresses_feedback,
                not_final=bool((decision or {}).get("not_final")),
                deferred_relay=deferred_relay if getattr(sent, "msg_ids", None) else None,
            )
        state["outcomes"][id(decision)] = ("sent" if (sent or files) else "failed", sent)
        logger.info(
            f"[{log_tag}] 即时发送第{index}份 adapter={adapter_name} "
            f"group={group_id} private={is_private} ok={bool(sent or files)} "
            f"text_len={len(body)} media={len(media_urls)} files={len(file_paths)}"
        )

    setattr(deliver, "prepare", prepare)
    setattr(deliver, "set_busy", set_busy)
    setattr(deliver, "on_drained", on_drained)
    setattr(deliver, "interval_sec", load_chat_config().reply_segment_interval_sec)
    setattr(deliver, "clock", lambda: monotonic())
    setattr(deliver, "sleep", lambda seconds: asyncio.sleep(seconds))
    return deliver, state


async def run_native_slash(*, bot, target, client, route, session_key, source_event_id, text, name):
    adapter, private, user, group = route
    generation = _current_delivery_generation(*route)
    is_compact = name in ('compact', 'compress')
    inflight_key = make_inflight_key(*route)
    inflight = _mcp.inflight
    gate_held = False
    if is_compact and inflight is not None and hasattr(inflight, 'enter_maintenance_gate'):
        inflight.enter_maintenance_gate(inflight_key, now_ms=_now_ms())
        gate_held = True
    try:
        result = await client.chat(
            text=text, session_key=session_key, bot_self_id=str(bot.self_id),
            adapter_name=adapter, is_private=private, user_id=user, group_id=group,
            expect_structured=True, acp_native_command=name, delivery_generation=generation,
            source_event_id=source_event_id,
        )
        if (result.is_interrupted or result.is_stale_generation
                or generation != _current_delivery_generation(*route)):
            return
        if result.parse_failed:
            await send_text_with_media(bot=bot, target=target, adapter_name=adapter, media_urls=[],
                                       text=result.user_notice or 'ACP 命令失败或结果未确认；不会自动重试。')
            return
        if is_compact:
            await flush_scope_memory(
                session_key=session_key,
                adapter_name=adapter,
                is_private=private,
                user_id=user,
                group_id=group,
                min_messages=1,
                current_guard=lambda: generation == _current_delivery_generation(*route),
                extra_sources=result.acp_memory_sources,
                timeout_sec=_MEMORY_FLUSH_TIMEOUT_SEC,
            )
        else:
            _schedule_memory_ingest(
                result=result, natural=True, scope=make_scope_key(*route),
                adapter_name=adapter, is_private=private, user_id=user, group_id=group,
            )
        pairs = delivery_plan.units_from_decisions(result.terminal_decisions)
        if not pairs:
            _settle(result, 'silent', 'empty_output')
            return
        contexts = _observed_terminal_contexts(result, pairs, mode='native_slash', group_id=group)
        if contexts is None:
            return
        pacer = _SegmentPacer(load_chat_config().reply_segment_interval_sec,
                              lambda: generation == _current_delivery_generation(*route))
        for index, ((_, unit), delivery) in enumerate(zip(pairs, contexts, strict=True)):
            if not await pacer.before_segment():
                return
            sent = await _send_terminal_primary(result, index, unit, bot=bot, target=target,
                                                adapter_name=adapter, delivery=delivery)
            if not pacer.is_current():
                return
            if sent:
                pacer.sent()
            _finish_history(result, sent, wrote_history=False, component_id=_history_component(index))
            files = await send_local_files(bot=bot, target=target, file_paths=list(unit['file_paths']), adapter_name=adapter,
                                          component_prefix=_batch_file_prefix(index), delivery=delivery)
            if not pacer.is_current():
                return
            if files:
                pacer.sent()
        _finalize_delivery(result)
    finally:
        if gate_held and inflight is not None:
            pending = inflight.exit_maintenance_gate(inflight_key)
            if pending is not None:
                _spawn_pending_refire(inflight_key, pending, depth=1)


async def _finish_relay(result, deferred_relay, *, key, delivery_generation=None, **route):
    """Schedule at most one follow-up for a current, observed delivery."""
    tracker, run_id = _delivery_identity(result)
    if (not deferred_relay or tracker is None or not run_id or delivery_generation is None
            or not tracker.is_delivery_current(run_id)):
        return
    if delivery_generation != _current_delivery_generation(
            route['adapter_name'], route['is_private'], route['user_id'], route['group_id']):
        return
    # An explicit rule can override the generic not_final instruction in the batch.
    tag, prompt = next((item for item in deferred_relay if item[0] != 'relay:not_final'), deferred_relay[0])
    await _fire_continuation(key=key, tag=tag, prompt=prompt, delivery_generation=delivery_generation,
                             relay_parent=run_id, **route)


async def _run_passive_turn(
    *,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    text: str,
    image_urls: list[str],
    sticker_urls: list[str] | None = None,
    is_private: bool,
    now_ms: int,
    current_buffered: BufferedMessage | None = None,
    # 拆批 fragments 序列：有序完整碎片；None 表示单行回退路径。
    current_rows=None,
):
    """Submit a passive ACP turn and deliver its observed terminal units."""
    misc_cfg = load_misc_config()
    session_key = session_manager.get_session_key(
        adapter_name=adapter_name,
        is_private=is_private,
        user_id=user_id,
        group_id=group_id,
    )
    delivery_generation = (
        current_buffered.delivery_generation
        if current_buffered is not None and current_buffered.delivery_generation is not None
        else _current_delivery_generation(adapter_name, is_private, user_id, group_id)
    )
    source_event_id = current_buffered.source_event_id if current_buffered is not None else None


    # 群聊被动回退路径补充尚未推送的旁观历史；before_ts=now_ms 排除当前事件刚写入的
    # 消息避免重复。私聊不在此处注入群历史（由会话上下文承载）；历史与触发批一起进
    # user content 的聊天消息区域，按既有 push watermark 增量推进，翻轮不重推。
    recent: list[BufferedMessage] = []
    recent_full: list[BufferedMessage] = []
    new_watermark: int | None = None
    if not is_private and group_id and _mcp.message_buffer is not None:
        recent_full = list(
            _mcp.message_buffer.get_recent(
                adapter=adapter_name,
                group_id=group_id,
                limit=load_chat_config().history_message_limit,
                before_ts=now_ms,
            )
        )
        recent, new_watermark = split_unpushed_messages(
            recent_full,
            session_manager.get_push_watermark(adapter_name, user_id, group_id),
        )

    recent = _filter_current_rows(recent, current_rows)
    recent = _steer_seen_filter(make_inflight_key(adapter_name, is_private, user_id, group_id), recent)

    # 本部署补丁:计算记忆根路径,用于路由提示动态跟随配置
    _custom_dir = resolve_custom_dir()
    _memory_root = (
        str(_custom_dir / "memory" / session_domain(adapter_name)) if _custom_dir else None
    )
    # 身份表：发言者标签正主名注释，custom_dir 不可用/查不到都静默 None
    _name_resolver = _speaker_name_resolver(adapter_name)
    system_kwargs = _turn_system_kwargs(
        "passive",
        adapter=adapter_name,
        is_private=is_private,
        user_id=user_id,
        group_id=group_id,
        private_decision=True,
        # 群记忆外挂:群档案注入块(私聊 group_id=None 内部静默跳过)
        profile_block=build_group_profile_block(adapter_name, group_id),
        # 本部署补丁:传入功能开关,私聊时启用则注入简化版路由提示
        group_profile_enabled=misc_cfg.group_profile_enabled,
        memory_root=_memory_root,
    )
    # 图片内联成 data: URL 再出站:上游对 http(s) URL 是纯透传,交出去就把可达性
    # 赌在 provider 出网与 URL 时效上,且部分 provider 形态会静默丢图。
    # 三模式改造:私聊维持无条件内联;群聊 passive 与 reactive 同走
    # media_config 三模式(窗口=recent;passive 无 addressed 概念,按 True 传——
    # 群聊 passive 只在显式触发时被调用,等价于已被 @)。
    media_cfg = load_media_config()
    # 媒体寻址:窗口行 + 当前行建 url→(kind,m:id,idx) 反向映射,内联收集照旧走 url,
    # 收集完按 url 贴号(规划书 §8)。passive 的 recent 排除了当前消息,故单独拼当前行;
    # B 方案:当前行直接吃触发条目(构造时已凭 event 领得 db 真 id),不再偷看 buffer
    # 尾部(接力场景尾部≠当前消息必错标)。无号合成条目也保留给统一呈递器；
    # 只有媒体寻址索引在下方过滤无号行，不再把整条身份与媒体清单一起丢掉。
    current_row = current_buffered
    render_rows = list(current_rows or ([current_row] if current_row is not None else []))
    addressable_current_rows = [r for r in render_rows if r.id is not None]
    label_index = build_media_address_index(list(recent_full) + addressable_current_rows)
    input_kwargs = _turn_input_kwargs(render_rows, adapter=adapter_name, group_id=group_id,
                                      user_id=user_id if is_private else None)
    if is_private:
        inline_urls = list(image_urls)
    else:
        inline_urls = _collect_inline_image_urls(
            media_cfg,
            window_msgs=recent_full,
            current_image_urls=image_urls,
            current_user_id=user_id,
            addressed_to_bot=True,
            self_id=str(bot.self_id),
        )
    inlined = await inline_image_frames(inline_urls, cfg=media_cfg) if inline_urls else []
    # 动图抽帧:表情走专用通道,返回 (url, 帧组)(动图多帧/静态单帧),
    # 帧组结构自配对防张冠李戴(见 image_inline.inline_gif_frames docstring)。
    sticker_inlined = (
        await inline_gif_frames(sticker_urls or [], cfg=media_cfg)
        if media_cfg.sticker_vision_enabled
        else []
    )
    # 缺席补占位:请求内联但整组缺席的当前消息媒体,在其号上补“(图#k 加载失败)”(§8)。
    absent_note = _absent_media_note(
        label_index,
        requested=list(image_urls) + list(sticker_urls or []),
        succeeded=[u for u, _ in inlined] + [u for u, _ in sticker_inlined],
    )
    # 呈递正文只从 rows 派生；text 形参保留给日志/兼容调用，不再成为第二事实源。
    passive_text = "\n".join(row.content for row in render_rows if row.content) or " "
    if absent_note:
        passive_text = f"{passive_text} {absent_note}".strip()
    if len(render_rows) == 1:
        render_rows[0] = replace(render_rows[0], content=passive_text)
    elif absent_note and render_rows:
        render_rows[-1] = replace(
            render_rows[-1], content=f"{render_rows[-1].content} {absent_note}".strip(),
        )
    quote_ctx = _build_quote_context(
        adapter_name, is_private, user_id, group_id, list(recent) + render_rows,
    )
    user_content_renderer = build_passive_user_content(
        recent_messages=recent,
        rows=render_rows,
        current_image_urls=_label_groups(label_index, inlined),
        current_sticker_urls=_label_groups(label_index, sticker_inlined),
        is_private=is_private,
        # 分级反馈:弹出本 scope 的插件提示便签贴进本轮(见即焚)
        # 任务锚总开关关闭:上一轮(开启时)排队的两类非法锚纠错便签不再组装进
        # user content——关闭后不继续教模型用锚;其余便签(引用/退窗/媒体等)照常。
        plugin_note="\n".join(
            task_notes.pop_plugin_notes(
                _feedback_scope_key(adapter_name, is_private, user_id, group_id),
                drop_kinds=(
                    () if load_chat_config().task_anchor_enabled
                    else task_notes.ANCHOR_NOTE_KINDS
                ),
            )
        ) or None,
        name_resolver=_name_resolver,
        # 身份栏与 [有人@我]:当前 bot 的 self_id 是“我”的唯一事实源;
        # adapter 用于 admin_users/master_users 复合键归属。
        self_id=str(bot.self_id),
        adapter=adapter_name,
        quote_ctx=quote_ctx,
    )
    # 用户正文与逐轮辅助上下文分开提取；由 ACP host 按协商结果投影。
    user_content = user_content_renderer.content

    # 纯文本正文协议：正文（含工具前的进度）走 分份回复契约，
    # 不再有独立旁白通道——interim echo 整路停用，避免同文发两遍。
    _fb_key = _feedback_scope_key(adapter_name, is_private, user_id, group_id)
    deferred_relay: list = []
    _live_deliver, _live_state = _build_stream_deliverer(
        bot=bot, target=target, adapter_name=adapter_name,
        user_id=user_id, group_id=group_id, is_private=is_private,
        delivery_generation=delivery_generation, fb_key=_fb_key,
        deferred_relay=deferred_relay,
        suppresses_feedback=(current_buffered is not None and current_buffered.origin.suppresses_feedback),
        log_tag="ACP passive live",
    )
    natural = bool(text.strip() and input_kwargs.get('acp_message_id'))
    memory_block = await _recall_memory(text, adapter_name=adapter_name, is_private=is_private,
                                        user_id=user_id, group_id=group_id, natural=natural)
    result = await _chat_with_activity(
        bot_self_id=str(bot.self_id),
        text="",
        session_key=session_key,
        **({"delivery_generation": delivery_generation} if delivery_generation is not None else {}),
        **({"source_event_id": source_event_id} if source_event_id is not None else {}),
        **({'acp_relay_parent': current_buffered.relay_parent} if current_buffered and current_buffered.relay_parent else {}),
        user_id=user_id,
        group_id=group_id,
        adapter_name=adapter_name,
        is_private=is_private,
        mode="passive",
        expect_structured=True,
        **system_kwargs,
        **input_kwargs,
        user_content_override=user_content,
        **({'acp_memory_block': memory_block} if memory_block else {}),
        **_turn_context_kwargs(user_content_renderer),
        approval_callback=_make_approval_notify(
            bot, adapter_name, f"私聊 {user_id}" if is_private else f"群 {group_id}",
            is_private=is_private, group_id=group_id,
        ),
        stream_callback=_live_deliver,
    )

    # 与 reactive 同一规则：失败准入不推进聊天区水位，防止未推成功的行被跳过。
    if new_watermark is not None and not (result.is_transport_error or result.is_local_refusal
                                          or result.is_interrupted):
        session_manager.advance_push_watermark(
            adapter_name, user_id, group_id, new_watermark, expected_key=session_key,
        )
    if is_private:
        # 私聊水位：本批已推送的最大 m:id。引用边界判定据此证明被引消息“已进过本会话”；
        # 失败准入同样不推进（与群聊同一口径）。
        pushed_max = max((r.id for r in render_rows if r.id is not None), default=None)
        if pushed_max is not None and not (result.is_transport_error or result.is_local_refusal
                                           or result.is_interrupted):
            session_manager.advance_push_watermark(
                adapter_name, user_id, group_id, pushed_max, expected_key=session_key,
                is_private=True,
            )

    _schedule_memory_ingest(
        result=result, natural=natural,
        message_id=input_kwargs.get('acp_message_id'),
        scope=make_scope_key(adapter_name, is_private, user_id, group_id),
        adapter_name=adapter_name, is_private=is_private, user_id=user_id, group_id=group_id,
    )

    # 阶段3b:turn 被主动终止,硬静默(同 reactive 分支注释)。
    if result.is_interrupted:
        logger.info(f"[ACP passive] turn 被终止,硬静默 (group={group_id} is_private={is_private})")
        _settle(result, "cancelled", "interrupted")
        return result

    # 上游 transport_error 同款保护(见 _run_reactive_turn 同名分支注释)。
    # passive 路径下私聊总是显式对话,群聊已通过触发判断进得来,两边都该有可见反馈;
    # 配空 fallback_text 时静默,保留逃生口。
    if result.is_transport_error:
        if getattr(result, "streamed_decisions", None):
            logger.warning(
                f"[ACP passive] 部分流式后传输中断:本轮已有 "
                f"{len(result.streamed_decisions)} 份即时发送 "
                f"(group={group_id} is_private={is_private})"
            )
            _settle(result, "failed", "stream_after_partial")
            handled_fault = await _handle_transport_fault(
                result=result,
                bot=bot,
                target=target,
                adapter_name=adapter_name,
                is_private=is_private,
                user_id=user_id,
                group_id=group_id,
                delivery_generation=delivery_generation,
            )
            if not handled_fault:
                await _send_partial_stream_interrupted_notice(
                    bot=bot,
                    target=target,
                    adapter_name=adapter_name,
                    misc_cfg=misc_cfg,
                    delivery_generation=delivery_generation,
                    is_private=is_private,
                    user_id=user_id,
                    group_id=group_id,
                    mode="passive",
                )
            return result
        if await _handle_transport_fault(
            result=result,
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            is_private=is_private,
            user_id=user_id,
            group_id=group_id,
            delivery_generation=delivery_generation,
        ):
            return result
        if delivery_generation != _current_delivery_generation(adapter_name, is_private, user_id, group_id):
            return result
        fallback_text = misc_cfg.transport_error_fallback_text
        logger.warning(
            f"[ACP passive] transport error fallback "
            f"(group={group_id}, is_private={is_private}, "
            f"fallback={'silent' if not fallback_text else 'friendly_text'}); "
            f"upstream raw_text suppressed (len={len(result.raw_text or '')})"
        )
        if fallback_text:
            await send_text_with_media(
                bot=bot,
                target=target,
                text=fallback_text,
                media_urls=[],
                adapter_name=adapter_name,
            )
        return result

    if result.parse_failed:
        if getattr(result, "streamed_decisions", None):
            logger.warning(
                f"[ACP passive] 终态协议失败兜底跳过:本轮已有 "
                f"{len(result.streamed_decisions)} 份即时发送 "
                f"(group={group_id} reason={result.parse_failed_reason!r})"
            )
            _settle(result, "failed", "stream_after_partial")
            return result
        _fail_terminal(result, "passive", group_id)
        if result.user_notice and delivery_generation == _current_delivery_generation(
                adapter_name, is_private, user_id, group_id):
            await send_text_with_media(bot=bot, target=target, text=result.user_notice, media_urls=[],
                                       adapter_name=adapter_name)
        return result

    streamed_ids = {
        id(item) for item in (getattr(result, "streamed_decisions", None) or [])
        if isinstance(item, dict)
    }
    pairs = delivery_plan.units_from_decisions(result.terminal_decisions)
    if not pairs:
        if not streamed_ids:
            _settle(result, "silent", "empty_output")
        else:
            await _maybe_auto_recover_group_fault(
                bot=bot,
                target=target,
                adapter_name=adapter_name,
                is_private=is_private,
                user_id=user_id,
                group_id=group_id,
                delivery_generation=delivery_generation,
            )
        return result
    contexts = _observed_terminal_contexts(result, pairs, mode="passive", group_id=group_id)
    if contexts is None:
        return result

    def delivery_is_current() -> bool:
        return delivery_generation == _current_delivery_generation(adapter_name, is_private, user_id, group_id)

    pacer = _SegmentPacer(load_chat_config().reply_segment_interval_sec, delivery_is_current)
    pacer.completed_at = _live_state["last_sent_at"]
    for index, ((decision, unit), delivery) in enumerate(zip(pairs, contexts, strict=True)):
        live_outcome = _live_state["outcomes"].get(id(decision))
        if id(decision) in streamed_ids and (
            (live_outcome and live_outcome[0] == "sent")
            or (live_outcome is None and not (decision or {}).get("_live_delivery_failed"))
        ):
            continue
        if not await pacer.before_segment():
            return result
        cleaned_text = unit["body"]
        media_urls = list(unit["media_urls"])
        resolved_reply = resolve_reply(
            _mcp.message_buffer, adapter=adapter_name, group_id=group_id,
            owner_user_id=user_id if group_id is None else None,
            reply_to=control_intent.control_value(decision, "reply_to"), log_tag="ACP passive",
        )
        sent = await _send_terminal_primary(
            result, index, unit, bot=bot, target=target,
            reply_qq_message_id=resolved_reply.qq_message_id if resolved_reply else None,
            reply_at_user_id=resolved_reply.reply_at_user_id if resolved_reply else None,
            adapter_name=adapter_name, delivery=delivery,
        )
        if not delivery_is_current():
            return result
        if sent:
            pacer.sent()
        if is_private and sent and _mcp.message_buffer is not None:
            # 私聊 bot 行保留真实发送者，同时单独记录对端归属；不能用 bot 的
            # user_id 当私聊桶键，也不能靠 is_bot 对所有私聊全局放行。
            buffered_content = send_result_history(sent, cleaned_text)
            if media_urls:
                buffered_content = f"{buffered_content} [图片]".strip()
            bot_nickname = await get_bot_nickname(bot)
            if not delivery_is_current():
                return result
            _mcp.message_buffer.append(
                BufferedMessage(
                    ts=_now_ms(),
                    adapter=adapter_name,
                    group_id=None,
                    user_id=str(bot.self_id),
                    nickname=bot_nickname,
                    content=buffered_content,
                    origin=MessageOrigin.bot_output(),
                    image_urls=[],
                    is_bot=True,
                    qq_message_id=getattr(sent, "primary_qq_message_id", None),
                    private_owner_id=user_id,
                )
            )
        _finish_history(
            result, sent,
            wrote_history=bool(is_private and sent and _mcp.message_buffer is not None),
            component_id=_history_component(index),
        )
        # 发送成功后登记 NB 便签和已协商的续跑请求。
        if sent:
            await _post_send_feedback(
                key=_fb_key, reply_text=cleaned_text, bot=bot, target=target,
                adapter_name=adapter_name, user_id=user_id, group_id=group_id,
                is_private=is_private,
                suppress_recursion=(current_buffered is not None and current_buffered.origin.suppresses_feedback),
                not_final=bool((decision or {}).get("not_final")), deferred_relay=deferred_relay if getattr(sent, "msg_ids", None) else None,
            )
        files = await send_local_files(
            bot=bot, target=target, file_paths=list(unit["file_paths"]), adapter_name=adapter_name,
            component_prefix=_batch_file_prefix(index), delivery=delivery,
        )
        if not delivery_is_current():
            return result
        if files:
            pacer.sent()
    _finalize_delivery(result)
    await _maybe_auto_recover_group_fault(
        bot=bot,
        target=target,
        adapter_name=adapter_name,
        is_private=is_private,
        user_id=user_id,
        group_id=group_id,
        delivery_generation=delivery_generation,
    )
    await _finish_relay(result, deferred_relay, key=_fb_key, bot=bot, target=target,
                        delivery_generation=delivery_generation, adapter_name=adapter_name,
                        user_id=user_id, group_id=group_id, is_private=is_private)
    return result

async def _run_reactive_turn(
    *,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str,
    text: str,
    image_urls: list[str],
    sticker_urls: list[str] | None = None,
    is_direct: bool,
    addressed_to_bot: bool = False,
    now_ms: int,
    nickname: str | None = None,
    trigger_msg_id: str | int | None = None,
    ephemeral: bool = False,
    recent_override: list[BufferedMessage] | None = None,
    context_limit: int | None = None,
    replied_msg_id=None,
    current_buffered: BufferedMessage | None = None,
    # 拆批 fragments 序列：有序完整碎片；None 表示单行回退路径。
    current_rows=None,
):
    """跑一发 reactive turn,返回 acp_client.chat() 的 ChatResult,或 None 表示提前 return。

    外壳 _handle_reactive_path 负责 inflight + 图片门控,这里只管:
    拉 recent → 组 prompt → 调 ACP chat → 消费终态回复与控制 → 发出向 → 回写 buffer。

    ephemeral=True（无窗临时激活用）：无活跃窗口也跑，现场造一个不注册进
    管理器的临时 session；发言即开窗（见发送成功段），沉默不开窗。
    recent_override：定时巡查传入的窗口消息（新→旧），替代默认拉取。
    context_limit：显式覆盖 history_message_limit 的拉取条数。
    """
    assert _mcp.message_buffer is not None and _mcp.active_sessions is not None
    chat_cfg = load_chat_config()
    misc_cfg = load_misc_config()

    # 用 get_if_trigger_alive 而非 get():get() 是 debug-only 裸访问,可能返回已过期 session;
    # get_if_trigger_alive 与 is_alive_for_trigger(handle_message 入口处用过)同口径。
    session = _mcp.active_sessions.get_if_trigger_alive(adapter_name, group_id, now_ms)
    if session is None:
        if not ephemeral:
            # turn 生命期内的 TTL 过期已由 begin_turn/end_turn 租约挡住。剩下两条来路:
            # 上一发 turn 返回了 should_exit_active(唯一会 end() 窗口的地方),或者窗口
            # 恰好在“turn 结束 → refire 接力”的交接瞬间过期且被 cron sweep 扫掉。
            # 两种都意味着有人的触发被吞了 —— 必须留痕,不能静默 return。
            logger.warning(
                f"[ACP reactive] drop: no active window at turn start "
                f"(group={group_id} user={user_id} direct={is_direct} now_ms={now_ms})"
            )
            return None
        # 隐式激活临时 turn:不向管理器注册窗口；下游仍可读取触发来源。
        # touch / mark_bot_replied / end_if_current_generation 只更新管理器里的窗口。
        session = ActiveSession(
            adapter=adapter_name,
            group_id=group_id,
            triggered_by=user_id,
            started_at=now_ms,
            last_active_at=now_ms,
            expires_at=now_ms,  # 已过期:仅作数据载体,不代表有窗口
        )
        logger.debug(f"[ACP reactive] ephemeral turn start (group={group_id} user={user_id})")

    # 世代号快照:turn 收尾 should_exit_active 收窗时做双重比对(实例同一性+世代号)。
    # turn 期间窗口被别人的显式触发续期过 → 世代号 +1,本 turn 的收窗请求自然失效。
    # ephemeral 临时实例未注册进管理器,快照 0 即可——收窗对它本就 no-op。
    turn_generation = session.generation

    if recent_override is not None:
        # 定时巡查(T2):T4 窗口消息由调用方过滤好,新→旧顺序与 get_recent 一致。
        recent_full = recent_override
    else:
        recent_full = _mcp.message_buffer.get_recent(
            adapter=adapter_name,
            group_id=group_id,
            limit=context_limit or chat_cfg.history_message_limit,
        )
    # 只推送水位之后的新消息；已提交的历史由对端会话保留。
    watermark = session_manager.get_push_watermark(adapter_name, user_id, group_id)
    recent, new_watermark = split_unpushed_messages(recent_full, watermark)
    recent = _filter_current_rows(recent, current_rows)
    recent = _steer_seen_filter(make_inflight_key(adapter_name, False, user_id, group_id), recent)

    # 平台账号名 + self_id 一起进 prompt:模型判归属只能靠这两样把消息里回填的
    # 裸 `@<id>` 和 [bot] 历史行绑回自己。取值走进程内缓存,首轮一次 RPC。
    self_nickname = await get_bot_nickname(bot)

    # 本部署补丁:计算记忆根路径,用于路由提示动态跟随配置
    _custom_dir = resolve_custom_dir()
    _memory_root = (
        str(_custom_dir / "memory" / session_domain(adapter_name)) if _custom_dir else None
    )
    # 身份表：发言者标签正主名注释，custom_dir 不可用/查不到都静默 None
    _name_resolver = _speaker_name_resolver(adapter_name)
    system_kwargs = _turn_system_kwargs(
        "reactive",
        # 群记忆外挂:群档案注入块(私聊/无档案返回 None,函数内静默跳过)
        profile_block=build_group_profile_block(adapter_name, group_id),
        # 本部署补丁:传入功能开关,私聊时启用则注入简化版路由提示
        group_profile_enabled=misc_cfg.group_profile_enabled,
        memory_root=_memory_root,
        # 本部署补丁:会话上下文挪入系统提示,吃缓存
        adapter=adapter_name,
        group_id=group_id,
        self_id=str(bot.self_id),
        self_nickname=self_nickname,
    )
    # 本部署补丁: 黑名单标记进 runtime_state。
    # 在 turn 内按 (group_id, user_id) 重算而非从 handler 透传——refire/pending
    # 接力链不用为此加字段。
    sender_blacklisted = _is_blacklisted(group_id, user_id)
    # 本部署补丁: 取在钉委托锚(懒式超龄剔除)。
    # 改手动单轨后,入口不再自动钉锚;这里只会读到“之前判断轮已确认
    # 并 pin 成功”的锚。ephemeral 临时 session 不注册进管理器,天然无锚。
    pinned_anchors: list[AnchorRecord] = []
    if not ephemeral and chat_cfg.task_anchor_enabled:
        pinned_anchors = [
            a
            for a in _mcp.active_sessions.get_anchors(
                adapter_name,
                group_id,
                now_ms,
                max_age_ms=chat_cfg.anchor_max_age_sec * 1000,
            )
            if not (a.ts == now_ms and a.commissioner_id == user_id)
        ]
    # 见 _run_passive_turn 同名调用注释:出站一律内联,不发平台 URL。
    # 本部署补丁(图片投送管线三模式): 取代 9-29 addressed
    # 单点门控,三模式(full/semi/off)+例外名单由 media_config.yaml 现读现用。
    # 判定逻辑收口在 _collect_inline_image_urls;内联走帧组(静图单帧,动图抽帧)。
    media_cfg = load_media_config()
    # 媒体寻址:窗口行 + 当前行建 url→(kind,m:id,idx) 反向映射(规划书 §8 渲染时反查)。
    # B 方案:当前行直接吃触发条目(构造时已凭 event 领得 db 真 id),不再取
    # recent_full[0]——接力场景尾部≠当前消息;旧 user_id 同源护栏只挡跨用户,
    # 同用户连发接力照样错标,随桥一起拆。条目拼在尾部:与 recent_full 内同一
    # db 行撞 url 时后者覆盖前者(id 相同,无害)。无号合成条目仍交给统一呈递器，
    # 媒体索引仅收可寻址行，不为系统消息伪造编号。
    current_row = current_buffered
    render_rows = list(current_rows or ([current_row] if current_row is not None else []))
    addressable_current_rows = [r for r in render_rows if r.id is not None]
    label_index = build_media_address_index(
        list(recent_full) + addressable_current_rows
    )
    input_kwargs = _turn_input_kwargs(render_rows, adapter=adapter_name, group_id=group_id)
    sticker_inlined = (
        await inline_gif_frames(sticker_urls or [], cfg=media_cfg)
        if media_cfg.sticker_vision_enabled
        else []
    )
    inline_urls = _collect_inline_image_urls(
        media_cfg,
        # full 用增量窗口(recent=未推送过的新消息,其图从未进过视野);
        # semi 用全量窗口(recent_full,判定前后文需要看到已推送的紧邻消息)
        window_msgs=recent if media_cfg.mode == "full" else recent_full,
        current_image_urls=image_urls,
        current_user_id=user_id,
        addressed_to_bot=addressed_to_bot,
        self_id=str(bot.self_id),
    )
    inlined_frames = await inline_image_frames(inline_urls, cfg=media_cfg) if inline_urls else []
    # 缺席补占位:请求内联但整组缺席的当前消息媒体,在其号上补“(图#k 加载失败)”(§8);
    # 反查不到号(未入库/例外)的缺席仍走下面的粗占位兜底。
    absent_note = _absent_media_note(
        label_index,
        requested=list(image_urls) + list(sticker_urls or []),
        succeeded=[u for u, _ in inlined_frames] + [u for u, _ in sticker_inlined],
    )
    # 呈递正文只从 rows 派生；text 形参不再覆盖行内容。媒体补白也只是
    # 对同一行做 replace，单元素与多元素不会走两套正文来源。
    current_text = "\n".join(row.content for row in render_rows if row.content)
    if absent_note:
        current_text = (current_text + " " + absent_note).strip()
    elif image_urls and not inlined_frames and "[图片]" not in current_text:
        current_text = (current_text + " [图片]").strip()
    current_text = current_text or "[图片]"
    if len(render_rows) == 1:
        render_rows[0] = replace(render_rows[0], content=current_text)
    elif absent_note and render_rows:
        render_rows[-1] = replace(
            render_rows[-1], content=f"{render_rows[-1].content} {absent_note}".strip(),
        )
    elif image_urls and not inlined_frames and render_rows and "[图片]" not in render_rows[-1].content:
        render_rows[-1] = replace(
            render_rows[-1], content=f"{render_rows[-1].content} [图片]".strip(),
        )
    quote_ctx = _build_quote_context(
        adapter_name, False, user_id, group_id, list(recent) + render_rows,
    )
    user_content_renderer = build_reactive_user_content(
        addressed_to_bot=addressed_to_bot,
        recent_messages=recent,
        rows=render_rows,
        current_image_urls=_label_groups(label_index, inlined_frames),
        current_sticker_urls=_label_groups(label_index, sticker_inlined),
        sender_blacklisted=sender_blacklisted,
        pinned_anchors=pinned_anchors,
        # 分级反馈:弹出本 scope 的插件提示便签贴进本轮(见即焚)
        # 任务锚总开关关闭:上一轮(开启时)排队的两类非法锚纠错便签不再组装进
        # user content——关闭后不继续教模型用锚;其余便签照常。
        plugin_note="\n".join(
            task_notes.pop_plugin_notes(
                _feedback_scope_key(adapter_name, False, user_id, group_id),
                drop_kinds=(
                    () if chat_cfg.task_anchor_enabled
                    else task_notes.ANCHOR_NOTE_KINDS
                ),
            )
        ) or None,
        now_ms=now_ms,
        name_resolver=_name_resolver,
        # 身份栏与 [有人@我]:与 passive 同一事实源,群/私两条真实路径一致。
        self_id=str(bot.self_id),
        adapter=adapter_name,
        quote_ctx=quote_ctx,
    )
    # 用户正文与逐轮辅助上下文分开提取；由 ACP host 按协商结果投影。
    user_content = user_content_renderer.content

    # 出站 prompt 体量:模型在 explicit @ 下静默时,第一件要排除的就是“上下文被
    # 某条历史撑爆”。只记尺寸不记内容(历史可能几十万字符,也含用户隐私)。
    # oversized_history 记的是 sanitize **之前** 的原始长度 —— 渲染端已经会截断,
    # 但一条超长旧行说明 DB 里躺着脏数据,值得单独告警。
    prompt_chars = len(user_content) if isinstance(user_content, str) else sum(len(str(p)) for p in user_content)
    oversized = [(m.id, len(m.content)) for m in recent_full if len(m.content) > 2000]
    logger.debug(
        f"[ACP reactive] prompt built group={group_id} user_content_chars={prompt_chars} "
        f"window={len(recent)}/{len(recent_full)} direct={is_direct} "
        f"mode={media_cfg.mode} imgs={len(inlined_frames)}/{len(image_urls)}"
    )
    if oversized:
        logger.warning(
            f"[ACP reactive] <recent_messages> 含超长历史行(已按渲染上限截断,但 DB 里是脏数据): "
            f"group={group_id} rows={oversized}"
        )

    session_key = session_manager.get_session_key(
        adapter_name=adapter_name,
        is_private=False,
        user_id=user_id,
        group_id=group_id,
    )
    delivery_generation = (
        current_buffered.delivery_generation
        if current_buffered is not None and current_buffered.delivery_generation is not None
        else _current_delivery_generation(adapter_name, False, user_id, group_id)
    )
    source_event_id = current_buffered.source_event_id if current_buffered is not None else None

    _turn_fb_key = _feedback_scope_key(adapter_name, False, user_id, group_id)
    deferred_relay: list = []
    _live_deliver, _live_state = _build_stream_deliverer(
        bot=bot, target=target, adapter_name=adapter_name,
        user_id=user_id, group_id=group_id, is_private=False,
        delivery_generation=delivery_generation, fb_key=_turn_fb_key,
        deferred_relay=deferred_relay,
        suppresses_feedback=(current_buffered is not None and current_buffered.origin.suppresses_feedback),
        self_nickname=self_nickname,
        log_tag="ACP reactive live",
    )
    natural = bool(text.strip() and input_kwargs.get('acp_message_id'))
    memory_block = await _recall_memory(text, adapter_name=adapter_name, is_private=False,
                                        user_id=user_id, group_id=group_id, natural=natural)
    result = await _chat_with_activity(
        bot_self_id=str(bot.self_id),
        text="",
        session_key=session_key,
        **({"delivery_generation": delivery_generation} if delivery_generation is not None else {}),
        **({"source_event_id": source_event_id} if source_event_id is not None else {}),
        **({'acp_relay_parent': current_buffered.relay_parent} if current_buffered and current_buffered.relay_parent else {}),
        user_id=user_id,
        group_id=group_id,
        adapter_name=adapter_name,
        is_private=False,
        mode="reactive",
        expect_structured=True,
        **system_kwargs,
        **input_kwargs,
        user_content_override=user_content,
        **({'acp_memory_block': memory_block} if memory_block else {}),
        **_turn_context_kwargs(user_content_renderer),
        approval_callback=_make_approval_notify(
            bot, adapter_name, f"群 {group_id}", is_private=False, group_id=group_id,
        ),
        stream_callback=_live_deliver,
    )

    _schedule_memory_ingest(
        result=result, natural=natural,
        message_id=input_kwargs.get('acp_message_id'),
        scope=make_scope_key(adapter_name, False, user_id, group_id),
        adapter_name=adapter_name, is_private=False, user_id=user_id, group_id=group_id,
    )

    # Failed admission must not move the context watermark.
    if new_watermark is not None and not (result.is_transport_error or result.is_local_refusal
                                          or result.is_interrupted):
        session_manager.advance_push_watermark(
            adapter_name, user_id, group_id, new_watermark, expected_key=session_key,
        )
    if result.is_interrupted:
        logger.info(f"[ACP reactive] ACP turn interrupted (group={group_id})")
        _settle(result, "cancelled", "interrupted")
        return result
    if result.is_transport_error:
        if getattr(result, "streamed_decisions", None):
            logger.warning(
                f"[ACP reactive] 部分流式后传输中断:本轮已有 "
                f"{len(result.streamed_decisions)} 份即时发送 (group={group_id})"
            )
            _settle(result, "failed", "stream_after_partial")
            handled_fault = await _handle_transport_fault(
                result=result,
                bot=bot,
                target=target,
                adapter_name=adapter_name,
                is_private=False,
                user_id=user_id,
                group_id=group_id,
                delivery_generation=delivery_generation,
            )
            if not handled_fault and is_direct:
                await _send_partial_stream_interrupted_notice(
                    bot=bot,
                    target=target,
                    adapter_name=adapter_name,
                    misc_cfg=misc_cfg,
                    delivery_generation=delivery_generation,
                    is_private=False,
                    user_id=user_id,
                    group_id=group_id,
                    mode="reactive",
                )
            return result
        if await _handle_transport_fault(
            result=result,
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            is_private=False,
            user_id=user_id,
            group_id=group_id,
            delivery_generation=delivery_generation,
        ):
            return result
        if delivery_generation != _current_delivery_generation(adapter_name, False, user_id, group_id):
            return result
        if is_direct and (fallback_text := misc_cfg.transport_error_fallback_text):
            await send_text_with_media(
                bot=bot, target=target, text=fallback_text, media_urls=[], adapter_name=adapter_name,
            )
        return result
    if result.parse_failed:
        if getattr(result, "streamed_decisions", None):
            logger.warning(
                f"[ACP reactive] 终态协议失败兜底跳过:本轮已有 "
                f"{len(result.streamed_decisions)} 份即时发送 "
                f"(group={group_id} reason={result.parse_failed_reason!r})"
            )
            _settle(result, "failed", "stream_after_partial")
            return result
        _fail_terminal(result, "reactive", group_id)
        if is_direct and result.user_notice and delivery_generation == _current_delivery_generation(
                adapter_name, False, user_id, group_id):
            await send_text_with_media(bot=bot, target=target, text=result.user_notice, media_urls=[],
                                       adapter_name=adapter_name)
        return result

    logger.debug(f"[ACP reactive] decision raw: {preview_raw(result.raw_text)!r}")
    streamed_ids = {
        id(item) for item in (getattr(result, "streamed_decisions", None) or [])
        if isinstance(item, dict)
    }
    decisions = result.terminal_decisions or []
    pairs = delivery_plan.units_from_decisions(decisions)
    if not any(decision.get("should_reply") for decision in decisions):
        if not streamed_ids:
            _settle(result, "silent", "empty_output")
        return result
    # 轮级退窗：本组任一明确决策带了 should_exit_active，就整组生效一次，且必须在
    # 组内**最后一条发出之后**才真正收窗。逐份立即收窗会被后续份的“发言即开窗”
    # 重新顶开（世代号 +1 后旧世代收窗也会失效），用户侧表现为“说要走却没走”。
    # 只延后执行时机，不把该字段继承给其他份；reply_to/锚仍各按原份一次性生效。
    group_exit_requested = any(
        control_intent.control_value(decision, "should_exit_active")
        for decision in decisions
    )
    exit_window_closed = False

    def _close_group_exit_window(branch: str) -> None:
        """轮级退窗的唯一执行点：整组末条之后，或早退分支收口时。

        世代保护不变：只对本 turn 入口快照的那个世代生效；期间若有别人 @bot
        续期过窗口，世代号已 +1，旧世代的收窗请求不再匹配，新窗口留给自己的
        pending/refire。幂等：同一 turn 只尝试一次，早退分支与正常尾部共用。
        """
        nonlocal exit_window_closed
        if exit_window_closed or not group_exit_requested:
            return
        exit_window_closed = True
        manager = _mcp.active_sessions
        if manager is None:  # 活跃窗管理器未就绪:没有可收的窗
            return
        if not manager.end_if_current_generation(session, turn_generation):
            logger.info(
                f"[ACP reactive] should_exit_active not applied ({branch}): window was "
                f"re-triggered or already gone (group={group_id})"
            )

    contexts = _observed_terminal_contexts(result, pairs, mode="reactive", group_id=group_id) if pairs else []
    if contexts is None:
        return result
    sent_any = bool(_live_state["sent_any"])

    def delivery_is_current() -> bool:
        # Clear can win while either the primary or a separate file is in flight.
        return delivery_generation == _current_delivery_generation(adapter_name, False, user_id, group_id)

    async def _apply_sent_controls(
        decision: dict, sent, cleaned_reply_text: str, media_urls: list,
        reply_now_ms: int, *, write_history: bool,
    ) -> None:
        """Apply business controls and history after a platform receipt."""
        if not sent or _mcp.message_buffer is None:
            return
        # ACP host 在发布投递计划前将控制绑定到对应正文。
        ctl = control_intent.resolve_control(decision)
        # 发言即开窗(窗口生命周期定案):隐式激活的临时 turn 真说了话 → 开启活跃
        # 窗口,群内跟帖可被听见。should_exit_active 优先——LLM 明说了“这轮谈完了”,
        # 不得借发言把窗又顶开。开窗后 touch / mark_bot_replied 都有了落点。
        # 本组带退窗时同样不开:否则后续份的 trigger() 会把世代号 +1,轮末按入口
        # 世代收窗就落空,整组退窗被自己的连发重新顶开。
        if ephemeral and not ctl["should_exit_active"] and not group_exit_requested:
            _mcp.active_sessions.trigger(adapter_name, group_id, user_id, now_ms=reply_now_ms)
            logger.info(f"[ACP reactive] ephemeral turn spoke; active window opened (group={group_id})")
        if write_history:
            # 回写清洗后的文本 + [图片] 占位,绝不写 reply_text 原文:媒体在回复里是内联
            # data:image;base64 形态,单张图就是几十万字符,原文入库后会被逐 turn 渲染进
            # <recent_messages>,几轮把上下文顶满,模型开始引用错历史。入站侧本来就只存
            # [图片] 占位(见 handle_perception),出站对齐同一约定。
            buffered_content = send_result_history(sent, cleaned_reply_text)
            if media_urls:
                buffered_content = f"{buffered_content} [图片]".strip()
            _mcp.message_buffer.append(
                BufferedMessage(
                    ts=reply_now_ms,
                    adapter=adapter_name,
                    group_id=group_id,
                    user_id=str(bot.self_id),
                    nickname=self_nickname,
                    content=buffered_content,
                    origin=MessageOrigin.bot_output(),
                    image_urls=[],
                    is_bot=True,
                    qq_message_id=getattr(sent, "primary_qq_message_id", None),
                )
            )
        # 注:本轮带 should_exit_active 时,窗口在整组末条发出后的统一收尾里 end();
        # touch / mark_bot_replied 在此之前仍有落点(收窗已延后到组末)。
        _mcp.active_sessions.touch(adapter_name, group_id, now_ms=reply_now_ms)
        # 按实发时刻延续群窗的强激活，不另存机器人正文或媒体计数。
        marked = _mcp.active_sessions.mark_bot_replied(
            adapter_name,
            group_id,
            now_ms=reply_now_ms,
            media_count=len(media_urls) + send_result_sticker_count(sent),
            text=cleaned_reply_text,
        )
        if not marked and not ctl["should_exit_active"] and not group_exit_requested:
            # 排除已请求退窗的场景：退窗统一在整组发完后收口，此处不重复告警。
            # 剩下的只能是别人的 turn 在本 turn 期间 end() 掉了这个 key(跨用户场景),
            # 保留诊断：窗口可能在发送等待期间被其他路径关闭。
            logger.warning(
                f"[ACP reactive] mark_bot_replied landed nowhere: active window gone "
                f"(group={group_id})"
            )
        _apply_anchor_controls(ctl, reply_now_ms)

    def _apply_anchor_controls(ctl: dict, reply_now_ms: int) -> None:
        # The task-anchor switch affects only anchor side effects, not reply/exit.
        if not chat_cfg.task_anchor_enabled:
            _, dropped_anchor_fields = control_intent.neutralize_anchor_fields(ctl)
            if dropped_anchor_fields:
                logger.info(
                    f"[ACP reactive] task anchors disabled: ignored {dropped_anchor_fields} "
                    f"(group={group_id} user={user_id})"
                )
            return
        # 队列化定案:委托锚改手动单轨——入口不再自动钉,只有本轮
        # 回复控制显式 pin_anchor=true 且回复真发出去了才钉。放在 mark_bot_replied
        # 之后,避免新锚立刻被自己的发言标成 answered;should_exit_active 不钉。
        # 去掉 ephemeral 排除——ephemeral 在 handler 入口
        # 按“开窗前”的 in_active_window 算,冷窗下“@bot+关键词”的委托轮恒 ephemeral=True,
        # 但入口 trigger() 已开真窗口,旧门把这支永远挡在钉锚外且无日志。真正的闸门是
        # 下面的 get_if_trigger_alive:没窗(ephemeral 沉默/窗已死)自然钉不上,有窗就该能钉。
        # 任务锚归并双通道优先于新钉：
        # ① submit_control 的 anchor_merge=发起者 id（校验在钉发起者集合，非法走
        #   便签反馈通道，下轮贴回模型自修正）；
        # ② quote 自动归并：pin_anchor=true 且当前消息引用的正是某锚的首条委托消息。
        # 闲聊引用不归并（没报 pin/merge 就不评估）。refire 接力出的委托无
        # replied_msg_id（队列不存引用 id），需靠 submit_control 通道归并。
        merge_starter: str | None = None
        anchor_merge_raw = ctl["anchor_merge"]
        if anchor_merge_raw and not ctl["should_exit_active"]:
            candidate = str(anchor_merge_raw)
            if candidate in _mcp.active_sessions.pinned_commissioners(adapter_name, group_id):
                merge_starter = candidate
            else:
                task_notes.push_plugin_note(
                    _feedback_scope_key(adapter_name, False, user_id, group_id),
                    "anchor-merge-invalid",
                    f"你上一轮填的 anchor_merge={candidate} 不在在钉锚发起者集合，已忽略；"
                    "要归并请填在钉任务的发起者 id",
                    cooldown_sec=0,
                )
                logger.info(
                    f"[ACP reactive] anchor_merge invalid: {candidate!r} (group={group_id})"
                )
        if (
            merge_starter is None
            and ctl["pin_anchor"] is True
            and not ctl["should_exit_active"]
            and replied_msg_id is not None
        ):
            merge_starter = _quote_anchor_starter(adapter_name, group_id, replied_msg_id)
        if merge_starter is not None:
            merge_session = _mcp.active_sessions.get_if_trigger_alive(adapter_name, group_id, reply_now_ms)
            merged = merge_session is not None and _mcp.active_sessions.merge_into_anchor(
                merge_session, starter_id=merge_starter,
                user_id=user_id, nickname=nickname, now_ms=now_ms,
            )
            logger.info(
                f"[ACP reactive] anchor merge {'merged' if merged else 'failed'} "
                f"(group={group_id} starter={merge_starter} user={user_id})"
            )
        elif ctl["pin_anchor"] is True and not ctl["should_exit_active"]:
            # 本部署补丁: known_bots 挡钉——bot 账号的委托轮不许起任务锚
            # (bot 派的活不是真人任务,双 bot 互 @ 下 bot 钉锚会占住双槽)。
            # 门控放调用点不放 pin_anchor 内部:manager 是纯状态机,“谁配钉”
            # 是 handler 的策略判断。merge 归并(加入别人的锚)不在此闸内。
            if user_lists.is_known_bot(user_id):
                logger.info(
                    f"[ACP reactive] pin_anchor skipped: known_bot (group={group_id} user={user_id})"
                )
            elif current_buffered is not None and not current_buffered.origin.allows_anchor:
                # 来源闸：系统指令或混合聚合体没有单一真人委托身份，失败关闭。
                logger.info(
                    f"[ACP reactive] pin_anchor skipped: origin not anchorable "
                    f"(group={group_id} user={user_id} source={current_buffered.origin.source.value})"
                )
            elif current_buffered is None or current_buffered.id is None:
                # 拿不到合法插件 m:id 同样失败关闭——锚必须绑定本轮真实、
                # 可寻址的来源消息,不允许拿 ambient trigger_msg_id 或平台 ID
                # 冒充模型可见编号。锚来源只认当前真实触发消息。
                logger.info(
                    f"[ACP reactive] pin_anchor skipped: no plugin m_id on source "
                    f"(group={group_id} user={user_id})"
                )
            else:
                current_session = _mcp.active_sessions.get_if_trigger_alive(adapter_name, group_id, reply_now_ms)
                if current_session is None:
                    logger.info(f"[ACP reactive] pin_anchor skipped: no active window (group={group_id} user={user_id})")
                else:
                    pinned = _mcp.active_sessions.pin_anchor(
                        current_session,
                        AnchorRecord(
                            participants=[
                                Participant(user_id=user_id, nickname=nickname or user_id, joined_ts=now_ms)
                            ],
                            # 双字段分型:模型可见 m_id 取来源消息的插件编号,
                            # 平台 quote ID 只作内部归并匹配,不进模型可见文本。
                            m_id=current_buffered.id,
                            platform_message_id=(
                                str(trigger_msg_id) if trigger_msg_id is not None else None
                            ),
                            text=(text or "")[:200],
                            ts=now_ms,
                        ),
                        # master_ids 必须拆前缀——
                        # admin_users(user_lists.yaml)是“adapter:id”复合键,
                        # 而 commissioner_id 是裸 user_id,直接比恒不命中,该槽形同虚设。
                        # 复用 approvals 同款拆法:只取当前适配器名下的裸 id,跨平台不串。
                        master_ids=set(admin_user_ids(set(user_lists.load_user_lists().admin_users), adapter_name)),
                        max_age_ms=chat_cfg.anchor_max_age_sec * 1000,
                        now_ms=now_ms,
                    )
                    logger.info(
                        f"[ACP reactive] pin_anchor {'pinned' if pinned else 'declined'} "
                        f"(group={group_id} user={user_id} msg_id={trigger_msg_id})"
                    )

        # answered 改模型自答自标——
        # 信封 answer_anchor=委托人 id|"all",回复真发出才标记(与 pin 同门槛,
        # 收窗轮不标记)。错填不静默丢:值校验在钉锚委托人集合,非法值走插件
        # 便签反馈通道,下一轮贴回模型自修正(解挂不差一轮聊天)。
        answer_anchor = ctl["answer_anchor"]
        if answer_anchor and not ctl["should_exit_active"]:
            who = "all" if answer_anchor is True else str(answer_anchor)
            valid_ids = _mcp.active_sessions.pinned_commissioners(adapter_name, group_id)
            if who != "all" and who not in valid_ids:
                task_notes.push_plugin_note(
                    _feedback_scope_key(adapter_name, False, user_id, group_id),
                    "answer-anchor-invalid",
                    f"你上一轮填的 answer_anchor={who} 不在当前在钉锚委托人集合"
                    f"（{sorted(valid_ids) or '空'}），已忽略；要标应答请填在钉委托人的 id 或 all",
                    cooldown_sec=0,
                )
                logger.info(
                    f"[ACP reactive] answer_anchor invalid: who={who!r} "
                    f"pinned={sorted(valid_ids)} (group={group_id})"
                )
            else:
                marked_anchors = _mcp.active_sessions.mark_anchor_answered(adapter_name, group_id, who)
                if marked_anchors:
                    logger.info(
                        f"[ACP reactive] anchor answered: who={who} count={marked_anchors} (group={group_id})"
                    )

        # 本部署补丁: 模型可控松锚。值=委托人
        # user_id 或 "all"(bool true 宽容视同 all)。ephemeral 无注册窗口,
        # release 按 key 查管理器,自然 no-op。位置在 answer 之后(alive/103):
        # 同轮 answer+release 是“标记完结并松锚”的合法组合,不可颠倒。
        release_anchor = ctl["release_anchor"]
        if release_anchor:
            who = "all" if release_anchor is True else str(release_anchor)
            released = _mcp.active_sessions.release_anchor(adapter_name, group_id, who)
            if released:
                logger.info(
                    f"[ACP reactive] anchor released: who={who} count={released} (group={group_id})"
                )

    pacer = _SegmentPacer(chat_cfg.reply_segment_interval_sec, delivery_is_current)
    pacer.completed_at = _live_state["last_sent_at"]
    for unit_index, ((decision, unit), delivery) in enumerate(zip(pairs, contexts, strict=True)):
        live_outcome = _live_state["outcomes"].get(id(decision))
        if id(decision) in streamed_ids and (
            (live_outcome and live_outcome[0] == "sent")
            or (live_outcome is None and not (decision or {}).get("_live_delivery_failed"))
        ):
            sent_any = True
            live_sent = live_outcome[1] if live_outcome else None
            if live_sent:
                await _apply_sent_controls(
                    decision, live_sent, unit["body"], list(unit["media_urls"]),
                    _now_ms(), write_history=False,
                )
            continue
        if not await pacer.before_segment():
            return result
        cleaned_reply_text = unit["body"]
        media_urls = list(unit["media_urls"])
        file_paths = list(unit["file_paths"])

        # 正文内联 @ 保持原顺序；Reply 另从同一条 m:id 记录取平台 ID 和真实发送者，
        # 群聊按 QQ 原生段序在 Reply 后补被引用者 At，私聊不补。无映射仍降级普通正文。
        resolved_reply = resolve_reply(
            _mcp.message_buffer,
            adapter=adapter_name,
            group_id=group_id,
            owner_user_id=None,
            reply_to=control_intent.control_value(decision, "reply_to"),
            log_tag="ACP reactive",
        )
        reply_qq_message_id = resolved_reply.qq_message_id if resolved_reply else None
        sent_any = True
        sent = await _send_terminal_primary(
            result, unit_index, unit,
            bot=bot,
            target=target,
            reply_qq_message_id=reply_qq_message_id,
            reply_at_user_id=resolved_reply.reply_at_user_id if resolved_reply else None,
            adapter_name=adapter_name,
            delivery=delivery,
        )
        if not delivery_is_current():
            return result
        if sent:
            pacer.sent()
        # 本部署补丁:本地文件跟在文本消息之后上传。
        files = await send_local_files(
            bot=bot, target=target, file_paths=file_paths, adapter_name=adapter_name,
            component_prefix=_batch_file_prefix(unit_index),
            delivery=delivery,
        )
        if not delivery_is_current():
            return result
        if files:
            pacer.sent()
        logger.debug(
            f"[ACP reactive] sent adapter={adapter_name} group={group_id} "
            f"ok={bool(sent)} text_len={len(cleaned_reply_text)} media={len(media_urls)} "
            f"reply_to={decision.get('reply_to')!r} reply_resolved={reply_qq_message_id is not None}"
        )
        # 发送成功后登记 NB 便签和已协商的续跑请求。
        if sent:
            await _post_send_feedback(
                key=_turn_fb_key, reply_text=cleaned_reply_text, bot=bot, target=target,
                adapter_name=adapter_name, user_id=user_id, group_id=group_id,
                is_private=False,
                suppress_recursion=(current_buffered is not None and current_buffered.origin.suppresses_feedback),
                not_final=bool(decision.get("not_final")), deferred_relay=deferred_relay if getattr(sent, "msg_ids", None) else None,
            )

        # 用 send 完成时的 wall clock,不复用入参 now_ms。
        # 入参 now_ms 是 _handle_reactive_path 进函数那一刻抓的, chat() + send 可能耗时
        # 任意长(例如 ACP 工具调用累加),复用入参会让群窗按过早的时刻续期。
        # 既有控制(发言开窗/touch/mark)在共享 helper 内复用同一个 reply_now_ms 快照,
        # 既校正 stale 入参,又避免多次读时钟在字段间引入毫秒级偏差。
        await _apply_sent_controls(
            decision, sent, cleaned_reply_text, media_urls, _now_ms(),
            write_history=True,
        )
        _finish_history(
            result, sent,
            wrote_history=bool(sent and _mcp.message_buffer is not None),
            component_id=_history_component(unit_index),
        )
    # 轮级退窗的统一收尾：整组所有份都发完（含空 body 份）之后统一收窗；世代保护见 _close_group_exit_window。
    _close_group_exit_window("group_done")
    if not sent_any:
        # 全部份都没有发送(静默／全部被业务拦截)：按既有销账语义收口，禁止对账补投。
        _settle(
            result,
            "silent", "empty_content",
        )
    _finalize_delivery(result)
    await _finish_relay(result, deferred_relay, key=_turn_fb_key, bot=bot, target=target,
                        delivery_generation=delivery_generation, adapter_name=adapter_name,
                        user_id=user_id, group_id=group_id, is_private=False)
    return result


# 同层互调(turns↔relay)与 turns→feedback 的顶部 import 会构成
# feedback→relay→turns 加载环;统一置底,由入口层 message.py 首载本域、
# 全部 def 就位后再解析。
from .message_feedback import (
    _feedback_scope_key,
    _fire_continuation,
    _make_approval_notify,
    _post_send_feedback,
)
from .message_relay import (
    _handle_passive_path,
    _handle_reactive_path,
    _spawn_pending_refire,
)