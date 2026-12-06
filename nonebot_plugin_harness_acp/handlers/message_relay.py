"""IM admission, inflight queue/refire, and NB follow-up queue."""

from __future__ import annotations

import asyncio
import time

import nonebot_plugin_alconna as alconna
from nonebot import get_bot, get_bots, logger
from nonebot.adapters import Bot

from .. import mcp as _mcp  # lazy access to runtime singletons
from ..adapter_norm import normalize_adapter_name
from ..core import platform_compat, rate_bucket, user_lists
from ..core.inflight import (
    PendingEntry,
    PendingRoute,
    make_inflight_key,
)
from ..core.message_origin import MessageOrigin, MessageSource
from ..core.message_buffer import (
    BufferedMessage,
)
from ..core.bg_tasks import spawn_bg_task
from ..core.session import session_domain
from .message_turns import (
    _current_delivery_generation,
    _run_passive_turn,
    _run_reactive_turn,
)
from .message_ingress import (
    _now_ms,
)
from .message_perception import (
    UNSPECIFIED_TRIGGER,
    _claim_event_db_id,
    _platform_receipt_id,
)
from .message_feedback import (
    _sweep_ts_marks,
)


_chain_counts: dict[tuple[tuple[str, str], str], int] = {}
# (scope_key, kind) → 最近一次点火时刻(内存兜底淘汰用,不参与计数语义;
# 单独维护时间戳以保持 _chain_counts 的 int 计数不变，既有回归按整数断言)
_chain_touched: dict[tuple[tuple[str, str], str], float] = {}

# 私聊排队汇总成批：
# turn 收尾→接力的边界才是链式连发的真凶——slot 一释放,尾随消息就各自 try_enter
# 成功、各自开一轮;而每个接力 turn 本身又是一整轮 LLM,期间新消息继续补货。
# 修法:收尾发现 pending 非空时不立即 pop+refire,而是**先不释放 slot**、等一个聚合窗,
# 窗内新到消息经 try_enter 自然入队并同委托人合并(现成机制),窗后一次性 pop 开轮。
# **全量启用**(不限长 turn);窗长按候选区间 3-5s 定稿 4s
# (对齐应答防抖量级:防抖 2.5s 只覆盖同 turn 内的碎片,治不了跨 turn 边界)。
_QUEUE_AGGREGATE_WINDOW_SEC = 4.0

def _chain_allow(key: tuple[str, str], kind: str, limit: int) -> bool:
    """同 scope 连续计数未达上限 → 允许点火。"""
    if time.time() - _chain_touched.get((key, kind), 0) >= 3600:
        _chain_counts.pop((key, kind), None)
        _chain_touched.pop((key, kind), None)
    return _chain_counts.get((key, kind), 0) < limit

def _chain_bump(key: tuple[str, str], kind: str) -> None:
    _chain_counts[(key, kind)] = _chain_counts.get((key, kind), 0) + 1
    _chain_touched[(key, kind)] = time.time()
    # 链条计数只在“连续点火”期间有意义,对端不再说话的残留按闲置淘汰
    _sweep_ts_marks(_chain_touched, time.time() - 3600, companions=(_chain_counts,))

def _fire_followup_turn(
    *,
    key: tuple[str, str],
    tag: str,
    prompt: str,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    is_private: bool,
    delivery_generation: int,
    relay_parent: str,
) -> None:
    """Queue a machine follow-up without assigning a human message ID."""
    if not tag.startswith("relay:"):
        return
    if delivery_generation != _current_delivery_generation(adapter_name, is_private, user_id, group_id):
        return
    logger.info(f"[ACP] queued continuation ({tag}) {key}")
    origin = MessageOrigin.synthetic(MessageSource.FEEDBACK_RELAY)
    if is_private:
        spawn_bg_task(
            _handle_passive_path(
                bot=bot, target=target, adapter_name=adapter_name,
                user_id=user_id, nickname=origin.display_label, group_id=None,
                text=prompt, image_urls=[], is_private=True,
                now_ms=_now_ms(), origin=origin, delivery_generation=delivery_generation, relay_parent=relay_parent,
            )
        )
    else:
        spawn_bg_task(
            _handle_reactive_path(
                bot=bot, target=target, adapter_name=adapter_name,
                user_id=user_id, nickname=origin.display_label, group_id=group_id,
                text=prompt, image_urls=[], is_direct=False,
                addressed_to_bot=False, now_ms=_now_ms(), ephemeral=True,
                origin=origin, delivery_generation=delivery_generation, relay_parent=relay_parent,
            )
        )

async def _pop_pending_after_aggregate_window(
    key: tuple[str, str], *, after_ts: int, aggregate: bool
) -> PendingEntry | None:
    """turn 收尾取下一发:私聊被动路径先等一个聚合窗,把尾随消息并进同一条目。

    实现点(规划书 §4.2)。设计要点:
      - 还有 pending 时**不释放 slot**,先 await 聚合窗——窗内新到消息经 try_enter
        自然落队、并入同委托人条目(_merge_pending_message);窗满再一次性 pop 开轮。
        slot 一旦释放,尾随消息就会各自 try_enter 成功、各自开一轮,这正是要治的
        “跨 turn 边界连发”——所以合并只能靠“不释放 slot + 窗内等待”达成。
      - pending 为空(含只有过期条目)时立即返回,秒回场景零额外延迟。
      - aggregate 只在私聊被动路径为 True:reactive 路径与群聊被动路径(active
        session 关闭时的兜底)行为完全不变。

    取队判据走 peek_next_pending(非破坏读,与 pop 同规则),确认有货才等窗。
    """
    assert _mcp.inflight is not None
    if aggregate and _mcp.inflight.peek_next_pending(key, after_ts=after_ts) is not None:
        logger.debug(
            f"[ACP queue-aggregate] 等聚合窗 {_QUEUE_AGGREGATE_WINDOW_SEC}s key={key}"
        )
        await asyncio.sleep(_QUEUE_AGGREGATE_WINDOW_SEC)
    return _mcp.inflight.pop_next_pending(key, after_ts=after_ts)

def _claim_trigger_id(adapter_name, bot, target, event_msg_id, origin, trigger_db_id):
    if not origin.allows_store:
        return None
    if trigger_db_id is not UNSPECIFIED_TRIGGER:
        return trigger_db_id
    return _claim_event_db_id(adapter_name, _platform_receipt_id(adapter_name, bot, target, event_msg_id)) or None


async def _handle_passive_path(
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
    nickname: str | None = None,
    event_msg_id: str | int | None = None,
    origin: MessageOrigin,
    trigger_db_id=UNSPECIFIED_TRIGGER,
    rows=None,
    delivery_generation: int | None = None,
    source_event_id: str | None = None,
    relay_parent: str | None = None,
):
    """Passive 外壳:inflight 占位 → _run_passive_turn → 合并重燃。

    与 reactive 同形,key 含 private/group 前缀区分。origin 是文本来源唯一事实，
    路由 user_id、昵称和 m:id 不再参与来源推断。
    """
    assert _mcp.inflight is not None

    key = make_inflight_key(adapter_name, is_private, user_id, group_id)
    if relay_parent is not None and _mcp.inflight.is_inflight(key):
        return  # A system continuation must not merge with a user's queued input.
    if delivery_generation is None:
        delivery_generation = _current_delivery_generation(adapter_name, is_private, user_id, group_id)

    current_buffered = BufferedMessage(
        ts=now_ms,
        adapter=adapter_name,
        group_id=group_id,
        user_id=user_id,
        nickname=nickname or user_id,
        content=text,
        origin=origin,
        image_urls=list(image_urls),
        sticker_urls=list(sticker_urls or []),
        reply_to_ts=None,
        is_bot=False,
        delivery_generation=delivery_generation,
        source_event_id=source_event_id,
        relay_parent=relay_parent,
    )
    # 只有可入库来源才能领 perception 挂号的真 id；来源与事件号各管各的。
    current_buffered.id = _claim_trigger_id(adapter_name, bot, target, event_msg_id, origin, trigger_db_id)
    render_rows = list(rows or [current_buffered])

    if (
        _mcp.inflight.try_enter(
            key,
            current_buffered,
            is_direct=True,  # passive 路径对应私聊直说触发
            original_msg_id=event_msg_id,
            now_ms=now_ms,
            commission=True,  # passive/私聊直说都按委托排队,不做闲聊 followup 合并
            fragments=render_rows,
            route=PendingRoute(bot, target, "passive"),
        )
        != "entered"
    ):
        return

    should_refire = False
    try:
        result = await _run_passive_turn(
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            user_id=user_id,
            group_id=group_id,
            text=text,
            image_urls=image_urls,
            sticker_urls=sticker_urls,
            is_private=is_private,
            now_ms=now_ms,
            current_buffered=current_buffered,
            current_rows=render_rows,
        )
        # An ACP failure ends this prompt, not the independent private inputs
        # waiting for their first submission. Keep their original generation.
        should_refire = is_private or not (result is not None and result.is_transport_error)
    except Exception:
        logger.exception(f"[ACP] passive turn raised; dropping pending for {key}")
        should_refire = False
        raise
    finally:
        if not should_refire:
            _mcp.inflight.exit(key)
        else:
            # 私聊被动路径的收尾边界先过聚合窗——窗内尾随消息
            # 并入同一条目后一次性开轮;窗内 slot 不释放(见 helper docstring)。
            pending_entry = await _pop_pending_after_aggregate_window(
                # 拆批渲染落地后批内每条碎片各自持真实 m:id，私聊被动路径可安全启用聚合窗。
                key, after_ts=current_buffered.ts, aggregate=is_private
            )
            if pending_entry is None:
                _mcp.inflight.exit(key)
            else:
                _spawn_pending_refire(key, pending_entry, depth=1)

async def _handle_reactive_path(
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
    event_msg_id: str | int | None = None,
    ephemeral: bool = False,
    droppable: bool = False,
    recent_override: list[BufferedMessage] | None = None,
    replied_msg_id=None,
    context_limit: int | None = None,
    origin: MessageOrigin,
    trigger_db_id=UNSPECIFIED_TRIGGER,
    rows=None,
    delivery_generation: int | None = None,
    source_event_id: str | None = None,
    relay_parent: str | None = None,
):
    """Reactive 外壳:inflight 占位 → 调 _run_reactive_turn → finally 合并重燃。

    coalesce 语义:in-flight 期间到来的新触发不并发跑;委托 @ 进按委托人分键的
    FIFO 队列(总 2/每人 1 由 3 调 2),旁观闲聊只留一个最新 followup。本发完成后
    pop_next_pending 取下一发,用 create_task 起 _refire 接力,本 task 立即 return,
    不阻塞 NoneBot 事件循环。

    ephemeral / recent_override / context_limit(本部署新增)原样透传给
    _run_reactive_turn,语义见该函数 docstring。ephemeral turn 没有窗口,
    租约本来就是 None 安全路径,照常走。
    """
    assert _mcp.inflight is not None and _mcp.active_sessions is not None

    # inflight key、current_buffered、db id 领号三件上移到门控之前：窄化门控要在此处
    # 探测 is_inflight 并可能直接 try_enter 合并，主流程下方复用同一份（领 id 是缓存
    # 一次性 pop，重复领会领空，故原调用点已删）。
    key = make_inflight_key(adapter_name, False, user_id, group_id)
    if relay_parent is not None and _mcp.inflight.is_inflight(key):
        return
    if delivery_generation is None:
        delivery_generation = _current_delivery_generation(adapter_name, False, user_id, group_id)
    current_buffered = BufferedMessage(
        ts=now_ms,
        adapter=adapter_name,
        group_id=group_id,
        user_id=user_id,
        nickname=nickname or user_id,
        content=text,
        origin=origin,
        image_urls=list(image_urls),
        sticker_urls=list(sticker_urls or []),
        reply_to_ts=None,
        is_bot=False,
        delivery_generation=delivery_generation,
        source_event_id=source_event_id,
        relay_parent=relay_parent,
    )
    # 只有可入库来源才能领 perception 挂号的真 id；来源与事件号各管各的。
    current_buffered.id = _claim_trigger_id(adapter_name, bot, target, event_msg_id, origin, trigger_db_id)
    render_rows = list(rows or [current_buffered])

    is_commission = addressed_to_bot and not user_lists.is_known_bot(user_id)

    # 图片门控(窄化)：active window + 非直说 + 纯图/纯表情包无文本。
    # 有在跑 turn → 照常 try_enter 入队合并 followup，消息到场但不点火；无在跑 turn
    # → 躺 buffer 等下个文本触发，语义同窄化前。直说（is_direct，如纯图+@）不受门控，
    # 照常走主流程点火（纯图+@ 照常点火的既有形态不退化）。
    # 合并分支排在 droppable/try_enter 之前是刻意设计：合并进在跑 turn 不是新点火，
    # 排队语义只管“能不能立刻开轮”，越权代拦会把 turn 进行中的合法跟帖一并吞掉。
    # 表情包入队时由 inflight 层保留文本占位。
    in_active = _mcp.active_sessions.is_alive_for_trigger(adapter_name, group_id, now_ms)
    if in_active and not is_direct and (image_urls or sticker_urls) and not text.strip():
        if _mcp.inflight.is_inflight(key):
            # slot 已被占，try_enter 只排队不点火，天然满足“不点火但到场”。
            inflight_result = _mcp.inflight.try_enter(
                key,
                current_buffered,
                is_direct=is_direct,
                original_msg_id=event_msg_id,
                now_ms=now_ms,
                addressed_to_bot=addressed_to_bot,
                ephemeral=ephemeral,
                commission=is_commission,
                fragments=render_rows,
                route=PendingRoute(bot, target, "reactive"),
            )
            logger.debug(
                f"[ACP reactive] merged media-only into running turn "
                f"(group={group_id} user={user_id} result={inflight_result})"
            )
            return
        logger.debug(
            f"[ACP reactive] media-only passive in-window msg stays buffered "
            f"(group={group_id} user={user_id}); awaiting next text trigger"
        )
        return

    # droppable=True 的合成轮(巡查)
    # 撞在跑 turn 直接丢弃——“巡查天生可弃”,不占 followup 槽不接力,否则活跃期
    # 巡查会在用户 turn 结束后不请自来。
    if droppable and _mcp.inflight.is_inflight(key):
        logger.debug(f"[ACP reactive] droppable turn discarded (inflight busy): group={group_id}")
        return
    # 调度观测(规划书 §11):只记本次入口的最终动作,不记正文。
    # 防抖等待仍由入口防抖的 DEBUG 记录;这里补上“立即开轮 / inflight 合流”的
    # INFO 级区分,填掉旧冷却 DEBUG 丢弃日志消失后的定位空档。
    logger.info(
        f"[ACP sched] reactive entry group={group_id} user={user_id} "
        f"direct={is_direct} addressed={addressed_to_bot} commission={is_commission} "
        f"ephemeral={ephemeral} inflight_busy={_mcp.inflight.is_inflight(key)}"
    )
    inflight_result = _mcp.inflight.try_enter(
        key,
        current_buffered,
        is_direct=is_direct,
        original_msg_id=event_msg_id,
        now_ms=now_ms,
        addressed_to_bot=addressed_to_bot,
        # 条目自带 ephemeral——接力时按
        # “这条排队消息自己的无窗判定”跑,不再被发包 turn 的值污染。
        ephemeral=ephemeral,
        commission=is_commission,  # 群聊只有平台确认冲 bot 的人类 @ 才进委托队列
        fragments=render_rows,
        route=PendingRoute(bot, target, "reactive"),
    )
    if inflight_result != "entered":
        logger.debug(f"[ACP] queued behind in-flight turn ({key}, {inflight_result})")
        return

    # should_refire_pending=False 仅在 _run_reactive_turn 抛异常时:那是 plugin
    # 自己的 bug,不该把 pending 回放(可能立刻再炸)。transport_error 是上游
    # 故障（ACP 超时或连接错误）,pending 里的下一发(特别是 explicit @)仍要
    # refire,不能被静默吞掉。
    should_refire_pending = False
    # 租约:本 turn 跑多久,活跃窗就至少活多久。慢 turn(生图 / 长工具链)跨过 TTL 后,
    # 收尾的 touch / mark_bot_replied 和 pending 的 refire 全都依赖窗口还在。
    lease = _mcp.active_sessions.begin_turn(adapter_name, group_id)
    try:
        await _run_reactive_turn(
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            user_id=user_id,
            nickname=nickname,
            group_id=group_id,
            text=text,
            image_urls=image_urls,
            sticker_urls=sticker_urls,
            is_direct=is_direct,
            addressed_to_bot=addressed_to_bot,
            now_ms=now_ms,
            trigger_msg_id=event_msg_id,
            ephemeral=ephemeral,
            recent_override=recent_override,
            context_limit=context_limit,
            replied_msg_id=replied_msg_id,
            current_buffered=current_buffered,
            current_rows=render_rows,
        )
        should_refire_pending = True
    except Exception:
        logger.exception(f"[ACP] reactive turn raised; dropping pending for {key}")
        raise
    finally:
        # 先还租约(剩余窗口不足时在这里垫到下限),再决定要不要接力 —— 顺序反了
        # 就等于让 refire 去撞一个刚死的窗口。
        _mcp.active_sessions.end_turn(lease, now_ms=_now_ms())
        if not should_refire_pending:
            _mcp.inflight.exit(key)
        else:
            # 群聊 reactive 路径**不启用**聚合窗(有群级防抖合并先例,
            # 另行核实再说)——aggregate=False 走同一 helper 保持出队语义单点。
            pending_entry = await _pop_pending_after_aggregate_window(
                key, after_ts=current_buffered.ts, aggregate=False
            )
            if pending_entry is None:
                _mcp.inflight.exit(key)
            else:
                _spawn_pending_refire(key, pending_entry, depth=1)

def _spawn_pending_refire(key, entry: PendingEntry, *, depth: int) -> None:
    """Consume only the admitted native route; never inherit the last turn's bot."""
    route, row = entry.route, entry.msg
    private = row.group_id is None
    peer = row.user_id if private else row.group_id
    if (
        route is None or bool(route.target.private) != private or str(route.target.id) != str(peer)
        or not platform_compat.native_route_matches(route.bot, row.adapter)
        or make_inflight_key(row.adapter, private, row.user_id, row.group_id) != key
    ):
        logger.error(f"[ACP] queued input lost its native route; stopping refire {key}")
        assert _mcp.inflight is not None
        _mcp.inflight.exit(key)
        return
    spawn_bg_task(_refire(
        key=key, trigger_msg=row, current_rows=entry.fragments,
        is_direct=entry.is_direct, addressed_to_bot=entry.addressed_to_bot,
        original_msg_id=entry.original_msg_id, depth=depth,
        mode=route.mode, ephemeral=entry.ephemeral,
        bot=route.bot, target=route.target, adapter_name=row.adapter, group_id=row.group_id,
    ))


async def _refire(
    *,
    key,
    trigger_msg: BufferedMessage,
    is_direct: bool,
    original_msg_id: str | int | None,
    depth: int,
    mode: str,
    addressed_to_bot: bool = False,
    ephemeral: bool = False,
    # 拆批 fragments 序列(alive/103 §14.2):来自 pending_entry.fragments,
    # None=无拆批信息走单行旧路径。
    current_rows=None,
    bot: Bot,
    target,
    adapter_name: str,
    group_id,
):
    """链式重燃。fire-and-forget,深度上限 MAX_REFIRE_DEPTH。

    ephemeral(本部署新增)沿重燃链透传:临时 turn 期间排进 pending 的
    keyword-soft 命中需要以同样的无窗口方式续跑,否则会在 _run_reactive_turn
    入口的 get_if_trigger_alive 处被当“窗口没了”误吞。显式 pending 不受影响——
    显式触发在 dispatch 时已 trigger() 开窗,get_if_trigger_alive 必然命中。"""
    from ..core.inflight import MAX_REFIRE_DEPTH

    assert _mcp.inflight is not None

    # 表情包无需在此降级:队列不承载表情包——入队时点
    # 已在 inflight 层剥离成 [表情包] 文本占位(见 core/inflight.py
    # _strip_stickers_for_queue),接力出来的条目 sticker_urls 恒为空。
    # 字节在到达时已入库,召回路径不受影响。

    # now_ms 用 wall-clock 而不是 trigger_msg.ts:_run_*_turn 内部用它做
    # get_if_trigger_alive 的 TTL 校验、active_sessions.touch 的滑动续期、以及 bot
    # 自己回复的 BufferedMessage.ts。如果用 trigger 时间会导致 touch 后窗口
    # 比预期早 N 秒过期、bot 回复时间戳倒退。trigger_msg.ts 只用于跟帖时序判断，
    # 委托接力按 FIFO，不以聚合时间判定其他条目是否已被覆盖。
    refire_now_ms = _now_ms()
    private_passive = mode == "passive" and group_id is None
    refire_rows = list(current_rows or [trigger_msg])
    refire_text = "\n".join(row.content for row in refire_rows if row.content)
    # 内联收集口径与触发入口一致(own + 引用图;分型入库后引用图不再并进
    # image_urls,接力若只读 image_urls 会静默少内联引用图)。
    refire_images = []
    for row in refire_rows:
        for url in (*row.image_urls, *row.quote_image_urls):
            if url not in refire_images:
                refire_images.append(url)

    # 接力不再有 post-reply 冷却闸:排队条目在到达时已过入口资格与防抖,
    # 该不该再答应由接力轮的 ACP 终态决定，而不是被时间窗越权替模型决定。
    lease = None
    if mode == "reactive" and group_id is not None and _mcp.active_sessions is not None:
        lease = _mcp.active_sessions.begin_turn(adapter_name, str(group_id))

    should_refire = False
    try:
        if mode == "reactive":
            assert group_id is not None
            result = await _run_reactive_turn(
                bot=bot,
                target=target,
                adapter_name=adapter_name,
                user_id=trigger_msg.user_id,
                nickname=trigger_msg.nickname,
                group_id=group_id,
                text=refire_text,
                image_urls=refire_images,
                sticker_urls=list(trigger_msg.sticker_urls),
                is_direct=is_direct,
                addressed_to_bot=addressed_to_bot,
                now_ms=refire_now_ms,
                trigger_msg_id=original_msg_id,
                ephemeral=ephemeral,
                current_buffered=trigger_msg,
                current_rows=refire_rows,
            )
        else:
            result = await _run_passive_turn(
                bot=bot,
                target=target,
                adapter_name=adapter_name,
                user_id=trigger_msg.user_id,
                group_id=trigger_msg.group_id,
                text=refire_text,
                image_urls=refire_images,
                sticker_urls=list(trigger_msg.sticker_urls),
                is_private=trigger_msg.group_id is None,
                now_ms=refire_now_ms,
                current_buffered=trigger_msg,
                current_rows=refire_rows,
            )
        # Like the initial reactive/private hop, advance independent pending
        # inputs on an ACP transport error; the failed prompt is never requeued.
        should_refire = mode == "reactive" or private_passive or not (
            result is not None and result.is_transport_error
        )
        if result is None and is_direct:
            # 兜底挂点(保留留痕,后续可能移除):排过队的直说触发被吞必须留痕。
            # 具体原因由 _run_*_turn 内部那条 drop 日志给出,这条负责点出“被吞的是
            # 一个排过队的 direct @”,两条合起来才够定位。
            logger.warning(
                f"[ACP] queued direct trigger produced no turn (key={key} depth={depth} msg_id={original_msg_id})"
            )
    except Exception:
        logger.exception(f"[ACP] refire raised at depth {depth}; dropping pending for {key}")
        should_refire = False
    finally:
        if lease is not None:
            _mcp.active_sessions.end_turn(lease, now_ms=_now_ms())
        if not should_refire:
            _mcp.inflight.exit(key)
            # B012 豁免: try 侧异常已被上方 except 捕获记录,不存在被吞的活异常;
            # refire 是独立 create_task 的旁路接力,CancelledError 窗口仅停机时。
            return  # noqa: B012
        pending_entry = await _pop_pending_after_aggregate_window(
            key,
            after_ts=trigger_msg.ts,
            # 接力轮的收尾边界是链式连发的另一半——私聊被动接力同样过聚合窗
            # (mode="passive" 且 group_id is None = 私聊);群聊接力/群聊被动保持不变。
            # 私聊聚合窗随 alive/103 恢复(拆批落地,批内碎片各有真实 m:id)。
            aggregate=private_passive,
        )
        if pending_entry:
            # The retiring turn still owns this slot, but its refire budget
            # does not carry into the new generation after Clear.
            previous_gen = trigger_msg.delivery_generation
            next_gen = pending_entry.msg.delivery_generation
            new_generation = previous_gen is not None and next_gen is not None and next_gen > previous_gen
            next_depth = 1 if new_generation else depth + 1
            if next_depth > MAX_REFIRE_DEPTH:
                # End this chain synchronously; an over-budget task scheduled
                # here could run after Clear and accidentally drop a new queue.
                _mcp.inflight.exit(key)
                logger.warning(f"[ACP] refire depth exceeded ({next_depth}); dropping pending {key}")
            else:
                _spawn_pending_refire(key, pending_entry, depth=next_depth)
        else:
            _mcp.inflight.exit(key)

async def route_synthesized_input(
    *,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    nickname: str | None,
    text: str,
    source: MessageSource,
    allow_passive: bool,
    addressed_to_bot: bool,
    now_ms: int,
):
    """合成消息的统一入口,供 notice handler 复用既有 message routing。

    派发规则(active_session 固定开启):
      - private (target.private=True) → 仅 allow_passive=True 才走 passive,否则跳过
      - group → 触发 active session 并走 reactive(synth 始终算 is_direct=True)

    `addressed_to_bot` 由合成方按事件语义给:平台确认事件指向 bot 本体(如戳 bot)
    才是 True;群级事件(如入群)虽然 explicit 触发,但不是“冲 bot 说的”,
    断言了就是对模型撒谎,还会让“被点名却静默”的 WARNING 变成噪音。

    `allow_passive` 只控制私聊兜底:
      - 戳一戳: True(私聊也开口)
      - 入群: False(群侧经 reactive 由 Agent 决定是否回复)
    """
    origin = MessageOrigin.synthetic(source)
    if target.private:
        if not allow_passive:
            return
        await _handle_passive_path(
            bot=bot,
            target=target,
            adapter_name=adapter_name,
            user_id=user_id,
            nickname=nickname,
            group_id=None,
            text=text,
            image_urls=[],
            is_private=True,
            now_ms=now_ms,
            origin=origin,
        )
        return

    # 群聊(active_session 固定开启)→ 显式触发 + reactive
    # (与 handle_message 显式触发同语义: 先 trigger,再 _handle_reactive_path)
    assert _mcp.active_sessions is not None
    _mcp.active_sessions.trigger(adapter_name, group_id or "", user_id, now_ms=now_ms)
    logger.info(f"[ACP notice] synthesized reactive trigger: {adapter_name}/{group_id} by {user_id}")
    await _handle_reactive_path(
        bot=bot,
        target=target,
        adapter_name=adapter_name,
        user_id=user_id,
        nickname=nickname,
        group_id=group_id,
        text=text,
        image_urls=[],
        is_direct=True,
        addressed_to_bot=addressed_to_bot,
        now_ms=now_ms,
        origin=origin,
    )


# Shared routing and quota helpers for direct IM tools.

def _resolve_wake_route(adapter_name: str, scope: str, scope_id: str):
    """解析 (bot, target):BotRegistry 优先,无 entry 时合成兜底。

    兜底先例:适配器过滤选 bot(同 core/approvals.py 的 get_bots 过滤) +
    alconna Target 合成构造(同 handlers/notices.py 的 _build_target)。
    返回 (bot, target);失败返回给调用方看的错误串(str)。
    """
    if _mcp.bot_registry is not None:
        entry = _mcp.bot_registry.get(adapter_name, scope, scope_id)  # type: ignore[arg-type]
        if entry is not None:
            try:
                return get_bot(entry.bot_self_id), entry.target
            except (KeyError, ValueError) as exc:
                return f"bot 离线(self_id={entry.bot_self_id}): {exc}"
    matched = sorted(
        (
            b
            for b in get_bots().values()
            if normalize_adapter_name(getattr(b.adapter, "get_name", lambda: "")()) == adapter_name
        ),
        key=lambda b: str(getattr(b, "self_id", "")),
    )
    if not matched:
        return (
            f"registry 无 entry 且无 {adapter_name} 适配器 bot 在线——"
            "目标重启后需先发言重建路由,或等 bot 上线后再试"
        )
    return (
        matched[0],
        alconna.Target(id=scope_id, private=(scope == "private"), adapter=adapter_name),
    )


def _wake_rate_limited(adapter_name: str, scope: str, scope_id: str) -> str | None:
    """令牌桶闸:取格成功 → None;超限 → 给调用方看的报错文案。"""
    limits = rate_bucket.load_wake_limits()
    bucket_key = f"{session_domain(adapter_name)}:{scope}:{scope_id}"
    if rate_bucket.try_acquire(bucket_key, capacity=limits.capacity, refill_seconds=limits.refill_seconds):
        return None
    wait = rate_bucket.seconds_until_next(bucket_key, refill_seconds=limits.refill_seconds)
    return (
        f"主动发送频率超限(每 target 容量 {limits.capacity} 格、每 {limits.refill_seconds}s 回 1 格),"
        f"约 {wait}s 后再试;不排队、不延后,请勿重试撞桶"
    )
