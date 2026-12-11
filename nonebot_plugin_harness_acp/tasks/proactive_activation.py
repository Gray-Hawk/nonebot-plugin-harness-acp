"""T2 + 0~T3：定时隐性激活。

会话超时后（无活跃窗口、无 in-flight turn），每隔 T2 秒 + 0~T3 随机偏移检查一次：
若 max(now-T4, 上次检查时刻) 以来群里有新消息，跑一发无窗口的临时 reactive turn
（ephemeral），最多推 history_message_limit 条，由模型自决是否发言；无新消息则不触发。
巡查使用合成的检查提示，不作为真人消息入库。

窗口语义(定案):定时激活本身不开窗;LLM 真发言则由 _run_reactive_turn 的
“发言即开窗”逻辑开窗;沉默则群保持失聪,等下一个 @/引用/关键词/定时命中。

per-group 状态是内存态:重启丢失的后果只是首轮把上次检查点当成 0,
即按 now-T4 取窗口,多推一点旧消息,可接受。
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque

from nonebot import logger, require

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler

from .. import mcp as _mcp  # lazy access to runtime singletons
from ..core.chat_config import gemini_strict_mode, load_chat_config
from ..core.fault_breaker import group_fault_breaker
from ..core.bg_tasks import spawn_bg_task
from ..core.inflight import make_inflight_key
from ..core.session import session_domain
from ..core.message_origin import MessageOrigin, MessageSource

# 调度 tick 周期:实际触发节奏由 per-group 的 _next_check_at 控制(T2+T3 随机),
# tick 只是驱动节拍,30s 粒度对分钟级 T2 足够。
_TICK_SEC = 30

_next_check_at: dict[tuple[str, str], float] = {}
_last_check_at: dict[tuple[str, str], float] = {}

# 巡查采用全局串行队列：到龄群进队列去重，全局同一时刻最多 1 发巡查 turn 在跑，
# 避免多群同时到龄并发占满上游并发槽位；失败即弃不重试，下轮再查。
_patrol_queue: deque[tuple[str, str, dict]] = deque()
_patrol_queued: set[tuple[str, str]] = set()
_patrol_running = False

_PROACTIVE_PROMPT = (
    "（定时巡查：以上是群里最近的新消息，请自行判断是否值得发言。"
    "本模式不使用工具推送，想说话就按当前会话的决策协议输出正文；"
    "没什么可说的就输出静默决策）"
)


def _enqueue_patrol(adapter: str, scope_id: str, kwargs: dict) -> bool:
    """到龄群进巡查队列(按群去重)。返回是否真入队(已排队= False)。"""
    if (adapter, scope_id) in _patrol_queued:
        return False
    _patrol_queue.append((adapter, scope_id, kwargs))
    _patrol_queued.add((adapter, scope_id))
    return True


async def _drain_patrol_queue(run_one) -> None:
    """串行消费巡查队列(全局同一时刻最多 1 发巡查 turn)。

    run_one 失败（含传输错误/异常）只记日志即弃——巡查 turn 可安全丢弃，
    不重试、不向群里贴错误反馈，下轮再查。
    finally 复位 _patrol_running:中途异常也不能把队列永久锁死。
    """
    global _patrol_running
    try:
        while _patrol_queue:
            adapter, scope_id, kwargs = _patrol_queue.popleft()
            _patrol_queued.discard((adapter, scope_id))
            # 入队到点火可能隔几分钟
            # (串行队列前车未走),期间窗口转活跃/有 turn 在跑 → 本轮直接弃。
            # tick 入口的检查只是便宜前置过滤,这道才是执行时的真实闸门。
            recheck_ms = int(time.time() * 1000)
            if _mcp.active_sessions is not None and _mcp.active_sessions.is_alive_for_trigger(adapter, scope_id, recheck_ms):
                logger.info(f"[ACP proactive] 点火前复查: 窗口已活跃,本轮弃 {adapter}/{scope_id}")
                continue
            if _mcp.inflight is not None and _mcp.inflight.is_inflight(make_inflight_key(adapter, False, "", scope_id)):
                logger.info(f"[ACP proactive] 点火前复查: turn 在跑,本轮弃 {adapter}/{scope_id}")
                continue
            logger.info(f"[ACP proactive] 串行点火: {adapter}/{scope_id} (队列余 {len(_patrol_queue)})")
            try:
                await run_one(**kwargs)
            except Exception as exc:
                logger.warning(f"[ACP proactive] 巡查 turn 异常即弃 {adapter}/{scope_id}: {exc}")
    finally:
        _patrol_running = False


def register_proactive_activation() -> None:
    """T2 + 0~T3 定时隐性激活：固定 30s tick，每拍现读 chat_config 巡查键。

    手动重载即时生效,无需重建调度:proactive_interval_sec=0 时本拍跳过(关闭)。
    per-group 的 _next_check_at 状态在开关翻转后自然续用,不重建。
    """

    @scheduler.scheduled_job("interval", seconds=_TICK_SEC, id="acp_proactive_activation")
    async def _tick() -> None:
        if (
            _mcp.bot_registry is None
            or _mcp.message_buffer is None
            or _mcp.active_sessions is None
            or _mcp.inflight is None
        ):
            return
        cfg = load_chat_config()
        # Gemini 严格模式或故障熔断开启：群主动巡查整体停用。
        if gemini_strict_mode() or group_fault_breaker.is_tripped():
            return
        if cfg.proactive_interval_sec <= 0:
            return
        # 延迟导入:handlers 依赖 mcp 运行时单例,模块级互import 会成环
        from ..handlers.message_relay import _handle_reactive_path

        now = time.time()
        now_ms = int(now * 1000)
        interval = cfg.proactive_interval_sec

        # 同一 QQ 群可能有多个 QQTPC transport 路由（断线残留/双驱动）。巡查状态与
        # 判重按业务会话域——同一域+群只巡查一次，取最近一次真实感知的路由。
        targets: dict[tuple[str, str], tuple[str, str, int]] = {}
        for adapter, scope, scope_id in _mcp.bot_registry.known():
            if scope != "group":
                continue
            domain = session_domain(adapter)
            key = (domain, scope_id)
            entry = _mcp.bot_registry.get(adapter, "group", scope_id)
            seen_at = int(getattr(entry, "last_seen_at", 0) or 0)
            if key not in targets or seen_at > targets[key][2]:
                targets[key] = (adapter, scope_id, seen_at)

        for (domain, scope_id), (adapter, _scope_id, _seen) in targets.items():
            if not cfg.proactive_group_enabled(adapter, scope_id):
                continue
            gkey = (domain, scope_id)
            if now < _next_check_at.get(gkey, 0):
                continue

            # 无论本次是否触发,都先排下一次:T2 + random(0, T3)
            jitter = random.uniform(0, cfg.proactive_jitter_sec) if cfg.proactive_jitter_sec > 0 else 0.0
            _next_check_at[gkey] = now + interval + jitter

            # 触发条件三查:无活跃窗口、无 in-flight turn、窗口内有新消息
            if _mcp.active_sessions.is_alive_for_trigger(adapter, scope_id, now_ms):
                continue
            if _mcp.inflight.is_inflight(make_inflight_key(adapter, False, "", scope_id)):
                continue

            since_ms = max(
                now_ms - cfg.proactive_window_sec * 1000,
                int(_last_check_at.get(gkey, 0) * 1000),
            )
            _last_check_at[gkey] = now
            # get_recent 返回新→旧;过滤保留顺序,条数上限 N2 天然满足(超了取最新)
            msgs = [
                m
                for m in _mcp.message_buffer.get_recent(adapter, scope_id, cfg.history_message_limit)
                if m.ts >= since_ms and not m.is_bot
            ]
            if not msgs:
                continue

            entry = _mcp.bot_registry.get(adapter, "group", scope_id)
            if entry is None:
                continue
            from nonebot import get_bot

            try:
                bot = get_bot(entry.bot_self_id)
            except (KeyError, ValueError) as exc:
                logger.warning(f"[ACP proactive] bot offline, skip {adapter}/{scope_id}: {exc}")
                continue

            logger.info(
                f"[ACP proactive] due,进串行队列: {adapter}/{scope_id} "
                f"msgs={len(msgs)} window_sec={cfg.proactive_window_sec}"
            )
            # 阶段2c:并发点火 → 全局串行队列。kwargs 与旧 create_task 调用一致,
            # 由 worker 逐个 await(全局同一时刻最多 1 发巡查 turn 占槽)。
            _enqueue_patrol(
                adapter,
                scope_id,
                dict(
                    bot=bot,
                    target=entry.target,
                    adapter_name=adapter,
                    user_id="timer",
                    nickname="定时巡查",
                    group_id=scope_id,
                    text=_PROACTIVE_PROMPT,
                    image_urls=[],
                    is_direct=False,
                    addressed_to_bot=False,
                    now_ms=now_ms,
                    ephemeral=True,
                    droppable=True,  # 巡查天生可弃:撞在跑 turn 不占 followup 槽
                    origin=MessageOrigin.synthetic(MessageSource.PATROL),
                    recent_override=msgs,
                ),
            )

        # 队列非空且 worker 未跑 → 点火 worker(单事件循环内 check-then-set 无竞态)
        global _patrol_running
        if _patrol_queue and not _patrol_running:
            _patrol_running = True
            spawn_bg_task(_drain_patrol_queue(_handle_reactive_path))

    initial = load_chat_config()
    if initial.proactive_interval_sec > 0:
        logger.info(
            f"[ACP] T2 定时隐性激活已启用: 间隔 {initial.proactive_interval_sec}s"
            f" + 0~{initial.proactive_jitter_sec}s 随机,"
            f" 窗口 {initial.proactive_window_sec}s, 上限 {initial.history_message_limit} 条"
        )
    else:
        logger.info("[ACP] T2 定时隐性激活 tick 已注册(当前关闭:0=跳过)")
