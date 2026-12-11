"""公开桥接层:群态查询、群消息读取、主动插话、主动退窗与出站外审空钩子。

供外部附属插件（例如独立的群聊插话判定插件）调用。只读主插件运行时状态，
不改变任何既有聊天、审批、熔断、压缩流程:

- 未装配运行时单例时全部查询返回“未就绪”，不抛异常；
- 未注册任何出站外审回调时 ``has_outbound_reviewers()`` 恒为 False，
  出站路径因此零额外 ``await``、零行为变化；
- 主动插话走 ``_handle_reactive_path`` 的 ephemeral + droppable 通道，
  与定时巡查同一条可弃路径，绝不新开窗口、不占 followup 槽。

第一版只提供外审钩子的注册表与执行器，不在本模块实现任何外审业务。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from nonebot import logger

from . import mcp as _mcp

# 单条出站外审回调的默认等待上限(秒)。超时一律 fail-open 放行，
# 绝不因为外审自身卡住而阻断群聊正常出站。
DEFAULT_REVIEW_TIMEOUT_SEC = 4.0

# 触发提示的固定尾巴:与定时巡查同构，要求主模型按当前会话的决策协议自决，
# 不使用工具推送。
_INTERJECT_PROMPT_TAIL = (
    "以上是群里最近的新消息，请自行判断是否值得发言。"
    "本模式不使用工具推送，想说话就按当前会话的决策协议输出正文；"
    "没什么可说的就输出静默决策）"
)


@dataclass(frozen=True)
class GroupBridgeState:
    """某群当前的桥接状态快照(全部只读事实，不含任何缓存写回)。"""

    runtime_ready: bool
    """主插件运行时单例是否已装配(未装配时其余字段一律保守取值)。"""
    group_allowed: bool
    """该群是否在 user_lists.yaml 的 allow_groups 白名单内(空集 = 全部群)。"""
    active_window_alive: bool
    """该群当前是否有可用的活跃监听窗口。"""
    in_flight: bool
    """该群当前是否有在跑的 turn。"""
    fault_tripped: bool
    """群聊是否处于上游故障熔断态。"""
    strict_mode: bool
    """是否处于启动期定型的严格模式。"""
    bot_self_id: str | None
    """该群路由到的 bot 自身账号；无路由时为 None。"""


@dataclass(frozen=True)
class BridgeMessage:
    """桥接层对外暴露的单条群消息(只读投影，不含平台对象)。"""

    id: int
    """主插件消息库的主键(m:id)；未入库的合成消息按 0 计。"""
    ts: int
    """毫秒时间戳。"""
    user_id: str
    nickname: str
    content: str
    is_bot: bool
    reply_to_msg_id: int | None


@dataclass(frozen=True)
class InterjectResult:
    """一次主动插话请求的受理结果。"""

    accepted: bool
    reason: str


@dataclass(frozen=True)
class OutboundReviewContext:
    """一次群聊出站的外审上下文(不可变快照)。"""

    adapter: str
    group_id: str
    text: str
    media_count: int
    is_sticker: bool
    source: str = "outbound"


@dataclass(frozen=True)
class OutboundReviewDecision:
    """外审回调的裁决;默认放行。"""

    allow: bool = True
    close_window: bool = False
    reason: str = ""


OutboundReviewer = Callable[[OutboundReviewContext], Awaitable[OutboundReviewDecision]]
"""出站外审回调签名:异步、入参为不可变上下文、返回不可变裁决。"""

_reviewers: dict[str, OutboundReviewer] = {}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _runtime_ready() -> bool:
    """运行时单例是否齐备(与 MCP server 启动前置条件同一口径)。"""
    return (
        _mcp.message_buffer is not None
        and _mcp.active_sessions is not None
        and _mcp.bot_registry is not None
        and _mcp.inflight is not None
    )


def _group_allowed(adapter: str, group_id: str) -> bool:
    """群白名单判定:空集 = 全部群;复合键按业务会话域匹配。"""
    from .core.session import composite_matches
    from .core.user_lists import load_user_lists

    allow = load_user_lists().allow_groups
    if not allow:
        return True
    return any(
        composite_matches(entry, adapter, group_id)
        if ":" in str(entry)
        else str(entry) == str(group_id)
        for entry in allow
    )


def get_group_state(adapter: str, group_id: str) -> GroupBridgeState:
    """汇总该群当前状态。

    未装配运行时单例时返回 ``runtime_ready=False`` 的保守快照，
    其余闸门按“不可用”取值(白名单仍如实反映配置)。
    """
    group_id = str(group_id)
    allowed = _group_allowed(adapter, group_id)
    registry = _mcp.bot_registry
    sessions = _mcp.active_sessions
    inflight = _mcp.inflight
    if not _runtime_ready() or registry is None or sessions is None or inflight is None:
        return GroupBridgeState(
            runtime_ready=False,
            group_allowed=allowed,
            active_window_alive=False,
            in_flight=False,
            fault_tripped=False,
            strict_mode=False,
            bot_self_id=None,
        )

    from .core.chat_config import gemini_strict_mode
    from .core.fault_breaker import group_fault_breaker
    from .core.inflight import make_inflight_key

    now_ms = _now_ms()
    entry = registry.get(adapter, "group", group_id)
    return GroupBridgeState(
        runtime_ready=True,
        group_allowed=allowed,
        active_window_alive=bool(
            sessions.is_alive_for_trigger(adapter, group_id, now_ms)
        ),
        in_flight=bool(inflight.is_inflight(make_inflight_key(adapter, False, "", group_id))),
        fault_tripped=bool(group_fault_breaker.is_tripped()),
        strict_mode=bool(gemini_strict_mode()),
        bot_self_id=(entry.bot_self_id if entry is not None else None),
    )


def list_known_groups() -> list[tuple[str, str]]:
    """当前已有路由的群清单 ``(adapter, group_id)``。

    同一业务会话域下可能有多个 transport 路由(断线残留／双驱动)，
    按会话域去重，取最近一次真实感知到的那个 adapter。
    """
    registry = _mcp.bot_registry
    if registry is None:
        return []
    from .core.session import session_domain

    picked: dict[tuple[str, str], tuple[int, str]] = {}
    for adapter, scope, scope_id in registry.known():
        if scope != "group":
            continue
        entry = registry.get(adapter, "group", scope_id)
        seen_at = int(getattr(entry, "last_seen_at", 0) or 0)
        key = (session_domain(adapter), str(scope_id))
        current = picked.get(key)
        if current is None or seen_at > current[0]:
            picked[key] = (seen_at, adapter)
    return sorted(
        ((adapter, group_id) for (_domain, group_id), (_seen, adapter) in picked.items()),
        key=lambda pair: (pair[0], pair[1]),
    )


def _raw_recent(
    adapter: str,
    group_id: str,
    *,
    limit: int,
    since_ms: int,
    include_bot: bool,
):
    """取库里的近期群消息(BufferedMessage)，按时间升序返回。

    与 ``get_recent_group_messages`` 同一过滤口径；主动插话需要把原始缓冲
    对象透传给 ``recent_override``，故保留这个内部出口。
    """
    buffer = _mcp.message_buffer
    if buffer is None:
        return []
    rows = buffer.get_recent(adapter, str(group_id), int(limit))
    kept = [
        m
        for m in rows
        if int(getattr(m, "ts", 0) or 0) >= int(since_ms)
        and (include_bot or not getattr(m, "is_bot", False))
    ]
    return sorted(kept, key=lambda m: (int(getattr(m, "ts", 0) or 0), int(getattr(m, "id", 0) or 0)))


def get_recent_group_messages(
    adapter: str,
    group_id: str,
    *,
    limit: int = 30,
    since_ms: int = 0,
    include_bot: bool = True,
) -> list[BridgeMessage]:
    """读取近期群消息，按时间升序(旧→新)返回只读投影。"""
    return [
        BridgeMessage(
            id=int(getattr(m, "id", 0) or 0),
            ts=int(getattr(m, "ts", 0) or 0),
            user_id=str(getattr(m, "user_id", "") or ""),
            nickname=str(getattr(m, "nickname", "") or ""),
            content=str(getattr(m, "content", "") or ""),
            is_bot=bool(getattr(m, "is_bot", False)),
            reply_to_msg_id=getattr(m, "reply_to_msg_id", None),
        )
        for m in _raw_recent(
            adapter, group_id, limit=limit, since_ms=since_ms, include_bot=include_bot
        )
    ]


def close_group_window(adapter: str, group_id: str, *, reason: str = "") -> bool:
    """主动关闭该群的活跃窗口;本无活跃窗口时返回 False。"""
    manager = _mcp.active_sessions
    if manager is None:
        return False
    group_id = str(group_id)
    if not manager.is_alive_for_trigger(adapter, group_id, _now_ms()):
        return False
    manager.end(adapter, group_id)
    logger.info(
        f"[ACP bridge] 主动退窗 adapter={adapter} group={group_id} reason={reason or '-'}"
    )
    return True


def _default_interject_prompt(reason: str) -> str:
    """未传 prompt 时的默认触发提示：固定尾巴 + 触发原因。"""
    head = f"（群聊插话触发：{reason}。" if reason else "（群聊插话触发："
    return head + _INTERJECT_PROMPT_TAIL


async def trigger_group_interject(
    adapter: str,
    group_id: str,
    *,
    reason: str = "",
    prompt: str | None = None,
    recent_limit: int | None = None,
    since_ms: int = 0,
) -> InterjectResult:
    """请求主插件在该群跑一发无窗口的临时 turn 来评估是否插话。

    逐道复查闸门，任何一项不满足都直接拒绝且不消耗上游:
    运行时未就绪 → 严格模式 → 故障熔断 → 非白名单群 → 活跃窗已开 →
    turn 在跑 → bot 离线 → 无非 bot 新消息。
    全部通过后经 ``spawn_bg_task`` 异步调度，本函数立即返回 ``dispatched``。
    """
    group_id = str(group_id)
    state = get_group_state(adapter, group_id)
    if not state.runtime_ready:
        return InterjectResult(False, "runtime_not_ready")
    if state.strict_mode:
        return InterjectResult(False, "strict_mode")
    if state.fault_tripped:
        return InterjectResult(False, "fault_tripped")
    if not state.group_allowed:
        return InterjectResult(False, "group_not_allowed")
    if state.active_window_alive:
        return InterjectResult(False, "window_already_active")
    if state.in_flight:
        return InterjectResult(False, "turn_in_flight")

    registry = _mcp.bot_registry
    entry = registry.get(adapter, "group", group_id) if registry is not None else None
    if entry is None:
        return InterjectResult(False, "bot_offline")
    from nonebot import get_bot

    try:
        bot = get_bot(entry.bot_self_id)
    except (KeyError, ValueError) as exc:
        logger.warning(f"[ACP bridge] bot 不在线，拒绝插话 {adapter}/{group_id}: {exc}")
        return InterjectResult(False, "bot_offline")

    from .core.chat_config import load_chat_config

    limit = (
        int(recent_limit)
        if recent_limit is not None
        else int(load_chat_config().history_message_limit)
    )
    msgs = _raw_recent(
        adapter, group_id, limit=max(1, limit), since_ms=since_ms, include_bot=False
    )
    if not msgs:
        return InterjectResult(False, "no_recent_messages")

    from .core.bg_tasks import spawn_bg_task
    from .core.message_origin import MessageOrigin, MessageSource

    now_ms = _now_ms()
    text = prompt if prompt else _default_interject_prompt(reason)

    # 延迟导入:handlers 依赖 mcp 运行时单例，模块级互 import 会成环。
    from .handlers.message_relay import _handle_reactive_path

    spawn_bg_task(
        _handle_reactive_path(
            bot=bot,
            target=entry.target,
            adapter_name=adapter,
            user_id="interject",
            nickname="插话判定",
            group_id=group_id,
            text=text,
            image_urls=[],
            is_direct=False,
            addressed_to_bot=False,
            now_ms=now_ms,
            ephemeral=True,
            droppable=True,
            origin=MessageOrigin.synthetic(MessageSource.PATROL),
            recent_override=msgs,
        ),
        name=f"acp-interject-{adapter}-{group_id}",
    )
    logger.info(
        f"[ACP bridge] 已调度插话判定 adapter={adapter} group={group_id} "
        f"msgs={len(msgs)} reason={reason or '-'}"
    )
    return InterjectResult(True, "dispatched")


# ------------------------------------------------------------------ 外审空钩子


def register_outbound_reviewer(name: str, hook: OutboundReviewer) -> None:
    """注册一个群聊出站外审回调;同名覆盖。"""
    key = str(name or "").strip()
    if not key:
        raise ValueError("外审回调名不能为空")
    if not callable(hook):
        raise TypeError("外审回调必须可调用")
    _reviewers[key] = hook
    logger.info(f"[ACP bridge] 已注册群聊出站外审回调 name={key} 共 {len(_reviewers)} 个")


def unregister_outbound_reviewer(name: str) -> bool:
    """注销指定回调;原本不存在返回 False。"""
    return _reviewers.pop(str(name or "").strip(), None) is not None


def has_outbound_reviewers() -> bool:
    """是否有任何出站外审回调(出站侧据此决定是否产生额外等待)。"""
    return bool(_reviewers)


async def run_outbound_review(
    ctx: OutboundReviewContext,
    *,
    timeout_sec: float = DEFAULT_REVIEW_TIMEOUT_SEC,
) -> OutboundReviewDecision:
    """依次执行全部出站外审回调。

    未注册任何回调时直接返回默认放行(零开销、零 ``await``)。
    单个回调超时或抛异常按 fail-open 记 WARNING 后继续，绝不阻断出站;
    任一回调返回 ``allow=False`` 立即返回阻断裁决，返回前先执行其
    ``close_window`` 请求。
    """
    if not _reviewers:
        return OutboundReviewDecision()

    closed = False
    reasons: list[str] = []
    for name, hook in list(_reviewers.items()):
        try:
            decision = await asyncio.wait_for(hook(ctx), timeout=timeout_sec)
        except Exception as exc:  # noqa: BLE001 - 外审任何失败都必须 fail-open
            logger.warning(
                f"[ACP bridge] 出站外审回调失败，放行 name={name}: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if not isinstance(decision, OutboundReviewDecision):
            logger.warning(
                f"[ACP bridge] 出站外审回调返回值非法，放行 name={name} "
                f"type={type(decision).__name__}"
            )
            continue
        if decision.close_window:
            if close_group_window(ctx.adapter, ctx.group_id, reason=decision.reason or name):
                closed = True
        if not decision.allow:
            return OutboundReviewDecision(
                allow=False, close_window=closed, reason=decision.reason or name
            )
        if decision.reason:
            reasons.append(decision.reason)
    return OutboundReviewDecision(
        allow=True, close_window=closed, reason="; ".join(reasons)
    )
