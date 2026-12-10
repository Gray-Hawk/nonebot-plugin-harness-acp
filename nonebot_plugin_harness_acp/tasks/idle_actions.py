"""共享持久化会话状态的统一闲置扫描。"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from nonebot import logger, require

require('nonebot_plugin_apscheduler')
from nonebot_plugin_apscheduler import scheduler

from .. import mcp as _mcp
from ..core.acp.candidate import CandidateRefusal
from ..core.acp.rpc import ACPError
from ..core.chat_config import ChatConfig, gemini_strict_mode, load_chat_config
from ..core.acp_client import ACPClient, acp_client
from ..core.inflight import make_inflight_key
from ..core.prompt_builder import _current_time_str
from ..core.session import SessionManager, session_manager
from ..utils import strict_master_allowed

SWEEP_SEC = 60
FAIL_COOLDOWN_SEC = 300
T1_MEMORY_PREFLUSH_SEC = 300


@dataclass(frozen=True)
class IdleActionContext:
    manager: SessionManager
    cfg: ChatConfig
    internal_id: str
    components: tuple[str, bool, str, str | None]
    session_key: str
    last_activity: float
    now: float
    client: ACPClient
    inflight: object | None = None

    def is_current(self) -> bool:
        return self.manager.is_idle_snapshot_current(self.internal_id, self.session_key, self.last_activity)


@dataclass(frozen=True)
class IdleActionSpec:
    name: str
    priority: int  # Smaller numbers run first.
    interval: Callable[[ChatConfig], int | float]
    is_due: Callable[[IdleActionContext], bool]
    run: Callable[[IdleActionContext], Awaitable[bool]]
    on_success: Callable[[IdleActionContext], None]

    def is_enabled(self, cfg: ChatConfig) -> bool:
        return self.interval(cfg) > 0


@dataclass(frozen=True)
class IdleActionRecord:
    internal_id: str
    action: str
    components: tuple[str, bool, str, str | None]
    session_key: str


def _clear_due(ctx: IdleActionContext) -> bool:
    _, private, user, group = ctx.components
    return (ctx.now - ctx.last_activity > ctx.cfg.session_idle_reset_sec
            and not ctx.manager.is_idle_paused(ctx.internal_id)
            and not ctx.cfg.idle_reset_exempt(is_private=private, user_id=user, group_id=group))


async def _clear(ctx: IdleActionContext) -> bool:
    ctx.manager.clear_internal(ctx.internal_id, now=ctx.now)
    if not await ctx.client.clear_acp_session(ctx.session_key, cancel=False):
        logger.warning('[ACP 闲置] 已换代，旧 ACP 会话分离未确认。')
    return True


def _compress_due(ctx: IdleActionContext) -> bool:
    return ctx.now - ctx.last_activity >= ctx.cfg.session_auto_compress_sec


def _t1_preflush_due(ctx: IdleActionContext) -> bool:
    """定时清理前 5 分钟触发记忆预刷；超时阈值 ≤ 5 分钟、已到期清理、暂停或豁免时跳过。"""
    reset_sec = ctx.cfg.session_idle_reset_sec
    if reset_sec <= T1_MEMORY_PREFLUSH_SEC:
        return False
    _, private, user, group = ctx.components
    return (
        ctx.now - ctx.last_activity >= reset_sec - T1_MEMORY_PREFLUSH_SEC
        and not _clear_due(ctx)
        and not ctx.manager.is_idle_paused(ctx.internal_id)
        and not ctx.cfg.idle_reset_exempt(is_private=private, user_id=user, group_id=group)
    )


async def _compress(ctx: IdleActionContext) -> bool:
    inflight = ctx.inflight if ctx.inflight is not None else _mcp.inflight
    inflight_key = make_inflight_key(*ctx.components)
    gate_held = False
    if inflight is not None and hasattr(inflight, 'enter_maintenance_gate'):
        inflight.enter_maintenance_gate(inflight_key, now_ms=int(ctx.now * 1000))
        gate_held = True
    try:
        await ctx.client.idle_acp(session_key=ctx.session_key, action='compress', is_current=ctx.is_current)
        # 压缩完成：压缩前已推入的消息已被摘要折叠，压缩下界推进到压缩前的推送水位。
        # 压缩后新推入的消息 `m:id > floor` 才确定仍在活跃上下文里（引用据此才精简）。
        ctx.manager.advance_context_floor_to_watermark(*ctx.components, session_key=ctx.session_key)
        adapter_name, is_private, user_id, group_id = ctx.components
        from ..handlers.message_turns import _MEMORY_FLUSH_TIMEOUT_SEC, flush_scope_memory
        await flush_scope_memory(
            session_key=ctx.session_key,
            adapter_name=adapter_name,
            is_private=is_private,
            user_id=user_id,
            group_id=group_id,
            min_messages=1,
            current_guard=ctx.is_current,
            timeout_sec=_MEMORY_FLUSH_TIMEOUT_SEC,
        )
        return True
    finally:
        if gate_held and inflight is not None:
            pending = inflight.exit_maintenance_gate(inflight_key)
            if pending is not None:
                from ..handlers.message_relay import _spawn_pending_refire
                _spawn_pending_refire(inflight_key, pending, depth=1)


def _disarm(ctx: IdleActionContext) -> None:
    if ctx.is_current():
        ctx.manager.disarm_idle(*ctx.components, now=ctx.now)


def _keepalive_due(ctx: IdleActionContext) -> bool:
    base = max(ctx.manager.keepalive_last(ctx.internal_id), ctx.last_activity)
    return ctx.now - base >= ctx.cfg.session_cache_keepalive_sec


async def _keepalive(ctx: IdleActionContext) -> bool:
    await ctx.client.idle_acp(session_key=ctx.session_key, action='keepalive',
                              reminder=f'当前时间：{_current_time_str()}', is_current=ctx.is_current)
    return True


def _mark_keepalive(ctx: IdleActionContext) -> None:
    ctx.manager.mark_keepalive(ctx.internal_id, ctx.session_key, now=ctx.now)


def _no_success_work(_ctx: IdleActionContext) -> None:
    pass


_BUILTINS = (
    IdleActionSpec('clear', 100, lambda cfg: cfg.session_idle_reset_sec, _clear_due, _clear, _no_success_work),
    IdleActionSpec('compress', 200, lambda cfg: cfg.session_auto_compress_sec, _compress_due, _compress, _disarm),
    IdleActionSpec('keepalive', 300, lambda cfg: cfg.session_cache_keepalive_sec, _keepalive_due, _keepalive, _mark_keepalive),
)


class IdleActionScanner:
    """每拍读取配置和会话快照，按优先级为每个会话最多执行一个动作。"""

    def __init__(self, *, manager=None, config_loader=load_chat_config, now=time.time,
                 inflight=None, active_sessions=None, client=None):
        self._manager = manager if manager is not None else session_manager
        self._config_loader = config_loader
        self._now = now
        self._inflight = inflight
        self._active_sessions = active_sessions
        self._client = client if client is not None else acp_client
        self._actions = {spec.name: spec for spec in _BUILTINS}
        self._fail_until: dict[tuple[str, str], float] = {}
        self._preflushed: set[tuple[str, float]] = set()
        self._sweeping = False

    def register_action(self, spec: IdleActionSpec) -> None:
        if spec.name in self._actions:
            raise ValueError(f'Idle action already registered: {spec.name}')
        self._actions[spec.name] = spec

    def registered_actions(self) -> tuple[IdleActionSpec, ...]:
        return tuple(sorted(self._actions.values(), key=lambda spec: (spec.priority, spec.name)))

    def _blocked(self, comp, inflight) -> bool:
        if inflight.is_inflight(make_inflight_key(*comp)):
            return True
        adapter, private, _, group = comp
        sessions = self._active_sessions if self._active_sessions is not None else _mcp.active_sessions
        return bool(not private and group and sessions is not None and sessions.lease_count(adapter, group))

    async def _run_due(self, ctx, actions) -> IdleActionRecord | None:
        for spec in actions:
            key = (ctx.internal_id, spec.name)
            if ctx.now < self._fail_until.get(key, 0):
                continue
            try:
                if not spec.is_due(ctx):
                    continue
                ok = await spec.run(ctx)
                if ok:
                    spec.on_success(ctx)
            except CandidateRefusal as exc:
                logger.info(f'[ACP 闲置] {spec.name} 未完成：{exc}')
                ok = False
            except ACPError as exc:
                logger.warning(f'[ACP 闲置] {spec.name} 未完成：{type(exc).__name__}（code={getattr(exc, "code", None)}）')
                ok = False
            except Exception as exc:  # Isolate a failed extension from other sessions.
                logger.warning(f'[ACP 闲置] {spec.name} 失败：{type(exc).__name__}')
                ok = False
            if not ok:
                self._fail_until[key] = ctx.now + FAIL_COOLDOWN_SEC
            return IdleActionRecord(ctx.internal_id, spec.name, ctx.components, ctx.session_key)
        return None

    async def _run_t1_preflush(self, ctx: IdleActionContext, inflight) -> bool:
        """T1 定时清理前 5 分钟预刷长期记忆；不解除 T1 武装，也不改变动作注册顺序。"""
        mark = (ctx.session_key, ctx.last_activity)
        inflight_key = make_inflight_key(*ctx.components)
        gate_held = False
        if inflight is not None and hasattr(inflight, 'enter_maintenance_gate'):
            inflight.enter_maintenance_gate(inflight_key, now_ms=int(ctx.now * 1000))
            gate_held = True
        try:
            adapter_name, is_private, user_id, group_id = ctx.components
            from ..handlers.message_turns import _MEMORY_FLUSH_TIMEOUT_SEC, flush_scope_memory
            flushed = await flush_scope_memory(
                session_key=ctx.session_key,
                adapter_name=adapter_name,
                is_private=is_private,
                user_id=user_id,
                group_id=group_id,
                min_messages=1,
                current_guard=ctx.is_current,
                timeout_sec=_MEMORY_FLUSH_TIMEOUT_SEC,
            )
            self._preflushed.add(mark)
            return flushed
        except Exception as exc:
            logger.warning(f'[ACP 闲置] T1 清理前记忆预刷失败：{type(exc).__name__}')
            self._preflushed.add(mark)
            return False
        finally:
            if gate_held and inflight is not None:
                pending = inflight.exit_maintenance_gate(inflight_key)
                if pending is not None:
                    from ..handlers.message_relay import _spawn_pending_refire
                    _spawn_pending_refire(inflight_key, pending, depth=1)

    async def sweep(self, now: float | None = None) -> list[IdleActionRecord]:
        inflight = self._inflight if self._inflight is not None else _mcp.inflight
        if inflight is None or self._sweeping:
            return []
        self._sweeping = True
        try:
            now = self._now() if now is None else now
            self._fail_until = {key: until for key, until in self._fail_until.items() if until > now}
            cfg = self._config_loader()
            strict = gemini_strict_mode()
            actions = []
            for spec in self.registered_actions():
                try:
                    if spec.is_enabled(cfg):
                        actions.append(spec)
                except Exception as exc:
                    logger.warning(f'[ACP 闲置] {spec.name} 无法启用：{type(exc).__name__}')
            if not actions:
                return []
            done = []
            snapshot = self._manager.idle_snapshot()
            self._preflushed.intersection_update({(key, last) for _, _, key, last in snapshot})
            for internal, comp, key, last in snapshot:
                # Gemini 严格模式：只处理显式主人私聊，其他群/私聊的
                # clear/compress/keepalive 一律跳过。
                if strict and not (comp[1] and strict_master_allowed(comp[0], comp[2])):
                    continue
                ctx = IdleActionContext(self._manager, cfg, internal, comp, key, last, now, self._client, inflight)
                # Earlier actions in this sweep may have yielded to user turns.
                if not ctx.is_current() or self._blocked(comp, inflight):
                    continue
                if _t1_preflush_due(ctx) and (key, last) not in self._preflushed:
                    await self._run_t1_preflush(ctx, inflight)
                    if not ctx.is_current() or self._blocked(comp, inflight):
                        continue
                if record := await self._run_due(ctx, actions):
                    done.append(record)
            return done
        finally:
            self._sweeping = False


idle_action_scanner = IdleActionScanner()


def register_idle_actions() -> None:
    """无论初始配置是否开启，都注册唯一的 60 秒扫描；每拍读取重载后的快照。"""
    scheduler.add_job(idle_action_scanner.sweep, 'interval', seconds=SWEEP_SEC,
                      id='acp_idle_actions', replace_existing=True, max_instances=1)
    cfg = load_chat_config()
    enabled = ', '.join(f'{spec.name}={spec.interval(cfg)}s' for spec in idle_action_scanner.registered_actions()
                        if spec.is_enabled(cfg))
    logger.info(f'[ACP] 统一闲置扫描已注册，每 {SWEEP_SEC} 秒检查（{enabled or "全部关闭"}）。')
