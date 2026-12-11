"""
命令处理器

/clear, /help, /ping, /acp-status 等内置命令。
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path

import nonebot_plugin_alconna as alconna
from nonebot import logger, on_command, on_message
from nonebot.adapters import Bot, Event
from nonebot.matcher import Matcher

from .. import mcp as _mcp
from ..config import plugin_config
from ..core.acp_client import acp_client
from ..core.inflight import make_inflight_key
from ..core.log_throttle import throttled_info
from ..core.approvals import (
    acknowledge as approvals_acknowledge,
    answer_lock as approvals_answer_lock,
    list_active_pending as approvals_list_active,
    peek_by_approval_id as approvals_peek_by_id,
    pending_count as approvals_pending_count,
)
from ..core import platform_compat
from ..core.chat_config import idle_actions_enabled, load_chat_config
from ..core.fault_breaker import group_fault_breaker
from ..core.sticker_library import default_sticker_library
from ..core.config_reload import reload_runtime_config
from ..core.misc_config import load_misc_config, startup_command_prefix
from ..core.user_lists import load_user_lists
from ..core.session import composite_matches, session_manager
from ..utils import check_isolation, get_adapter_name
from .message_perception import inbound_replay

# 本部署补丁: 指令寻址前缀(多 bot 共群指令域区分)。
# 注册期定型(下面全部 on_command 在插件加载期执行),改名需重启 nb 生效。
# 前缀口径由 misc_config.startup_command_prefix() 单点提供:审批通知读同一个值,
# /reload-config 换了 bot_name 也不会让通知给出未注册的新命令名。
CMD_PREFIX = startup_command_prefix()


def _cmd(name: str) -> str:
    """拼带寻址前缀的命令名。空前缀 = 原名(旧行为直连)。"""
    return f"{CMD_PREFIX} {name}" if CMD_PREFIX else name


def _display_cmd(name: str) -> str:
    """回执与 /help 菜单里展示的指令形态(带斜杠与寻址前缀)。"""
    return f"/{_cmd(name)}"


def _tail_args(raw: str) -> str:
    """从命令消息纯文本剥余文(命令头一段 + 可能存在的寻址前缀一段)。

    带前缀时 plaintext 形如 "/mybot allow #1",余文从第三段起;
    空前缀照旧 "/allow #1" 余文从第二段起。无多余文返回空串。
    """
    idx = 2 if CMD_PREFIX else 1
    parts = raw.split(maxsplit=idx)
    return parts[idx].strip() if len(parts) > idx else ""


async def _finish_replayed_command(bot: Bot, event: Event, matcher: Matcher) -> None:
    if not inbound_replay(bot, event).claim_interaction():
        await matcher.finish()


async def _swallow_bare_command(bot: Bot, event: Event, matcher: Matcher) -> None:
    # 补同因节流观测:吞没此前零日志零现场,用户打旧命令无从排查;只记命令名
    # 与 scope,不带余文,不新增用户可见提示。
    target = alconna.get_target()
    adapter_name = get_adapter_name(target)
    user_id = event.get_user_id() or ""
    scope = f"private:{user_id}" if target.private else f"group:{target.id}"
    raw = ""
    try:
        raw = event.get_plaintext().strip()
    except Exception:
        pass
    cmd = raw.split()[0] if raw else "?"
    throttled_info(
        f"gate.bare_cmd:{cmd}:{adapter_name}:{scope}",
        f"[ACP cmd] 裸命令已吞没 cmd={cmd}(adapter={adapter_name} scope={scope})",
    )
    return


def _on_bridge_command(name: str, *, aliases: set[str] | None = None) -> type[Matcher]:
    names = aliases or set()
    if CMD_PREFIX:
        on_command(
            name, aliases=names, force_whitespace=True, priority=89, block=True,
            handlers=[_finish_replayed_command, _swallow_bare_command],
        )
    return on_command(
        _cmd(name), aliases={_cmd(alias) for alias in names}, force_whitespace=True,
        priority=88, block=True, handlers=[_finish_replayed_command],
    )


_SLASH_HEAD = re.compile(r'/([\w-]+)(?=\s|$)')


def _slash_text(event: Event) -> str:
    message = event.get_message()
    if not message or not message[0].is_text():
        return ''
    return event.get_plaintext()


async def _is_native_slash(event: Event) -> bool:
    text = _slash_text(event)
    match = _SLASH_HEAD.match(text)
    return bool(match and match[0] not in load_chat_config().keywords)


native_slash_command = on_message(rule=_is_native_slash, priority=90, block=True)


@native_slash_command.handle()
async def handle_native_slash(bot: Bot, event: Event):
    target = alconna.get_target()
    adapter = get_adapter_name(target)
    user = event.get_user_id()
    if (not user or user == str(bot.self_id) or platform_compat.is_bot_authored(event, adapter_name=adapter)
            or not check_isolation(event, target) or not _is_admin(adapter, user)):
        return
    replay = inbound_replay(bot, event, target)
    if not replay.claim_interaction():
        return
    text = _slash_text(event)
    if CMD_PREFIX:
        addressing = re.match(rf'/{re.escape(CMD_PREFIX)}[ \t]+', text)
        if not addressing:
            return  # Same bare-command rule as the NB commands in shared groups.
        text = '/' + text[addressing.end():]
    match = _SLASH_HEAD.match(text)
    if match is None or not all(segment.is_text() for segment in event.get_message()):
        return
    group = None if target.private else target.id
    key = session_manager.existing_session_key(adapter, target.private, user, group)
    if not key:
        await alconna.UniMessage('当前没有已绑定的标准 ACP 会话，命令未执行。').send(target=target, bot=bot)
        return
    from .message_turns import run_native_slash
    row = replay.claim_row()
    await run_native_slash(bot=bot, target=target, client=acp_client, route=(adapter, target.private, user, group),
                           session_key=key, source_event_id=f'm:{row}' if row is not None else None,
                           text=text, name=match[1])


# --- /clear ---
clear_command = _on_bridge_command("clear")


@clear_command.handle()
async def handle_clear(bot: Bot, event: Event, matcher: Matcher):
    """重置当前会话"""
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()

    adapter_name = get_adapter_name(target)
    # 取不到 user_id 不折叠 "user" 公共桶,命令不执行。
    user_id = event.get_user_id()
    if not user_id:
        logger.warning(f"[ACP] /clear 取不到 user_id,不执行 (adapter={adapter_name})")
        return
    group_id = None if target.private else target.id

    cutoff_msg_id = None
    if not target.private:
        # perception 已先入库；领取命令自身的真实 db id 作瞬态截断水位。
        cutoff_msg_id = inbound_replay(bot, event, target).claim_row()
        if cutoff_msg_id is None:
            logger.warning(f"[ACP] /clear 未取到命令 db id，本轮不设置前文截断 (adapter={adapter_name})")

    old_session_key = session_manager.get_session_key(
        adapter_name, target.private, user_id, group_id
    )
    inflight_key = make_inflight_key(adapter_name, target.private, user_id, group_id)
    inflight = _mcp.inflight
    gate_held = False
    if inflight is not None and hasattr(inflight, "enter_maintenance_gate"):
        inflight.enter_maintenance_gate(
            inflight_key, now_ms=int(time.time() * 1000), retire_pending=True,
        )
        gate_held = True
    try:
        from .message_turns import _MEMORY_FLUSH_TIMEOUT_SEC, flush_scope_memory

        # 记忆收集上界锁死在 /clear 到达瞬间，等小模型收集完再真正换代清场；全程不开信息闸。
        if not target.private and cutoff_msg_id is not None:
            extract_upto_id = max(0, cutoff_msg_id - 1)
        elif _mcp.message_store is not None:
            extract_upto_id = _mcp.message_store.max_message_id(
                adapter_name,
                None if target.private else group_id,
                owner_user_id=user_id if target.private else None,
            )
        else:
            extract_upto_id = None
        if extract_upto_id is None or extract_upto_id > 0:
            await flush_scope_memory(
                session_key=old_session_key,
                adapter_name=adapter_name,
                is_private=target.private,
                user_id=user_id,
                group_id=group_id,
                min_messages=1,
                upto_id=extract_upto_id,
                timeout_sec=_MEMORY_FLUSH_TIMEOUT_SEC,
            )

        session_manager.clear_session(
            adapter_name=adapter_name,
            is_private=target.private,
            user_id=user_id,
            group_id=group_id,
            cutoff_msg_id=cutoff_msg_id,
        )
        if inflight is not None:
            inflight.advance_delivery_generation(
                inflight_key,
                session_manager.get_delivery_generation(adapter_name, target.private, user_id, group_id),
                promote_maintenance=True,
            )

        # Rotate the NB mapping and fence IM before the first network await.
        # A shared group reset does not grant the administrator's /stop privilege.
        closed = await acp_client.clear_acp_session(
            old_session_key, cancel=target.private or _is_admin(adapter_name, user_id),
        )
        reply = alconna.UniMessage(
            "✅ 会话已重置，开始新的对话。" if closed else
            "⚠️ 新对话已启用，但旧 ACP 会话的取消或分离未确认；不会恢复旧会话。"
        )
        if not target.private:
            reply = alconna.UniMessage([alconna.At("user", user_id), "\n"]) + reply

        await reply.send(target=target, bot=bot)
    finally:
        if gate_held and inflight is not None:
            pending = inflight.exit_maintenance_gate(inflight_key)
            if pending is not None:
                from .message_relay import _spawn_pending_refire
                _spawn_pending_refire(inflight_key, pending, depth=1)


# --- /delay、/resume(会话定时清理超控,本部署新增) ---
delay_command = _on_bridge_command("delay")
resume_command = _on_bridge_command("resume")

async def _set_idle_paused(bot: Bot, event: Event, matcher: Matcher, *, paused: bool):
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()
        return
    adapter, user = get_adapter_name(target), event.get_user_id()
    if not user:
        return
    if not target.private and not _is_admin(adapter, user):
        await alconna.UniMessage('只有管理员可调整群聊的定时清理。').send(target=target, bot=bot)
        return
    group = None if target.private else target.id
    cfg = load_chat_config()
    if not idle_actions_enabled(cfg):
        notice = '当前未运行会话闲置动作，原状态保持不变。'
    elif cfg.idle_reset_exempt(is_private=target.private, user_id=user, group_id=group):
        notice = '当前会话已豁免定时清理，原状态保持不变。'
    elif cfg.session_idle_reset_sec <= 0:
        notice = '当前未开启定时清理；其他闲置动作不受此命令影响。'
    else:
        session_manager.set_idle_paused(adapter, target.private, user, group, paused)
        notice = ('已暂停当前会话的定时清理，其他闲置动作不受影响。' if paused
                  else '已恢复当前会话的定时清理，并重新开始计时。')
    await alconna.UniMessage(notice).send(target=target, bot=bot)


@delay_command.handle()
async def handle_delay(bot: Bot, event: Event, matcher: Matcher):
    await _set_idle_paused(bot, event, matcher, paused=True)


@resume_command.handle()
async def handle_resume(bot: Bot, event: Event, matcher: Matcher):
    await _set_idle_paused(bot, event, matcher, paused=False)


# --- /ping ---
ping_command = _on_bridge_command("ping")


def build_ping_message(ok: bool) -> str:
    """/ping 的回复。

    这条命令只过 check_isolation,任何被允许的用户都能打,所以只回报连接结果,
    不附带内部接入点标签或路由信息。
    """
    if ok:
        return "🏓 pong! ACP Agent 连接正常。"
    return "⚠️ 无法连接到 ACP Agent，请检查 Agent 是否正在运行。"


async def probe_current_endpoint() -> bool:
    """探测聊天使用的 ACP 接入点，不发起模型对话。"""
    return await acp_client.health_check()


@ping_command.handle()
async def handle_ping(bot: Bot, event: Event, matcher: Matcher):
    """检查 ACP 连接状态。"""
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()

    ok = await probe_current_endpoint()

    await alconna.UniMessage(build_ping_message(ok)).send(target=target, bot=bot)


# --- /help ---
help_command = _on_bridge_command("help", aliases={"帮助"})

_HELP_MENU_SEP = "---"


def load_help_menu_decor(path: str) -> tuple[str | None, str | None]:
    """读取 /help 自定义头尾(只自定义头尾,独立文件)。

    返回 (header, footer);任一为 None 表示该段回退内置。文件不存在/读取失败/
    内容为空时整体回退并 WARN,/help 不挂。文件现读现发,保存即生效。
    格式:第一行单独 --- 分隔;之前是头,之后是尾;没有 --- 则整个文件只当头。
    注意头尾内容里不能再出现单独一行的 ---(会被当分隔符),
    文件里有多行 --- 时只按第一行切并 WARN 提醒。
    """
    if not path:
        return None, None
    try:
        raw = Path(path).expanduser().read_text(encoding="utf-8")
    except Exception as e:
        logger.warning(f"[ACP] /help 菜单文件读取失败({path}): {e};回退内置菜单")
        return None, None
    lines = raw.splitlines()
    sep_lines = [i for i, line in enumerate(lines) if line.strip() == _HELP_MENU_SEP]
    if len(sep_lines) > 1:
        logger.warning(
            f"[ACP] /help 菜单文件含 {len(sep_lines)} 行 {_HELP_MENU_SEP}({path});"
            "只按第一行切分,其余当尾段内容——若不符合预期请整改文件"
        )
    sep_at = sep_lines[0] if sep_lines else None
    if sep_at is None:
        header, footer = raw, ""
    else:
        header = "\n".join(lines[:sep_at])
        footer = "\n".join(lines[sep_at + 1 :])
    header = header.strip("\n")
    footer = footer.strip("\n")
    if not header.strip() and not footer.strip():
        logger.warning(f"[ACP] /help 菜单文件为空({path});回退内置菜单")
        return None, None
    return (header or None), (footer or None)


def build_help_text(
    is_private: bool,
    is_admin: bool,
    *,
    header: str | None = None,
    footer: str | None = None,
    cmd_prefix: str = "",
) -> str:
    """拼装 /help 正文。与 handler 分开以便离线冒烟。

    默认命令清单不列未运行的闲置动作；管理员才列管理命令。自定义只换头尾。
    cmd_prefix 非空时每条命令带寻址前缀(如 /mybot clear)。
    """

    def _cl(cmd: str) -> str:
        return f"/{cmd_prefix} {cmd}" if cmd_prefix else f"/{cmd}"

    lines = [
        f"{_cl('clear')}：重置对话",
        f"{_cl('ping')}：检查连接状态",
        f"{_cl('help')}：显示本帮助",
    ]
    chat_cfg = load_chat_config()
    if (is_private or is_admin) and idle_actions_enabled(chat_cfg) and chat_cfg.session_idle_reset_sec > 0:
        lines.extend((f"{_cl('delay')}：暂停当前会话的定时清理",
                      f"{_cl('resume')}：恢复当前会话的定时清理"))
    if is_admin:
        # 管理员才看见运行时状态命令,普通用户视角下此命令"不存在"
        lines.append(f"{_cl('acp-status')}：查看插件运行时状态（管理员）")
        lines.append(f"{_cl('resume-groups')}：手动解除群聊故障熔断（管理员）")
        lines.append(f"{_cl('stop')}：取消当前会话正在执行的 ACP 回合（管理员）")
        lines.append(f"{_cl('reload-config')}：手动重载配置与表情库（管理员）")

    if header is not None:
        text = header.strip("\n") + "\n\n命令：\n" + "\n".join(lines)
    else:
        if is_private:
            intro = "🤖 ACP 聊天桥帮助\n\n直接发送消息即可与 AI 对话。\n\n命令：\n"
        else:
            intro = "🤖 ACP 聊天桥帮助\n\n@我 发送消息即可与 AI 对话。\n\n命令：\n"
        text = intro + "\n".join(lines)
    if footer is not None:
        text += "\n\n" + footer.strip("\n")
    return text


@help_command.handle()
async def handle_help(bot: Bot, event: Event, matcher: Matcher):
    """显示帮助信息"""
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()

    # 是否管理员决定要不要把 /acp-status 暴露给当前用户
    adapter_name = get_adapter_name(target)
    user_id = event.get_user_id() or ""
    is_admin = _is_admin(adapter_name, user_id)

    # 菜单文件读取挪出事件循环(同步 IO 会堵住其他消息处理)
    header, footer = await asyncio.to_thread(load_help_menu_decor, load_misc_config().help_menu_file)
    help_text = build_help_text(target.private, is_admin, header=header, footer=footer, cmd_prefix=CMD_PREFIX)
    await alconna.UniMessage(help_text).send(target=target, bot=bot)


# --- /acp-status ---
status_command = _on_bridge_command("acp-status")


@status_command.handle()
async def handle_status(bot: Bot, event: Event, matcher: Matcher):
    """打印插件 运行时状态:MCP / 活跃 session / buffer / registry。"""
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()

    # /acp-status 暴露内部运行时(活跃群、buffer 内容、bot 路由),
    # 应限制在管理员白名单内。**隐身策略**:对非管理员完全静默,不发"未授权"
    # 提示——避免把命令存在性暴露给一般用户。空集 = deny by default。
    adapter_name = get_adapter_name(target)
    user_id = event.get_user_id() or ""
    admin_key = f"{adapter_name}:{user_id}"
    if not _is_admin(adapter_name, user_id):
        logger.debug(f"[ACP] /acp-status silent skip for {admin_key}")
        return  # block=True 已阻断后续 matcher,直接 return 即静默

    lines = build_status_lines(int(time.time() * 1000))
    await alconna.UniMessage("\n".join(lines)).send(target=target, bot=bot)


def build_status_lines(now_ms: int) -> list[str]:
    """拼装 /acp-status 的正文。

    与 handler 分开是为了能脱离 matcher / adapter 直接测:这段代码读的全是运行时
    单例的内部状态,最容易在重构后悄悄失配(SQLite 化之后 MessageBuffer 就没有
    per-group 内存桶了)。
    """
    # MCP 状态
    mcp_line = (
        f"on @ {plugin_config.agent_mcp_host}:{plugin_config.agent_mcp_port}"
        if plugin_config.agent_mcp_enabled
        else "off"
    )
    active_line = "on"

    # ActiveSessionManager:统计当前未过期 session
    active_count = 0
    active_details: list[str] = []
    if _mcp.active_sessions is not None:
        for s in _mcp.active_sessions.list():
            # 按管理器 is_alive_with_lease(TTL + key 级租约)而非 ttl_left>0:正在跑长 turn 的群
            # 带着租约,窗口虽已过 TTL 但仍在监听 —— 诊断命令把它藏起来,恰好藏掉了
            # 最需要看见的那一个。(本部署补丁: 租约改 key 级)
            if not _mcp.active_sessions.is_alive_with_lease(s.adapter, s.group_id, now_ms):
                continue
            active_count += 1
            ttl_left = max(0, (s.expires_at - now_ms) // 1000)
            held = " in-flight" if _mcp.active_sessions.lease_count(s.adapter, s.group_id) else ""
            active_details.append(f"  - {s.adapter}/{s.group_id} by {s.triggered_by} ttl={ttl_left}s{held}")

    # MessageBuffer:按 scope 统计消息数(数据在 SQLite 里,不是内存桶)
    buf_lines: list[str] = []
    buf_total_msgs = 0
    if _mcp.message_buffer is not None:
        for (adapter, scope_id), count in sorted(_mcp.message_buffer.counts_by_scope().items()):
            buf_total_msgs += count
            buf_lines.append(f"  - {adapter}/{scope_id}: {count}")

    # BotRegistry:统计已知路由
    reg_lines: list[str] = []
    reg_count = 0
    if _mcp.bot_registry is not None:
        for k in _mcp.bot_registry.known():
            reg_count += 1
            reg_lines.append(f"  - {k[0]}/{k[1]}/{k[2]}")

    lines = [
        "🔍 ACP 聊天桥状态",
        f"MCP: {mcp_line}",
        f"active_session: {active_line}",
        f"group_fault_breaker: {group_fault_breaker.status_summary()}",
        "",
        f"📊 ActiveSessions: {active_count} 个活跃",
    ]
    lines.extend(active_details[:10])  # 最多 10 个
    if len(active_details) > 10:
        lines.append(f"  ... +{len(active_details) - 10} more")

    lines.extend(
        [
            "",
            f"💬 MessageBuffer: {buf_total_msgs} 条 / {len(buf_lines)} 个 bucket",
        ]
    )
    lines.extend(buf_lines[:5])
    if len(buf_lines) > 5:
        lines.append(f"  ... +{len(buf_lines) - 5} more")

    lines.extend(
        [
            "",
            f"🤖 BotRegistry: {reg_count} 个路由",
        ]
    )
    lines.extend(reg_lines[:5])
    if len(reg_lines) > 5:
        lines.append(f"  ... +{len(reg_lines) - 5} more")

    return lines


def _is_admin(adapter_name: str, user_id: str) -> bool:
    """管理员判定（与 authority_role 同口径：复合键按业务会话域匹配）。"""
    return any(
        composite_matches(entry, adapter_name, user_id)
        for entry in load_user_lists().admin_users
    )


stop_command = _on_bridge_command("stop")


@stop_command.handle()
async def handle_stop(bot: Bot, event: Event, matcher: Matcher):
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()
    adapter = get_adapter_name(target)
    user = event.get_user_id() or ''
    if not _is_admin(adapter, user):
        return
    key = session_manager.get_session_key(adapter, target.private, user, None if target.private else target.id)
    sent = await acp_client.cancel_acp(key)
    message = '已请求取消当前回合。' if sent else '没有可取消的 ACP 回合，或取消请求未被确认。'
    await alconna.UniMessage(message).send(target=target, bot=bot)


# --- /reload-config(管理员；YAML 快照手动重载) ---
reload_config_command = _on_bridge_command("reload-config")


def _config_reload_message(adapter_name: str, user_id: str) -> str | None:
    """先按旧管理员集合鉴权，再统一换配置快照；非管理员不暴露命令。"""
    if not _is_admin(adapter_name, user_id):
        logger.debug(f"[ACP] /reload-config silent skip for {adapter_name}:{user_id}")
        return None
    result = reload_runtime_config()
    if result.ok:
        sticker_count = default_sticker_library().reload()
        logger.info(
            f"[ACP] /reload-config: {adapter_name}:{user_id} "
            f"重载 {result.reloaded}，表情 {sticker_count} 条"
        )
        return (
            f"✅ {result.message}；表情 {sticker_count} 条"
            "(标注“重启生效”的键仍需重启)"
        )
    logger.warning(f"[ACP] /reload-config 失败: {result.message}")
    return f"⚠️ {result.message}"


@reload_config_command.handle()
async def handle_reload_config(bot: Bot, event: Event, matcher: Matcher):
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()
    adapter_name = get_adapter_name(target)
    message = _config_reload_message(adapter_name, event.get_user_id() or "")
    if message is not None:
        await alconna.UniMessage(message).send(target=target, bot=bot)


# --- /resume-groups（手动解除群聊故障熔断） ---
resume_groups_command = _on_bridge_command("resume-groups")


@resume_groups_command.handle()
async def handle_resume_groups(bot: Bot, event: Event, matcher: Matcher):
    """手动解除上游故障触发的群聊激活熔断。"""
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()
    adapter_name = get_adapter_name(target)
    user_id = event.get_user_id() or ""
    if not _is_admin(adapter_name, user_id):
        logger.debug(f"[ACP] /resume-groups silent skip for {adapter_name}:{user_id}")
        return
    if group_fault_breaker.reset():
        logger.info(f"[ACP fault] 管理员手动解除群聊故障熔断 by {adapter_name}:{user_id}")
        await alconna.UniMessage("已手动解除群聊故障熔断，群聊激活已恢复。").send(target=target, bot=bot)
    else:
        await alconna.UniMessage("当前群聊激活处于正常状态，未触发故障熔断。").send(target=target, bot=bot)


# --- /allow 与 /deny（管理员审批应答，支持 #序号 与 all） ---
allow_command = _on_bridge_command("allow")
deny_command = _on_bridge_command("deny")


def _parse_short_approval_target(raw_tail: str) -> tuple[str, int | None, str]:
    """解析 /allow 或 /deny 的余文：返回 ('all'|'id'|'invalid', approval_id, extra)。

    单条审批必须显式指定序号（#1 或 1），不接受裸命令，避免并发超时后误批另一条挂起请求；
    批量操作统一使用 all（不带序号）。
    """
    text = (raw_tail or "").strip()
    if not text:
        return "invalid", None, ""
    parts = text.split(maxsplit=1)
    head = parts[0].strip()
    extra = parts[1].strip() if len(parts) > 1 else ""
    if head.lower() == "all":
        if extra:
            return "invalid", None, ""
        return "all", None, ""
    num = head[1:] if head.startswith("#") else head
    if num.isdigit() and int(num) > 0:
        return "id", int(num), extra
    return "invalid", None, ""


async def _handle_short_approval(bot: Bot, event: Event, matcher: Matcher, *, verb: str) -> None:
    target = alconna.get_target()
    if not check_isolation(event, target):
        matcher.skip()
    adapter_name = get_adapter_name(target)
    user_id = event.get_user_id() or ""
    if not _is_admin(adapter_name, user_id):
        logger.debug(f"[ACP] /{verb} silent skip for {adapter_name}:{user_id}")
        return
    raw = ""
    try:
        raw = event.get_plaintext().strip()
    except Exception:
        pass
    mode, aid, extra = _parse_short_approval_target(_tail_args(raw))
    is_allow = verb == "allow"
    if mode == "invalid" or (not is_allow and extra):
        active = approvals_list_active()
        ids_hint = "：" + "、".join(f"#{e.approval_id}" for e in active) if active else ""
        await alconna.UniMessage(
            f"用法: {_display_cmd(verb)} #<序号> 或 {_display_cmd(verb)} all"
            f"（当前挂起 {len(active)} 条{ids_hint}）"
        ).send(target=target, bot=bot)
        return

    if mode == "all":
        done_ids: list[int] = []
        skipped_forms: list[int] = []
        failed_msgs: list[str] = []
        async with approvals_answer_lock:
            entries = approvals_list_active()
            for entry in entries:
                if is_allow and "answer" in entry.choices:
                    skipped_forms.append(entry.approval_id)
                    continue
                if is_allow:
                    choice = (
                        "session" if "session" in entry.choices
                        else ("always" if "always" in entry.choices else "once")
                    )
                else:
                    choice = "deny_all" if "deny_all" in entry.choices else "deny"
                ok, msg = await acp_client.respond_approval(
                    run_id=entry.run_id, choice=choice, request_id=entry.request_id
                )
                if ok:
                    approvals_acknowledge(entry.approval_id)
                    done_ids.append(entry.approval_id)
                else:
                    failed_msgs.append(f"#{entry.approval_id}:{msg}")
        if not done_ids and not failed_msgs and not skipped_forms:
            await alconna.UniMessage("当前没有挂起的审批。").send(target=target, bot=bot)
            return
        lines: list[str] = []
        if done_ids:
            ids_text = "、".join(f"#{i}" for i in done_ids)
            action_text = "已放行并启用会话 24h 自动放行" if is_allow else "已拒绝并启用会话 24h 全部拒绝"
            lines.append(f"{action_text}：{ids_text}（未确认 ACP 处理结果）")
        if skipped_forms:
            form_ids = "、".join(f"#{i}" for i in skipped_forms)
            lines.append(f"以下表单审批需在私聊附带 JSON 单独应答：{form_ids}")
        if failed_msgs:
            lines.append("部分应答失败：" + "；".join(failed_msgs))
        await alconna.UniMessage("\n".join(lines)).send(target=target, bot=bot)
        return

    # 按明确序号应答单条审批（看→答→删全程持锁，避免并发重复消费）
    assert aid is not None
    validation_error = ""
    ok = False
    msg = ""
    async with approvals_answer_lock:
        entry = approvals_peek_by_id(aid)
        if entry is not None:
            is_form = "answer" in entry.choices
            if is_form and is_allow:
                if not target.private or not extra:
                    validation_error = (
                        f"表单审批 #{entry.approval_id} 需在私聊附带 JSON 对象："
                        f"{_display_cmd('allow')} #{entry.approval_id} <JSON 对象>"
                    )
                else:
                    choice = f"answer {extra}"
            elif extra:
                validation_error = (
                    f"用法: {_display_cmd(verb)} #{entry.approval_id} 或 {_display_cmd(verb)} all"
                )
            else:
                choice = "once" if is_allow else "deny"
                if choice not in entry.choices:
                    validation_error = f"审批 #{entry.approval_id} 不支持选项 {choice}"
            if not validation_error:
                ok, msg = await acp_client.respond_approval(
                    run_id=entry.run_id, choice=choice, request_id=entry.request_id
                )
                if ok:
                    # 先应答后删单——失败留单，管理员可重试
                    approvals_acknowledge(entry.approval_id)
    if entry is None:
        await alconna.UniMessage("当前没有挂起的审批(可能已超时自动拒绝)").send(target=target, bot=bot)
        return
    if validation_error:
        await alconna.UniMessage(validation_error).send(target=target, bot=bot)
        return
    if ok:
        await alconna.UniMessage(
            f"审批 #{entry.approval_id} 已在本地记录选择: {msg}（未确认 ACP 处理结果）"
        ).send(target=target, bot=bot)
    else:
        await alconna.UniMessage(
            f"审批 #{entry.approval_id} 应答失败: {msg}(可能已超时或已被应答;条目保留,可重试)"
        ).send(target=target, bot=bot)


@allow_command.handle()
async def handle_allow(bot: Bot, event: Event, matcher: Matcher):
    """同意挂起审批：/allow #1 或 /allow all。"""
    await _handle_short_approval(bot, event, matcher, verb="allow")


@deny_command.handle()
async def handle_deny(bot: Bot, event: Event, matcher: Matcher):
    """拒绝挂起审批：/deny #1 或 /deny all。"""
    await _handle_short_approval(bot, event, matcher, verb="deny")
