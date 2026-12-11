"""Post-delivery task notes, ACP relay, approval notices and IM reactions."""

from nonebot import logger
from nonebot.adapters import Bot

from ..core import platform_compat
from ..core import qqtpc_api
from ..core import task_notes
from ..core.approvals import add_pending as approvals_add_pending
from ..core.approvals import notify_admins as approvals_notify_admins
from ..core.feedback_rules import load_rules
from ..core.inflight import make_inflight_key
from ..core.user_lists import load_user_lists


_MARK_MAX = 512


def _sweep_ts_marks(table: dict, cutoff: float, *, companions: tuple[dict, ...] = ()) -> None:
    """淘汰 ts 早于 cutoff 的条目(同步清 companion 表同键);仍超容量再按 ts 从旧到新削。"""
    if len(table) <= _MARK_MAX:
        return
    dropped = [k for k, ts in table.items() if ts < cutoff]
    if len(table) - len(dropped) > _MARK_MAX:
        rest = sorted((k for k in table if k not in dropped), key=lambda k: table[k])
        dropped += rest[: len(table) - len(dropped) - _MARK_MAX // 2]
    for k in dropped:
        table.pop(k, None)
        for c in companions:
            c.pop(k, None)


_RELAY_CHAIN_MAX = 2


_CONTINUE_TASK_PROMPT = (
    "（系统提示：你上一条回复是任务回执，不是最终结果。"
    "现在实际执行该任务，完成后按正常回复协议输出最终回复）"
)


def _feedback_scope_key(adapter_name: str, is_private: bool, user_id: str, group_id: str | None) -> tuple[str, str]:
    """反馈便签与 relay 的 scope key:与 inflight 键同形(同一构造函数,勿手拼)。"""
    return make_inflight_key(adapter_name, is_private, user_id, group_id)


async def _post_send_feedback(
    *,
    key: tuple[str, str],
    reply_text: str,
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    is_private: bool,
    suppress_recursion: bool = False,
    not_final: bool = False,
    deferred_relay: list[tuple[str, str]] | None = None,
) -> None:
    """Queue NB notes and collect relay requests after a successful delivery.

    Only the caller with an ACP parent receipt provides a deferred list. A
    matching rule or not_final alone never starts another turn.
    """
    if suppress_recursion or (not reply_text and not not_final):
        return
    relay_rule = None
    for rule in (load_rules() if reply_text else ()):
        if rule.where not in ("reply", "all") or not rule.matches(reply_text):
            continue
        if rule.action == "note":
            task_notes.push_plugin_note(
                key, rule.name, rule.note, cooldown_sec=rule.cooldown_sec or 24 * 3600
            )
        elif rule.action == "relay" and relay_rule is None:
            relay_rule = rule

    if deferred_relay is not None and (not_final or relay_rule is not None):
        tag = f"relay:{relay_rule.name if relay_rule else 'not_final'}"
        prompt = (relay_rule.prompt if relay_rule and relay_rule.prompt else _CONTINUE_TASK_PROMPT)
        deferred_relay.append((tag, prompt))


async def _fire_continuation(
    *,
    key: tuple[str, str],
    bot: Bot,
    target,
    adapter_name: str,
    user_id: str,
    group_id: str | None,
    is_private: bool,
    delivery_generation: int,
    relay_parent: str,
    tag: str,
    prompt: str = _CONTINUE_TASK_PROMPT,
) -> None:
    """Schedule a bounded NB follow-up after acknowledged delivery."""
    if not _chain_allow(key, "relay", _RELAY_CHAIN_MAX):
        logger.warning(f"[ACP feedback] 接力链达上限({_RELAY_CHAIN_MAX}),不续跑 {key} tag={tag}")
        return
    _chain_bump(key, "relay")
    _fire_followup_turn(
        key=key,
        tag=tag, prompt=prompt,
        bot=bot, target=target, adapter_name=adapter_name,
        user_id=user_id, group_id=group_id, is_private=is_private, delivery_generation=delivery_generation,
        relay_parent=relay_parent,
    )


def _make_approval_notify(
    bot: Bot, adapter_name: str, scope_desc: str, *, is_private: bool, group_id: str | None
):
    """ACP approval_callback 工厂——登记挂起审批并私聊通知管理员。

    群聊侧不发任何消息(审批是管理员私事);通知失败只记日志,不拖垮主 turn。
    """
    async def _notify(approval: dict) -> None:
        entry = approvals_add_pending(
            run_id=str(approval.get("run_id") or ""),
            adapter=adapter_name,
            scope_desc=scope_desc,
            command=str(approval.get("command") or approval.get("preview") or ""),
            choices=[str(c) for c in (approval.get("choices") or [])],
            is_private=is_private,
            group_id=group_id,
            # The admin command must correlate to this exact live ACP request.
            request_id=str(approval.get("request_id") or ""),
        )
        lists = load_user_lists()
        from ..core.approval_policy import load_approval_policy
        masters = getattr(lists, "master_users", None)
        recipients = (
            set(masters)
            if load_approval_policy().notify_masters_only and masters is not None
            else set(lists.admin_users)
        )
        sent = await approvals_notify_admins(
            bot=bot, adapter_name=adapter_name, entry=entry,
            admin_users=recipients,
        )
        logger.info(
            f"[ACP approval] 审批挂起 #{entry.approval_id} run={entry.run_id} "
            f"scope={scope_desc} 通知管理员 {sent} 人"
        )

    return _notify


async def _emoji_like_quiet(
    bot: Bot, msg_id, emoji_id: int, *, group_id: str | None = None
) -> bool:
    """Return True only after the platform confirms the group reaction."""
    adapter_name = platform_compat.adapter_name_of(bot)
    if not group_id or not platform_compat.capabilities(adapter_name).emoji_reaction:
        return False
    try:
        accepted = await qqtpc_api.react_to_group_message(
            bot, adapter_name=adapter_name, group_id=group_id, message_id=msg_id, emoji_id=emoji_id,
        )
    except qqtpc_api.REJECTION_ERRORS:
        accepted = False
    except Exception as exc:
        logger.debug(f"[ACP] emoji 回执未确认: {type(exc).__name__}")
        return False
    if not accepted:
        logger.warning("[ACP] emoji 回执被平台拒绝")
    return accepted


# relay 域顶部 import 本域(_sweep_ts_marks),本域对 relay 的调用置底,
# 与 turns 域的底部 import 一起打破 feedback→relay→turns 加载环。
from .message_relay import (
    _chain_allow,
    _chain_bump,
    _fire_followup_turn,
)
