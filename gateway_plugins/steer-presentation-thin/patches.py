"""Keep native steer delivery and natural-turn persistence on their own identities."""
from __future__ import annotations

from typing import Any, Callable

PATCH_ID = "steer-presentation-thin/1"
_MARK = "__steer_presentation_thin__"
_GENERATION_MARK = "steer-presentation-thin/generation/3"
_FOLLOWUP_MARK = "steer-presentation-thin/followup/1"


def make_persistence_guard(original: Callable, display_kind: str) -> Callable:
    """自然轮的干净正文／提交时间覆盖，永远不能落到独立 steer 行。

    上游用 ``ov_idx == msg_idx or msg is pending_cli_message`` 识别自然轮；这个
    位置／对象判断没有语义类型约束。一旦长任务、压缩或多模态行让它命中 steer，
    ``durable_user_row_content`` 就会把原自然轮正文与旧时间写到插话上。这里在
    同一入库边界补上身份不变量，而不是修改界面或事后清洗数据库。
    """

    def _db_flush_row(agent, msg, is_current_turn_user):
        if (
            isinstance(msg, dict)
            and msg.get("role") == "user"
            and msg.get("display_kind") == display_kind
        ):
            is_current_turn_user = False
        return original(agent, msg, is_current_turn_user)

    setattr(_db_flush_row, _MARK, PATCH_ID)
    return _db_flush_row


def make_reanchor_guard(original: Callable, display_kind: str) -> Callable:
    """压缩重锚不得把 steer 当作当前自然轮的 fallback。

    非 steer 结果完全沿用上游。只有上游误选 steer 时，才在剔除 steer 的原列表
    投影上重算，并把索引映射回原列表；不重写上游的精确匹配与合并摘要规则。
    """

    def reanchor_current_turn_user_idx(messages, user_message):
        idx = original(messages, user_message)
        if not isinstance(idx, int) or not (0 <= idx < len(messages)):
            return idx
        selected = messages[idx]
        if not (
            isinstance(selected, dict)
            and selected.get("role") == "user"
            and selected.get("display_kind") == display_kind
        ):
            return idx
        kept = [
            msg for msg in messages
            if not (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and msg.get("display_kind") == display_kind
            )
        ]
        filtered_idx = original(kept, user_message)
        if not isinstance(filtered_idx, int) or not (0 <= filtered_idx < len(kept)):
            return -1
        selected = kept[filtered_idx]
        return next(i for i, msg in enumerate(messages) if msg is selected)

    setattr(reanchor_current_turn_user_idx, _MARK, PATCH_ID)
    return reanchor_current_turn_user_idx


def make_final_override_guard(original: Callable, display_kind: str) -> Callable:
    """回合收尾的原地覆盖与入库 flush 遵守同一条 steer 身份边界。"""

    def _apply_persist_user_message_override(agent, messages):
        idx = getattr(agent, "_persist_user_message_idx", None)
        if isinstance(idx, int) and 0 <= idx < len(messages):
            msg = messages[idx]
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and msg.get("display_kind") == display_kind
            ):
                return None
        return original(agent, messages)

    setattr(_apply_persist_user_message_override, _MARK, PATCH_ID)
    return _apply_persist_user_message_override


def _unwrap_previous(fn: Callable) -> Callable:
    """热重载升级本插件既有包装时还原原始上游函数，避免叠包或残留旧版逻辑。"""
    seen: set[int] = set()
    cur = fn
    while callable(cur) and id(cur) not in seen and getattr(cur, _MARK, None):
        seen.add(id(cur))
        orig = getattr(cur, "__wrapped__", None)
        if callable(orig):
            cur = orig
            continue
        code = getattr(cur, "__code__", None)
        closure = getattr(cur, "__closure__", None)
        if code and closure and "original" in code.co_freevars:
            cell = closure[code.co_freevars.index("original")].cell_contents
            if callable(cell):
                cur = cell
                continue
        break
    return cur


def make_generation_guard(original: Callable) -> Callable:
    """新代际接管前的 steer 只 latch，绝不投进上一代缓存 agent。"""

    def steer_agent(self, ref, generation, text):
        adopted_generation, adopted_agent = self.adopted.get(ref.session_id, (None, None))
        if adopted_generation == generation and adopted_agent is not None and text is not None:
            return adopted_agent, False
        if text is None:
            return original(self, ref, generation, text)
        from gateway.session_busy_controls import adopts_owner_agent
        if not adopts_owner_agent(self, ref):
            return original(self, ref, generation, text)
        latched, texts = self.pending_steers.get(ref.session_id, (None, []))
        self.pending_steers[ref.session_id] = (
            generation, [*texts, text] if latched == generation else [text]
        )
        return None, True

    setattr(steer_agent, "__wrapped__", original)
    setattr(steer_agent, _MARK, _GENERATION_MARK)
    return steer_agent


def make_followup_api_execution_guard(original: Callable, api_execution_var: Any) -> Callable:
    """递归跟进轮（``_interrupt_depth > 0``）临时剥离 ``api_execution`` 首轮输入字段。

    仅清 ``content`` / ``history`` / ``resume_unanswered``，保留其他运行期字段，
    调用后无论正常返回还是异常都通过 ``finally`` 复原 ContextVar。
    """

    def guarded(self, *args, **kwargs):
        ctx = getattr(self, "_ctx", None)
        depth = getattr(ctx, "_interrupt_depth", 0) if ctx is not None else 0
        if not isinstance(depth, int) or depth <= 0:
            return original(self, *args, **kwargs)
        current = api_execution_var.get()
        if not isinstance(current, dict):
            return original(self, *args, **kwargs)
        if (
            current.get("content") is None
            and current.get("history") is None
            and not current.get("resume_unanswered")
        ):
            return original(self, *args, **kwargs)
        sanitized = {**current, "content": None, "history": None, "resume_unanswered": False}
        token = api_execution_var.set(sanitized)
        try:
            return original(self, *args, **kwargs)
        finally:
            api_execution_var.reset(token)

    setattr(guarded, "__wrapped__", original)
    setattr(guarded, _MARK, _FOLLOWUP_MARK)
    return guarded


class InstallState:
    def __init__(self, persistence: str, generation: str, followup: str) -> None:
        self.persistence = persistence
        self.generation = generation
        self.followup = followup

    def describe(self) -> str:
        return f"persistence={self.persistence} generation={self.generation} followup={self.followup}"


def _install_persistence_guard(session_persistence: Any, turn_context: Any, display_kind: str) -> str:
    if not isinstance(display_kind, str) or not display_kind:
        raise RuntimeError("steer-presentation-thin: STEER_DISPLAY_KIND is invalid")
    flush_row = getattr(session_persistence, "_db_flush_row", None)
    reanchor = getattr(turn_context, "reanchor_current_turn_user_idx", None)
    mixin = getattr(session_persistence, "SessionPersistenceMixin", None)
    final_override = getattr(mixin, "_apply_persist_user_message_override", None)
    if not all(callable(fn) for fn in (flush_row, reanchor, final_override)):
        raise RuntimeError("steer-presentation-thin: natural-turn persistence seam not found")
    changed = False
    if not getattr(flush_row, _MARK, None):
        session_persistence._db_flush_row = make_persistence_guard(flush_row, display_kind)
        changed = True
    if not getattr(reanchor, _MARK, None):
        turn_context.reanchor_current_turn_user_idx = make_reanchor_guard(reanchor, display_kind)
        changed = True
    if not getattr(final_override, _MARK, None):
        mixin._apply_persist_user_message_override = make_final_override_guard(
            final_override, display_kind
        )
        changed = True
    return "installed" if changed else "already"


def _install_generation_guard(authority_module: Any) -> str:
    mixin = getattr(authority_module, "SessionAuthority", None)
    current = getattr(mixin, "steer_agent", None)
    if mixin is None or not callable(current):
        raise RuntimeError("steer-presentation-thin: SessionAuthority.steer_agent not found")
    if getattr(current, _MARK, None) == _GENERATION_MARK:
        return "already"
    mixin.steer_agent = make_generation_guard(_unwrap_previous(current))
    return "installed"


def _install_followup_guard(turn_runner_module: Any, api_turn_module: Any) -> str:
    runner_cls = getattr(turn_runner_module, "TurnRunner", None)
    api_execution_var = getattr(api_turn_module, "api_execution", None)
    native_msg = getattr(runner_cls, "_native_image_run_message", None)
    load_history = getattr(runner_cls, "_load_turn_history", None)
    if runner_cls is None or api_execution_var is None or not all(callable(fn) for fn in (native_msg, load_history)):
        raise RuntimeError("steer-presentation-thin: TurnRunner followup seam not found")
    changed = False
    if getattr(native_msg, _MARK, None) != _FOLLOWUP_MARK:
        runner_cls._native_image_run_message = make_followup_api_execution_guard(
            _unwrap_previous(native_msg), api_execution_var
        )
        changed = True
    if getattr(load_history, _MARK, None) != _FOLLOWUP_MARK:
        runner_cls._load_turn_history = make_followup_api_execution_guard(
            _unwrap_previous(load_history), api_execution_var
        )
        changed = True
    return "installed" if changed else "already"


def install(
    prompt_builder: Any = None,
    session_persistence: Any = None,
    turn_context: Any = None,
    authority_module: Any = None,
    turn_runner_module: Any = None,
    api_turn_module: Any = None,
) -> InstallState:
    """Install the shared turn guards once; do not patch presentation or transport."""
    if prompt_builder is None:
        from agent import prompt_builder as prompt_builder
    if session_persistence is None:
        from agent import session_persistence as session_persistence
    if turn_context is None:
        from agent import turn_context as turn_context
    if authority_module is None:
        from gateway import session_authority as authority_module
    if turn_runner_module is None:
        from gateway import run_turn_runner as turn_runner_module
    if api_turn_module is None:
        from gateway import session_api_turn as api_turn_module
    return InstallState(
        persistence=_install_persistence_guard(
            session_persistence, turn_context,
            getattr(prompt_builder, "STEER_DISPLAY_KIND", "steer")
        ),
        generation=_install_generation_guard(authority_module),
        followup=_install_followup_guard(turn_runner_module, api_turn_module),
    )
