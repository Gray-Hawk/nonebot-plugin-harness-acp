"""Validate optional NB control for the next reply in an attached ACP session."""

from __future__ import annotations

from typing import Literal

from nonebot import logger
from pydantic import BaseModel, Field, model_validator

from ...core import control_intent
from ...core.routing import CallerScope
from ...core.session import session_domain
from ..auth import private_scope_refusal, scope_refusal


class SubmitControlInput(BaseModel):
    adapter: str = Field(..., description="Adapter name (lowercased), e.g. 'ob11'")
    user_id: str | None = Field(default=None, description="Private-chat target user id (mutually exclusive with group_id)")
    group_id: str | None = Field(default=None, description="Group id (mutually exclusive with user_id)")
    reply_to: str | None = Field(
        default=None,
        description='Quote one message of this conversation by its plugin m:id, e.g. "m:123" (nothing else is accepted)',
    )
    should_exit_active: bool | None = Field(
        default=None, description="true = leave the active window after this reply is sent"
    )
    pin_anchor: bool | None = Field(
        default=None, description="commission judgement turns only: true pins the current request into <pinned_tasks>"
    )
    release_anchor: str | None = Field(
        default=None, description='commissioner user_id or "all" to unpin finished task anchors'
    )
    answer_anchor: str | None = Field(
        default=None, description='commissioner user_id or "all": this reply answers that pinned task'
    )
    anchor_merge: str | None = Field(
        default=None, description="starter user_id of a pinned task this message belongs to (merge instead of pinning)"
    )
    not_final: bool | None = Field(
        default=None,
        description=(
            "Mark the next reply as a receipt, not the final result. "
            "NB can schedule a bounded follow-up after that reply is delivered."
        ),
    )

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "SubmitControlInput":
        if bool(self.user_id) == bool(self.group_id):
            raise ValueError("exactly one of user_id / group_id must be given")
        return self


class SubmitControlResult(BaseModel):
    ok: bool
    error: str | None = None
    scope: Literal["private", "group"]
    target_id: str
    domain: str
    registered: bool = False
    """Whether this call carries one control for its matching ACP execution."""
    fields: list[str] = Field(default_factory=list)
    ignored_fields: list[str] = Field(default_factory=list)
    """因任务锚总开关关闭而丢弃的锚字段（pin/release/answer/merge）；不为空时绝不假装已登记。"""
    pending: int = 0
    """Receipt-local count (0 or 1), never a shared queue depth."""
    control: dict[str, str | bool] = Field(default_factory=dict)


def submit_control_impl(
    inp: SubmitControlInput,
    *,
    scope: CallerScope | None,
    interface: str,
) -> SubmitControlResult:
    """Return validated control values without storing them by conversation."""
    is_private = inp.user_id is not None
    scope_kind: Literal["private", "group"] = "private" if is_private else "group"
    target_id: str = inp.user_id if is_private else inp.group_id  # type: ignore[assignment]
    domain = session_domain(inp.adapter)

    def _fail(error: str) -> SubmitControlResult:
        return SubmitControlResult(
            ok=False, error=error, scope=scope_kind, target_id=target_id,
            domain=domain,
        )

    if interface not in ("acp-standard", "acp-standard_stdio", "acp-agy_stdio") or scope is None or scope.acp_session_id is None:
        return _fail("control tools require an attached ACP session for this chat")

    if is_private:
        if (refusal := private_scope_refusal(inp.adapter, target_id, scope)) is not None:
            return _fail(refusal)
    else:
        refusal = scope_refusal(inp.adapter, target_id, scope)
        if refusal is not None:
            return _fail(refusal)

    try:
        control = control_intent.build_control(
            reply_to=inp.reply_to,
            should_exit_active=inp.should_exit_active,
            pin_anchor=inp.pin_anchor,
            release_anchor=inp.release_anchor,
            answer_anchor=inp.answer_anchor,
            anchor_merge=inp.anchor_merge,
            not_final=inp.not_final,
        )
    except control_intent.ControlIntentError as exc:
        logger.info(f"[MCP submit_control] 拒绝控制: {exc} (adapter={inp.adapter})")
        return _fail(str(exc))

    # 任务锚总开关关闭：回执不携带锚控制，非锚控制照常。
    # 只有锚字段时返回 ok=False + ignored_fields，明确告诉模型“没登记”，不假装成功。
    ignored_fields: list[str] = []
    if control and not control_intent.task_anchor_enabled():
        control, ignored_fields = control_intent.drop_anchor_fields(control)
        if ignored_fields:
            logger.info(
                f"[MCP submit_control] 任务锚开关关闭，丢弃锚字段 scope={scope_kind} "
                f"adapter={inp.adapter} target={target_id} ignored={ignored_fields}"
            )

    if not control:
        if ignored_fields:
            return SubmitControlResult(
                ok=False,
                error=(
                    "task anchors are disabled (chat_config.yaml task_anchor_enabled=false); "
                    f"anchor control {ignored_fields} was not registered"
                ),
                scope=scope_kind, target_id=target_id, domain=domain,
                ignored_fields=ignored_fields,
            )
        # 一次空调用等于“什么都不登记”：正文照缺省控制发送，不算失败。
        return SubmitControlResult(
            ok=True, scope=scope_kind, target_id=target_id, domain=domain,
        )

    logger.info(
        f"[MCP submit_control] prepared receipt scope={scope_kind} adapter={inp.adapter} "
        f"target={target_id} fields={sorted(control)}"
        + (f" ignored={ignored_fields}" if ignored_fields else "")
    )
    return SubmitControlResult(
        ok=True, scope=scope_kind, target_id=target_id, domain=domain,
        registered=True, fields=sorted(control), ignored_fields=ignored_fields,
        pending=1, control=control,
    )
