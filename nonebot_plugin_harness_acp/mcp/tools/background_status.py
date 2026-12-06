"""后台任务的只读查询；没有可读登记源时运行态未知。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ...core.routing import CallerScope
from ...core.running_tasks import collect_running
from ...core.background_report_runtime import conversation_identity
from ..auth import private_scope_refusal, scope_refusal

# 运行态未知时的统一口径；模型不得把空 running 列表当作“没有任务”。
UNKNOWN_RUNNING_NOTE = (
    "没有可读的真实运行源：running 为空不能证明没有后台任务在跑。"
    "需要确认在跑任务时请明确说明运行态未知。"
)
class GetBackgroundTasksInput(BaseModel):
    adapter: str = Field(..., description="Adapter name (lowercased), e.g. 'ob11'")
    user_id: str | None = Field(default=None, description="Private-chat user id (mutually exclusive with group_id)")
    group_id: str | None = Field(default=None, description="Group id (mutually exclusive with user_id)")

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "GetBackgroundTasksInput":
        if bool(self.user_id) == bool(self.group_id):
            raise ValueError("exactly one of user_id / group_id must be given")
        return self


class BackgroundRunningItem(BaseModel):
    task_id: str
    source: str
    """真实运行源：kanban（看板执行中卡片）/ delegation（后台子代理登记）。"""
    state: Literal["running"] = "running"
    title: str = ""
    assignee: str = ""
    started_at: float | None = None
    run_id: str = ""
    last_heartbeat_at: float | None = None


class GetBackgroundTasksResult(BaseModel):
    ok: bool
    error: str | None = None
    scope: Literal["private", "group"]
    target_id: str
    running: list[BackgroundRunningItem] = Field(default_factory=list)
    running_count: int = 0
    running_sources: list[str] = Field(default_factory=list)
    """本次真正读到数据的运行源；空 = 运行态未知。"""
    running_source_errors: list[str] = Field(default_factory=list)
    running_unknown: bool = False
    note: str = ""


def get_background_tasks_impl(
    inp: GetBackgroundTasksInput,
    *,
    scope: CallerScope | None,
    running_sources=None,
    limit: int = 20,
) -> GetBackgroundTasksResult:
    """读取现役后台任务登记。"""
    is_private = inp.user_id is not None
    scope_kind: Literal["private", "group"] = "private" if is_private else "group"
    target_id: str = inp.user_id if is_private else inp.group_id  # type: ignore[assignment]

    def _fail(error: str) -> GetBackgroundTasksResult:
        return GetBackgroundTasksResult(
            ok=False, error=error, scope=scope_kind, target_id=target_id,
        )

    check_scope = private_scope_refusal if is_private else scope_refusal
    if (refusal := check_scope(inp.adapter, target_id, scope)) is not None:
        return _fail(refusal)

    identity = conversation_identity(inp.adapter, is_private, inp.user_id, inp.group_id)
    running_items, running_sources_ok, running_errors = collect_running(
        running_sources, session_prefix='', limit=limit, identity=identity,
    )
    running = [
        BackgroundRunningItem(
            task_id=str(item.get("task_id") or ""),
            source=str(item.get("source") or ""),
            title=str(item.get("title") or ""),
            assignee=str(item.get("assignee") or ""),
            started_at=item.get("started_at"),
            run_id=str(item.get("run_id") or ""),
            last_heartbeat_at=item.get("last_heartbeat_at"),
        )
        for item in running_items
    ]

    running_unknown = not running_sources_ok

    return GetBackgroundTasksResult(
        ok=True,
        scope=scope_kind,
        target_id=target_id,
        running=running,
        running_count=len(running),
        running_sources=running_sources_ok,
        running_source_errors=running_errors,
        running_unknown=running_unknown,
        note=UNKNOWN_RUNNING_NOTE if running_unknown else "",
    )
