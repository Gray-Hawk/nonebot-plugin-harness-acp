"""get_recent_messages: 拉取一个群或一个私聊会话的最近 N 条消息(文本 + 媒体计数,不含字节)。

群私双路(group_id / user_id 互斥二选一):
  - 群侧(行为不变):adapter + group_id,范围判定沿用 CallerScope 的群模型;
  - 私侧:adapter + user_id,内部按 (adapter, private_owner_id=user_id) 查
    `group_id IS NULL` 的私聊行(MessageStore.get_recent 已有该 where 与索引),
    只读目标 owner 的会话,不跨私聊串号。闸只有一条:调用方必须可识别。
  - 精准回查：传 `message_ids`（1..20）时改为同会话 `WHERE id IN (…)`，
    只返回这些 m:id（越权/不存在静默缺席），忽略 limit/before_ts。

返回每条消息的 `id` (DB 主键),供 Agent 后续调用 `get_message_images`
按 id 取图字节。不返回原始图片 URL，避免 Agent 直接
读到 CDN 链接,统一走 MCP 工具拿字节(URL 可能短效,且能避免 prompt token 浪费)。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, StrictInt, model_validator

from ...core.chat_config import load_chat_config
from ...core.routing import CallerScope
from ..auth import private_scope_refusal, scope_refusal


class GetRecentMessagesInput(BaseModel):
    adapter: str
    group_id: str | None = Field(
        default=None,
        description=(
            "Group ID (mutually exclusive with user_id). Group chat: the latest messages "
            "of this group's buffer."
        ),
    )
    user_id: str | None = Field(
        default=None,
        description=(
            "Private-chat owner user id (mutually exclusive with group_id). Private chat: "
            "the latest messages of that owner's private conversation with the bot."
        ),
    )
    limit: int = Field(default=20, ge=1, le=100)
    before_ts: int | None = Field(
        default=None,
        description="Unix timestamp (ms);只返回 ts 严格小于此值的消息(分页拉取早于某点的历史)",
    )
    message_ids: list[StrictInt] | None = Field(
        default=None,
        description=(
            "按 m:id 精准回查（1..20 条，去重保序）：此时忽略 limit/before_ts，"
            "只返回这些消息；越权或不属于当前会话的 id 静默忽略。"
        ),
    )

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "GetRecentMessagesInput":
        if bool(self.group_id) == bool(self.user_id):
            raise ValueError("exactly one of group_id / user_id must be given")
        return self

    @model_validator(mode="after")
    def _normalize_message_ids(self) -> "GetRecentMessagesInput":
        """``message_ids`` 去重保序；空列表、非正整数、超上限都给出清晰校验错。"""
        if self.message_ids is None:
            return self
        if not self.message_ids:
            raise ValueError("message_ids must not be empty")
        if len(self.message_ids) > 20:
            raise ValueError("message_ids accepts at most 20 ids")
        deduped: list[int] = []
        for value in self.message_ids:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("message_ids must be positive integers (m:id)")
            if value not in deduped:
                deduped.append(value)
        self.message_ids = deduped
        return self


class RecentMessageView(BaseModel):
    id: int = Field(..., description="DB 主键;调 get_message_images 时引用")
    ts: int = Field(..., description="Unix timestamp (ms)")
    user_id: str
    nickname: str
    content: str
    image_count: int = Field(..., description="该消息附带的普通图数量;0 表示无图")
    sticker_count: int = Field(default=0, description="该消息附带的收藏表情(sticker)数量;同样可用 get_message_images 召回")
    file_count: int = Field(default=0, description="该消息附带的文件数量;可用 get_message_files 按 (message_id, idx) 取回")
    is_bot: bool


class GetRecentMessagesResult(BaseModel):
    messages: list[RecentMessageView]
    error: str | None = None
    """非 None 表示这次调用被拒(越权或未识别调用方),messages 为空。

    走返回值而不是抛异常:FastMCP 对工具体里的任何异常都 logger.exception,越权是预期内的
    判定结果,不该在 bot 日志里刷 traceback。与 push_message 的 ok/error 形状一致。
    """


async def get_recent_messages_impl(
    inp: GetRecentMessagesInput,
    *,
    message_buffer,
    scope: CallerScope | None,
) -> GetRecentMessagesResult:
    # 读也要收敛:能读别的群/别人的私聊历史,隔离同样是破的。判定在取数之前。
    if inp.group_id is not None:
        refusal = scope_refusal(inp.adapter, inp.group_id, scope)
    elif inp.user_id is not None:
        refusal = private_scope_refusal(inp.adapter, inp.user_id, scope)
    else:  # pragma: no cover - model_validator 已挡,这里只为类型收窄
        return GetRecentMessagesResult(
            messages=[], error="exactly one of group_id / user_id must be given"
        )
    if refusal is not None:
        return GetRecentMessagesResult(messages=[], error=refusal)

    def _views(rows) -> list[RecentMessageView]:
        return [
            RecentMessageView(
                id=m.id if m.id is not None else 0,
                ts=m.ts,
                user_id=m.user_id,
                nickname=m.nickname,
                content=m.content,
                image_count=len(m.image_urls),
                sticker_count=len(m.sticker_urls),
                file_count=len(m.file_entries),
                is_bot=m.is_bot,
            )
            for m in rows
        ]

    if inp.message_ids:
        # 按 m:id 精准回查：WHERE 仍收在 adapter 会话域 + 群/私聊归属里，
        # 不存在或不属于本会话的 id 静默缺席（不泄露跨会话存在性）。
        rows = message_buffer.get_by_ids(
            adapter=inp.adapter,
            group_id=inp.group_id,
            message_ids=inp.message_ids,
            owner_user_id=inp.user_id,
        )
        return GetRecentMessagesResult(messages=_views(rows))

    cap = load_chat_config().mcp_recent_limit_max
    effective_limit = min(inp.limit, cap)
    # 群侧 owner_user_id 传了也不参与 where(store 只在 group_id IS NULL 时用它)。
    rows = message_buffer.get_recent(
        adapter=inp.adapter,
        group_id=inp.group_id,
        limit=effective_limit,
        before_ts=inp.before_ts,
        owner_user_id=inp.user_id,
    )
    return GetRecentMessagesResult(messages=_views(rows))
