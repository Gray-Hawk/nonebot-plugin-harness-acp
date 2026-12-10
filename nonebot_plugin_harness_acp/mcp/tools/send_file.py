"""Deliver local (non-image) files to an authorized chat via the native upload API.

这是本地文件出站的 MCP 入口：只负责把「已经在允许目录里的非图片文件」交给
``core.outbound.send_local_files``，与回复正文里的 ``MEDIA:`` 文件引用走同一条
Milky／OneBot 原生上传链路，不另造第二发送通道。

边界：
  - 图片（png/jpg/gif/webp/bmp）不走这里——图片是图片消息（回复正文 ``MEDIA:``
    标签内联，或 push_message 的 http(s)/data: image_urls），不是文件上传。
  - 白名单、能力位、路由与体积上限全部由 ``send_local_files`` 裁决；本模块只把
    逐文件结局如实回报，绝不把「没发出去」报成成功。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from nonebot import logger

from ...core import outbound
from ...core.media_whitelist import is_image_path
from ...core.routing import CallerScope
from .push_message import resolve_push_target


class SendFileInput(BaseModel):
    adapter: str = Field(
        ..., description="Adapter name (lowercased), e.g. 'milky' or 'ob11'"
    )
    group_id: str | None = Field(
        default=None, description="Group id (mutually exclusive with user_id)"
    )
    user_id: str | None = Field(
        default=None,
        description="Private-chat peer id (mutually exclusive with group_id; must be "
        "listed in private_allow / the admin set)",
    )
    file_paths: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Absolute paths of local non-image files on the bot host. Each path "
        "must sit inside the bridge's allowlisted roots (the plugin scratch directory or "
        "media_config.yaml media_allow_dirs); the result lists the allowed roots when a "
        "path is rejected.",
    )

    @model_validator(mode="after")
    def _exactly_one_target(self) -> "SendFileInput":
        if bool(self.group_id) == bool(self.user_id):
            raise ValueError("exactly one of group_id / user_id must be given")
        return self


class FileOutcome(BaseModel):
    path: str
    ok: bool
    status: str
    """sent / rejected / failed / unsupported / cancelled。"""
    error: str | None = None


class SendFileResult(BaseModel):
    ok: bool
    """只有每个请求的文件都上传成功时才为 true；部分成功为 false 并逐项说明。"""
    sent: int
    failed: int
    files: list[FileOutcome] = Field(default_factory=list)
    error: str | None = None
    """目标级失败（越权／无活跃会话／私聊白名单／路由不可用）时的原因。"""


_IMAGE_HINT = (
    "image files are sent as image messages, not file uploads: put a "
    "MEDIA:<absolute path> tag in your reply text (whitelisted local images are "
    "inlined), or pass an http(s)/data: URL in push_message.image_urls. "
    "send_file only uploads non-image files."
)


async def send_file_impl(
    inp: SendFileInput,
    *,
    active_sessions,
    bot_registry,
    scope: CallerScope | None,
) -> SendFileResult:
    """上传本地文件并逐项回报。scope 没有默认值：漏传是 TypeError，不是静默放行。"""
    resolved, resolve_error = resolve_push_target(
        adapter=inp.adapter,
        group_id=inp.group_id,
        user_id=inp.user_id,
        active_sessions=active_sessions,
        bot_registry=bot_registry,
        scope=scope,
        rate_limited=False,
    )
    if resolved is None:
        return SendFileResult(
            ok=False,
            sent=0,
            failed=len(inp.file_paths),
            error=resolve_error,
            files=[
                FileOutcome(path=raw, ok=False, status="failed", error=resolve_error)
                for raw in inp.file_paths
            ],
        )

    outcomes: dict[int, FileOutcome] = {}
    sendable: list[tuple[int, str]] = []
    for index, raw in enumerate(inp.file_paths):
        if is_image_path(raw):
            outcomes[index] = FileOutcome(
                path=raw, ok=False, status="rejected", error=_IMAGE_HINT
            )
        else:
            sendable.append((index, raw))

    report: list[outbound.LocalFileOutcome] = []
    if sendable:
        await outbound.send_local_files(
            bot=resolved.bot,
            target=resolved.target,
            file_paths=[raw for _, raw in sendable],
            adapter_name=inp.adapter,
            report=report,
        )
        if len(report) != len(sendable):  # pragma: no cover - send_local_files 保证逐项回报
            logger.warning(
                f"[MCP send_file] 上传回报数量不符 requested={len(sendable)} reported={len(report)}"
            )
        for (index, raw), item in zip(sendable, report):
            outcomes[index] = FileOutcome(
                path=raw,
                ok=item.status == "sent",
                status=item.status,
                error=item.error,
            )

    # 漏项按「未发出」上报：任何情况下都不允许缺省成功。
    for index, raw in enumerate(inp.file_paths):
        outcomes.setdefault(
            index,
            FileOutcome(
                path=raw, ok=False, status="failed", error="upload did not report an outcome"
            ),
        )
    files = [outcomes[index] for index in range(len(inp.file_paths))]
    sent = sum(1 for item in files if item.ok)
    failed = len(files) - sent
    logger.info(
        f"[MCP send_file] adapter={inp.adapter} target={resolved.target_id} "
        f"private={resolved.is_private} sent={sent} failed={failed}"
    )
    return SendFileResult(ok=failed == 0, sent=sent, failed=failed, files=files)
