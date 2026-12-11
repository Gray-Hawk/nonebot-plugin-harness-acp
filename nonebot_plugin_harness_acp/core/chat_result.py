"""Result returned by a chat transport to the NB handler."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatResult:
    raw_text: str
    structured: dict[str, Any] | None = None
    media_urls: list[str] = field(default_factory=list)
    file_paths: list[str] = field(default_factory=list)
    """本部署补丁: 回复里引用到的本地文件路径(MEDIA:/path 等),
    供 handler 层 send_local_files 上传文件本体。白名单判定在发送侧。"""
    parse_failed: bool = False
    parse_failed_reason: str = ""
    """Reason returned by ACP admission or terminal decoding, when available."""

    is_transport_error: bool = False
    """ACP request failed; the handler must not deliver diagnostic text as a reply."""

    transport_error_code: int | None = None
    """上游传输或协议错误码（供故障熔断分类与脱敏告警使用）。"""

    transport_error_detail: str = ""
    """经 redact_acp_text 脱敏后的简短错误原文，仅限显式主人故障告警使用。"""

    is_local_refusal: bool = False
    """请求在调用上游前被本地能力边界拒绝。

    提示仍可对用户可见，但本轮内容未进入模型：不得推进增量水位或写模型回复时间戳。
    """

    terminal_decisions: list[dict[str, Any]] | None = None
    """Ordered reply sections decoded from a completed turn."""

    streamed_decisions: list[dict[str, Any]] | None = None
    """Ordered reply sections already delivered incrementally during the turn."""

    # Process-local ACP execution identity; never a human message ID or persisted outbox field.
    acp_memory_sources: tuple = field(default=(), repr=False, compare=False)
    auto_compacted: bool = False
    """对端在普通轮次中自动触发了上下文压缩（例如 usage_update 出现大幅回落）。"""

    is_interrupted: bool = False
    """ACP 回合被取消或中断。
    handler 硬静默:终止是管理员的主动动作,命令回执已说明,不再发错误兜底文本。"""

    is_stale_generation: bool = False
    """消息入场代际低于 clear 栅栏，提交前失败关闭。

    与普通取消分开：活动包装层据此撤销本轮打开过的闲置动作资格，避免空保活会话。
    """

    run_id: str | None = None
    """NB delivery intent identity; the name is retained at outbound call boundaries."""
    user_notice: str = ""
    """Optional safe host-authored refusal; never upstream diagnostic or model output."""
