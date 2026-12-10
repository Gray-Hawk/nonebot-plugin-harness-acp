"""AGY（Antigravity CLI）独立适配器工厂。

接线口是现行 ``Candidate(connect=...)``：``ProductionHost`` 在
``AGENT_ACP_BACKEND=agy_stdio`` 时把本工厂产出的 ``connect`` 传进去，
``core/acp/registry.py`` 不新增条目，标准 v1／v2 后端一行不改。

普通能力（文本、两轮、resume、取消、原生命令、动态命令投影）走 ACP v1；
流式 § 单位、steer、``session/set_model`` 等额外能力由
:class:`~.client.AgyExtension` 显式声明，宿主按能力调用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .client import (
    CAP_MODEL_SELECT,
    CAP_NATIVE_COMPACT,
    CAP_STEER,
    CAP_STREAM_UNITS,
    CAP_SYSTEM_PROMPT_APPEND,
    AgyExtension,
    AgySession,
    AgyStdioClient,
    AgyTurn,
    system_prompt_hash,
)

__all__ = [
    "CAP_MODEL_SELECT",
    "CAP_NATIVE_COMPACT",
    "CAP_STEER",
    "CAP_STREAM_UNITS",
    "CAP_SYSTEM_PROMPT_APPEND",
    "AgyExtension",
    "AgySession",
    "AgyStdioClient",
    "AgyTurn",
    "connection_factory",
    "system_prompt_hash",
]


def connection_factory(
    argv: Sequence[str],
    workspace: str,
    overrides: Mapping[str, str] | None = None,
    *,
    model: str = "",
    agent: str = "",
    mcp_server: dict | None = None,
    mcp_tools: Sequence[str] | None = None,
):
    """构造一次性 ``connect`` 注入 ``Candidate``。

    ``argv`` 复用 ``AGENT_ACP_ARGV``：首项是可执行文件，后续是该 CLI 的通用参数
    （AGY 通常为 ``acp --process-per-session``）；``overrides`` 复用
    ``AGENT_ACP_ENV``，只覆盖进程环境里的同名键。沙箱参数由适配器按 agy 持久
    设置补齐（与旧候选同一实现）。

    ``uncertain_sessions`` 是**连接工厂闭包**里的集合：子进程崩溃后 Candidate 重新
    调本工厂造新客户端时，同一个集合被带过去——不重放、只有 /clear 能重开的不变量
    因此不会因为换了一个客户端实例而丢失（与 standard_stdio 同口径）。
    """
    argv = tuple(argv)
    if not argv:
        raise ValueError("agy_stdio requires a non-empty AGENT_ACP_ARGV")
    env_overrides = dict(overrides or {})
    uncertain_sessions: set[str] = set()

    async def connect(_url, *, timeout, bearer, on_update, on_permission):
        client = AgyStdioClient(
            cli_path=argv[0],
            cli_args=argv[1:],
            model=model,
            agent=agent,
            workspace=workspace,
            prompt_timeout=timeout,
            rpc_timeout=min(float(timeout), 60.0),
            env_overrides=env_overrides,
            mcp_server=mcp_server,
            mcp_tools=mcp_tools,
            uncertain=uncertain_sessions,
            on_update=on_update,
            on_permission=on_permission,
        )
        try:
            # 与标准连接器一致：连接成功时已完成 ACP 握手，宿主随后读到的能力是
            # 对端真实广告（systemPrompt 扩展、image、resume…），不是空默认值。
            await client._ensure_started()
        except BaseException:
            await client.close()
            raise
        return client

    return connect
