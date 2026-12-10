"""本插件反向 MCP server 已登记的工具名（安全白名单的唯一来源）。

AGY 适配器的 MCP 权限自动放行只对「来源 server 名精确匹配 + 工具名在这个集合里」
成立：绝不按裸 ``mcp_`` 前缀放行第三方 MCP 工具。放在 ``core`` 而不是 ``mcp.server``
里，是为了让宿主的装配路径不必为了一个常量去 import 整个 MCP 服务模块。

测试 ``tests.test_acp_agy_adapter`` 用 AST 核对本集合与 ``mcp/server.py`` 里
``@mcp.tool()`` 实际装饰的函数名一致：新增／改名工具而忘了同步这里会被直接抓出来。
"""

from __future__ import annotations

NBMCP_TOOL_NAMES: frozenset[str] = frozenset({
    "push_message",
    "send_file",
    "recall_message",
    "poke_user",
    "list_active_sessions",
    "get_recent_messages",
    "get_message_images",
    "search_sticker_library",
    "preview_sticker",
    "get_message_files",
    "browse_group_files",
    "download_group_file",
    "submit_control",
    "get_background_tasks",
})
