"""Source-only render probes reused by the presentation regression fixtures.

呈递文法只有 ``prompt_builder`` 一份实现；本模块只做导出，不给历史夹具留第二套
平行呈递代码。
"""
from __future__ import annotations

from nonebot_plugin_harness_acp.core.prompt_builder import (  # noqa: F401
    QuoteContext,
    _render_chat_line,
    _render_chat_region,
    _render_current_row_lines,
    _row_marks,
    quote_in_live_context,
    render_chat_region,
    render_current_rows,
    rewrite_quote_prefix,
)

ANCHOR_PROMPT_MARKERS: tuple[str, ...] = (
    "任务锚",
    "pinned_tasks",
    "pin_anchor",
    "release_anchor",
    "answer_anchor",
    "anchor_merge",
    "钉锚",
    "松锚",
)


def anchor_prompt_residue(text: str) -> list[str]:
    """返回文本里残留的锚标记（空列表 = 干净），供关闭路径回归使用。"""
    return [marker for marker in ANCHOR_PROMPT_MARKERS if marker in text]
