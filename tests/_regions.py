"""测试共用判据:聊天消息区域块。

仅供历史呈现夹具使用；现役 ACP 正文不包含这个聊天区外壳。
"""
from __future__ import annotations


from scripts import _prompt_probe as prompt_probe


def wrap_region(rows: str) -> str:
    """消息行正文 → 完整区域块(开标签、固定说明、行、闭标签,段落之间空一行)。"""
    return "\n\n".join([prompt_probe._CHAT_REGION_OPEN, prompt_probe._CHAT_REGION_NOTE, rows, prompt_probe._CHAT_REGION_CLOSE])


def region_rows(text: str) -> str:
    """区域块 → 区域内消息行正文;不是区域块就抛 AssertionError。"""
    lines = text.split("\n")
    if len(lines) < 7:
        raise AssertionError(f"不是区域块(行数不足): {text!r}")
    if lines[0] != prompt_probe._CHAT_REGION_OPEN:
        raise AssertionError(f"缺区域开标签: {lines[0]!r}")
    if lines[1] != "":
        raise AssertionError(f"开标签后缺空行: {text!r}")
    if lines[2] != prompt_probe._CHAT_REGION_NOTE:
        raise AssertionError(f"缺区域固定说明: {lines[2]!r}")
    if lines[3] != "":
        raise AssertionError(f"固定说明后缺空行: {text!r}")
    if lines[-1] != prompt_probe._CHAT_REGION_CLOSE:
        raise AssertionError(f"缺区域闭标签: {lines[-1]!r}")
    if lines[-2] != "":
        raise AssertionError(f"闭标签前缺空行: {text!r}")
    return "\n".join(lines[4:-2])


def is_region(text: str) -> bool:
    try:
        region_rows(text)
    except AssertionError:
        return False
    return True
