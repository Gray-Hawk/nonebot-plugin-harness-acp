"""AGY 流式正文单位：与 ``core/reply_sections`` 同一份「独立开闭对」协议。

本文件只服务 AGY 适配器的流式扩展（``on_unit``）。终态解析**直接复用**
``core.reply_sections``（同一个 ``split_text_units`` 与同一个 ``TextUnitsError``），
所以流式增量与宿主终态判定不可能出现两套相反分界：

- 每份正文自己打开、自己闭合：``§\\n正文\\n§``；闭合标记随它自己那份正文消费，
  绝不兼任下一份的开头。旧共享分界 ``§\\nA\\n§\\nB\\n§`` 不再解析成两份。
- 只有完整闭合的信封才是正文：第一个标记之前、两个信封之间、最后一个未配对标记
  之后的游离正文一律不投递（只留 WARNING）。
- ``take_closed_units``：帧到达时拆出已经闭合的单位，返回 ``(units, remainder)``；
  remainder 是原输入原样切片（帧尾 ``\\r`` 原样保留，跨帧才能拼回同一 CRLF），
  起点是最后一个还没闭合的开口标记（或最后一个闭合行之后）。
- ``take_closed_units`` / ``split_text_units`` 都按需 fail-closed：单个单位超
  ``MAX_BODY_CHARS`` 抛 ``TextUnitsError('body_overflow')``。
"""

from __future__ import annotations

from ....reply_sections import (  # 统一协议与异常类型：终态解析只有这一份实现
    MAX_BODY_CHARS,
    SEPARATOR,
    TextUnitsError,
    split_text_units,
)

_MISSING_OPEN = "missing_open"

__all__ = [
    "MAX_BODY_CHARS",
    "SEPARATOR",
    "TextUnitsError",
    "split_text_units",
    "take_closed_units",
]


def _unit_length(text: str) -> int:
    from ....media_payload import _detach_data_urls

    shrunk, _detached = _detach_data_urls(text)
    return len(shrunk)


def _warn_dropped(reason: str, text: str) -> None:
    from nonebot import logger

    flat = " ".join(text.split())
    preview = flat if len(flat) <= 80 else flat[:80] + "…"
    logger.warning(f"[ACP agy] 正文信封无效 reason={reason} chars={len(text)} preview={preview!r}")


def _normalize_with_origin(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    origin: list[int] = []
    index = 0
    size = len(text)
    while index < size:
        char = text[index]
        if char == "\r":
            chars.append("\n")
            origin.append(index)
            index += 2 if index + 1 < size and text[index + 1] == "\n" else 1
        else:
            chars.append(char)
            origin.append(index)
            index += 1
    origin.append(size)
    return "".join(chars), origin


def _line_offsets(lines: list[str]) -> list[int]:
    offsets = [0]
    for line in lines[:-1]:
        offsets.append(offsets[-1] + len(line) + 1)
    return offsets


def take_closed_units(
    text: str,
    *,
    max_body_chars: int = MAX_BODY_CHARS,
    flush_tail: bool = False,
) -> tuple[list[str], str]:
    """流式增量：取出已经闭合的正文单位，返回 ``(units, remainder)``。

    ``flush_tail=True`` 仅用于文本阶段自然停顿（如 ``tool_call`` 到达）：若最后一行
    无尾换行但整行恰好是 ``§`` 且与前面开口构成偶数闭合对，允许立刻闭合吐出，
    避免工具调用前最后一段完整信封被滞留到后续文本或终态。
    """
    source = text or ""
    raw, origin = _normalize_with_origin(source)
    if not raw:
        return [], ""
    lines = raw.split("\n")
    # 最后一行没有换行终结时不能当整行标记（可能是 §B 的前半截）。
    ended = len(lines) if raw.endswith("\n") else len(lines) - 1
    if flush_tail and ended < len(lines) and lines[-1] == SEPARATOR:
        prior_marks = sum(1 for index in range(ended) if lines[index] == SEPARATOR)
        if prior_marks % 2 == 1:
            ended = len(lines)
    positions = [index for index in range(ended) if lines[index] == SEPARATOR]
    if not positions:
        # 流式阶段没有标记很正常（半截正文／还没开始信封）：不告警、原样留给下一次，
        # 终态由 reply_sections 统一判定并留一条 WARNING。
        return [], source
    head = "\n".join(lines[: positions[0]]).strip()
    if head:
        _warn_dropped(_MISSING_OPEN, head)
    units: list[str] = []
    previous_close: int | None = None
    for start, end in zip(positions[0::2], positions[1::2]):
        if previous_close is not None:
            stray = "\n".join(lines[previous_close + 1 : start]).strip()
            if stray:
                _warn_dropped(_MISSING_OPEN, stray)
        body = "\n".join(lines[start + 1 : end]).strip()
        previous_close = end
        if not body:
            continue  # 空信封（相邻标记或只有空白）不是正文，也不算违规。
        if _unit_length(body) > max_body_chars:
            raise TextUnitsError("body_overflow")
        units.append(body)
    # 还没闭合的开口标记（奇数个）从它自己开始留给下一次；全部闭合则从上一次闭合
    # 行之后留给下一次（那里只可能是下一份的开头或游离正文）。
    consumed = positions[-1] if len(positions) % 2 == 1 else positions[-1] + 1
    if consumed >= len(lines):
        return units, ""
    return units, source[origin[_line_offsets(lines)[consumed]] :]
