"""分节符正文信封：独立整行 `§` 是唯一标记，只有完整闭合的信封才可发送。

协议（取消共享分界）：

- 每份正文自己打开、自己闭合：独立一行 `§` 开头，独立一行 `§` 结尾。
- 单条 ``§\\n正文\\n§``；两条 ``§\\nA\\n§\\n§\\nB\\n§``——每份都有独立开头/闭合，
  闭合标记随它自己那份正文消费，绝不兼任下一份的开头。
- 旧共享分界 ``§\\nA\\n§\\nB\\n§`` 不再解析成两份：A 的闭合被 A 消费掉，B 缺自己的
  开头，按缺开头丢弃并留 WARNING。不留兼容分支。
- 静默：整段只含 `§` 与空白字符（``§``／``§§``／``§\\n§``／``§ §``／多行）——
  去掉 `§` 与空白后没有任何内容就是静默，不发送、也不报错。
- 只有完整闭合的信封可发送：第一个标记之前的正文（缺开头）、信封闭合之后又出现的
  游离正文、以及最后一个未配对标记之后的正文（缺末尾）都不是正文，不产生单位，
  只留一条可见 WARNING。
- 行内 `§`（``第 3 节 §3``）与带空格的 `§`（`` §``／``§ ``／`` § ``）都是普通
  正文，不是标记；代码围栏没有豁免——围栏内独立整行 `§` 同样闭合当前正文。
- 旧裸正文不保留兼容层：整段没有任何独立整行 `§` 时不产生单位（``no_marker``）。
- 单个单位超 ``MAX_BODY_CHARS`` 一律 fail-closed（``TextUnitsError``），绝不发半截。

本模块解析完整回复中的信封；除丢弃段的警告外无副作用。
"""

from __future__ import annotations

SEPARATOR = "§"
MAX_BODY_CHARS = 4000
# 发送单元类型。
TEXT_UNIT_KIND = "text"

# 不可发送段的原因：只用于日志，永远不参与发送决策。
_NO_MARKER = "no_marker"          # 整段没有任何独立整行 §（旧裸正文／缺开头也缺末尾）
_MISSING_OPEN = "missing_open"    # 出现在信封之外的正文（首个标记之前／两份之间）
_MISSING_CLOSE = "missing_close"  # 未配对的最后一个标记之后还有正文（没等到闭合）


class TextUnitsError(ValueError):
    """正文单位不合法：调用方必须 fail-closed，发送前整体拒绝。"""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _unit_length(text: str) -> int:
    """计量长度：内联 data URL 先摘掉，避免把整段 base64 当正文长度误判超限。"""
    from .media_payload import _detach_data_urls

    shrunk, _detached = _detach_data_urls(text)
    return len(shrunk)


def validate_body_length(text: str, *, max_body_chars: int = MAX_BODY_CHARS) -> None:
    """Apply the same per-unit budget to a parsed or projected body."""
    if _unit_length(text) > max_body_chars:
        raise TextUnitsError("body_overflow")


def _warn_dropped(reason: str, text: str) -> None:
    """不可发送段留一条可见日志（截断预览，绝不把整段正文写进日志）。"""
    from nonebot import logger

    flat = " ".join(text.split())
    preview = flat if len(flat) <= 80 else flat[:80] + "…"
    logger.warning(
        f"[ACP] 正文信封无效 reason={reason} chars={len(text)} preview={preview!r}"
    )


def normalize_section_text(text: str) -> str:
    """与 :func:`split_text_units` 同口径：CRLF／CR 都当 ``\\n``。"""
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")


def _envelope_pairs(positions: list[int]) -> list[tuple[int, int]]:
    """整行标记下标 → 独立信封对 (开, 闭)：偶数位打开、奇数位闭合。

    位置多于配对所需的那个尾巴是“还没等到闭合的开口”——它之后的正文一律算缺末尾。
    """
    return list(zip(positions[0::2], positions[1::2]))


def split_text_units(text: str, *, max_body_chars: int | None = MAX_BODY_CHARS) -> list[str]:
    """整段正文 → 有序发送单位。"""
    raw = normalize_section_text(text)
    if not raw.strip():
        return []
    # 静默优先：只含 § 与空白就是“什么都不说”，不做任何分段／报错分支。
    if not raw.replace(SEPARATOR, "").strip():
        return []
    lines = raw.split("\n")

    # 严格整行匹配：前后带空格（` §`、`§ `、` § `）都是普通正文，不切分。
    # 不设第二套规则：代码围栏内的整行 § 同样闭合，没有转义/豁免。
    positions = [index for index, line in enumerate(lines) if line == SEPARATOR]
    if not positions:
        _warn_dropped(_NO_MARKER, raw)
        return []

    head = "\n".join(lines[: positions[0]]).strip()
    if head:
        _warn_dropped(_MISSING_OPEN, head)
    units: list[str] = []
    previous_close: int | None = None
    for start, end in _envelope_pairs(positions):
        if previous_close is not None:
            stray = "\n".join(lines[previous_close + 1 : start]).strip()
            if stray:
                _warn_dropped(_MISSING_OPEN, stray)
        body = "\n".join(lines[start + 1 : end]).strip()
        previous_close = end
        if not body:
            continue  # 空信封（相邻标记或只有空白）不是正文，也不算违规。
        if max_body_chars is not None:
            validate_body_length(body, max_body_chars=max_body_chars)
        units.append(body)

    if len(positions) % 2 == 1:
        # 最后一个标记没等到自己的闭合：它前面的游离正文缺开头，后面的正文缺末尾。
        if previous_close is not None:
            stray = "\n".join(lines[previous_close + 1 : positions[-1]]).strip()
            if stray:
                _warn_dropped(_MISSING_OPEN, stray)
        tail = "\n".join(lines[positions[-1] + 1 :]).strip()
        if tail:
            _warn_dropped(_MISSING_CLOSE, tail)
    elif previous_close is not None:
        # 所有信封都闭合了：闭合行之后如果还有游离正文，它没有自己的开头（下一份
        # 正文必须自带独立开头），同样拒发，并留一条准确的 missing_open。
        stray = "\n".join(lines[previous_close + 1 :]).strip()
        if stray:
            _warn_dropped(_MISSING_OPEN, stray)
    return units


def units_from_text(text: str, *, max_body_chars: int = MAX_BODY_CHARS) -> list[dict]:
    """整段正文 → 有序 unit（body／媒体／文件／空 reply_to），静默返回 ``[]``。"""
    from .delivery_plan import _text_unit

    units: list[dict] = []
    for unit_text in split_text_units(text, max_body_chars=max_body_chars):
        unit = _text_unit(unit_text)
        if unit is not None:
            units.append(unit)
    return units


def decisions_from_text(text: str, *, max_body_chars: int | None = MAX_BODY_CHARS) -> list[dict]:
    """整段正文 → 有序决策（正文保持原文，媒体清洗留给共享计划器）。"""
    return [
        {"body": unit, "should_reply": True}
        for unit in split_text_units(text, max_body_chars=max_body_chars)
    ]
