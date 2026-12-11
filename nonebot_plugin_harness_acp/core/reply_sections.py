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

from typing import Callable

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


def _normalize_with_origin(text: str) -> tuple[str, list[int]]:
    """把 CRLF／CR 归一化为 ``\\n``，同时记住每个归一化字符在原串中的下标。"""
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
    """全局流式增量切分：取出已经闭合的正文单位，返回 ``(units, remainder)``。

    与 :func:`split_text_units` 共享同一套独立开闭对协议，避免流式与终态分歧：
    - 帧尾未以换行结束的行不判为整行标记（避免拆帧误判 ``§B`` 的前半截）；
    - ``flush_tail=True`` 用于自然停顿（工具调用边界／短空闲超时）：若末行无尾换行
      但整行恰好是 ``§`` 且与前面开口构成偶数闭合对，立刻闭合吐出；
    - 单单位超 ``max_body_chars`` 立刻抛 :class:`TextUnitsError`（fail-closed）。
    """
    source = text or ""
    raw, origin = _normalize_with_origin(source)
    if not raw:
        return [], ""
    lines = raw.split("\n")
    ended = len(lines) if raw.endswith("\n") else len(lines) - 1
    if flush_tail and ended < len(lines) and lines[-1] == SEPARATOR:
        prior_marks = sum(1 for index in range(ended) if lines[index] == SEPARATOR)
        if prior_marks % 2 == 1:
            ended = len(lines)
    positions = [index for index in range(ended) if lines[index] == SEPARATOR]
    if not positions:
        return [], source

    offsets = _line_offsets(lines)
    units: list[str] = []
    previous_close: int | None = None
    pair_count = len(positions) // 2
    if pair_count == 0:
        first_open = positions[0]
        head = "\n".join(lines[:first_open]).strip()
        if head:
            _warn_dropped(_MISSING_OPEN, head)
        return [], source[origin[offsets[first_open]] :]

    head = "\n".join(lines[: positions[0]]).strip()
    if head:
        _warn_dropped(_MISSING_OPEN, head)
    for pair in range(pair_count):
        start = positions[pair * 2]
        end = positions[pair * 2 + 1]
        if previous_close is not None:
            stray = "\n".join(lines[previous_close + 1 : start]).strip()
            if stray:
                _warn_dropped(_MISSING_OPEN, stray)
        body = "\n".join(lines[start + 1 : end]).strip()
        previous_close = end
        if not body:
            continue
        validate_body_length(body, max_body_chars=max_body_chars)
        units.append(body)

    if len(positions) % 2 == 1:
        next_open = positions[-1]
        if previous_close is not None:
            stray = "\n".join(lines[previous_close + 1 : next_open]).strip()
            if stray:
                _warn_dropped(_MISSING_OPEN, stray)
        return units, source[origin[offsets[next_open]] :]

    assert previous_close is not None
    after_close = offsets[previous_close] + len(lines[previous_close])
    if previous_close + 1 < len(lines):
        after_close += 1
    return units, source[origin[after_close] :]


def has_flushable_tail(text: str) -> bool:
    """判断缓冲末尾是否存在“缺尾换行但已配平闭合”的 ``§`` 行（无副作用）。"""
    raw = normalize_section_text(text)
    if not raw or raw.endswith("\n"):
        return False
    lines = raw.split("\n")
    if lines[-1] != SEPARATOR:
        return False
    prior_marks = sum(1 for line in lines[:-1] if line == SEPARATOR)
    return prior_marks % 2 == 1


class SectionStreamSplitter:
    """全适配器共用的单一流式 ``§`` 切分器。

    行为以历史 Runs 实时投递为基准：
    - 文本帧到达时增量切出所有已闭合信封并立即通知 ``on_unit``；
    - 工具调用边界或短空闲停顿触发 ``flush_tail``，立即刷出无尾换行的完整闭合信封；
    - 终态 ``finalize`` 补发剩余闭合信封；任何超限错误立即记录并在终态 fail-closed 抛出。
    """

    def __init__(
        self,
        on_unit: Callable[[dict], None] | None,
        *,
        max_body_chars: int = MAX_BODY_CHARS,
    ) -> None:
        self._on_unit = on_unit
        self._max_body_chars = max_body_chars
        self.pending: str = ""
        self.error: TextUnitsError | None = None
        self.emitted: list[str] = []
        self.tail_flushed: bool = False
        self._canonical_parts: list[str] = []

    @property
    def canonical_text(self) -> str:
        return "".join(self._canonical_parts)

    def has_flushable_tail(self) -> bool:
        return self.error is None and has_flushable_tail(self.pending)

    def _emit(self, units: list[str]) -> list[str]:
        if not units:
            return []
        for body in units:
            self.emitted.append(body)
            if self._on_unit is not None:
                self._on_unit({"body": body, "kind": TEXT_UNIT_KIND, "should_reply": True})
        return units

    def _ensure_canonical_newline(self) -> None:
        if self._canonical_parts and not self._canonical_parts[-1].endswith("\n"):
            self._canonical_parts.append("\n")

    def feed(self, text: str) -> list[str]:
        if not text or self.error is not None:
            return []
        self._canonical_parts.append(text)
        try:
            units, self.pending = take_closed_units(
                self.pending + text, max_body_chars=self._max_body_chars
            )
        except TextUnitsError as exc:
            self.error = exc
            return []
        return self._emit(units)

    def flush_tail(self) -> list[str]:
        if not self.pending or self.error is not None:
            return []
        try:
            units, self.pending = take_closed_units(
                self.pending, max_body_chars=self._max_body_chars, flush_tail=True
            )
        except TextUnitsError as exc:
            self.error = exc
            return []
        if units:
            self._ensure_canonical_newline()
            self.tail_flushed = True
        return self._emit(units)

    def reset_segment(self) -> list[str]:
        """跨消息／steer 轮边界：结算当前残余段并开启新段，不让相邻 ``§`` 粘连。"""
        if self.error is not None:
            return []
        units: list[str] = []
        if self.pending:
            try:
                units = split_text_units(self.pending, max_body_chars=self._max_body_chars)
            except TextUnitsError as exc:
                self.error = exc
                self.pending = ""
                return []
            self.pending = ""
        self._ensure_canonical_newline()
        self.tail_flushed = True
        return self._emit(units)

    def finalize(self) -> list[str]:
        if self.error is not None:
            raise self.error
        if not self.pending:
            return []
        remaining = self.pending
        self.pending = ""
        units = split_text_units(remaining, max_body_chars=self._max_body_chars)
        return self._emit(units)
