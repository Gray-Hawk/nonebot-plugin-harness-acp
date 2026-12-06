"""共享查询构造：线上 FTS（``memory/store.py``）与评测 FTS（``memory/evaluation.py``）。

只依赖标准库，可由文件路径单独加载。两个入口必须走同一条路径，否则线上召回和
评测基线测的不是同一件事（否则线上把无空格中文整句当短语 MATCH、评测按 3 字片段 OR 展开时，两者召回口径将严重偏离）。

构造规则：

1. 只按空白切段，段内标点保留（trigram 索引把标点也算进三元组，``1.21.1`` 才能
   整段命中）；段的头尾标点会剥掉，避免问号／引号污染词项。
2. 含中文的段按**连续 3 字片段**展开（去重、保序）；纯 ASCII 段整段作为一个词项
   （英文词与型号不做三元组切分）。
3. 2 字短段（如 ``MC``）交给 LIKE 回退（trigram 不支持 <3 字 MATCH），单字词项丢弃以避免过宽匹配。
4. 词项数超过上限时按均匀间隔抽样，句首与句尾词项必须保留。
5. 覆盖率用"去标点小写文本的字符二元组"，中文不需要分词；与评测 runner 同一口径。
"""

from __future__ import annotations

import re
from typing import Sequence

__all__ = [
    "FTS_MAX_TERMS",
    "FTS_MIN_TERM",
    "coverage",
    "fts_match_expression",
    "fts_terms",
    "normalize_for_coverage",
    "query_segments",
]

#: trigram 分词器的最短可 MATCH 长度。
FTS_MIN_TERM = 3
#: 一条查询最多带多少个词项进 MATCH；超过按均匀间隔抽样，避免长问句只搜句首。
FTS_MAX_TERMS = 32

_SPACE_RE = re.compile(r"\s+")
#: 覆盖率口径：空白与中英文标点一律去掉，只留字母数字与汉字。
_PUNCT_RE = re.compile(
    r"[\s\u3000，。！？、；：,.!?;:'\"“”‘’（）()《》〈〉\[\]【】—…·~`]+"
)
#: 只剥句读／引号／括号这类"语气标点"；``%`` ``_`` ``-`` ``+`` ``#`` 和点号属于
#: 检索内容（"5%"、"TUF-B650M"、"1.21.1"），不能在边界上被删掉。
_TRIM_CHARS = set("，。！？、；：,!?;:'\"“”‘’（）()《》〈〉[]【】—…·~`\u3000 ")



def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF  # 扩展 A
        or 0x4E00 <= code <= 0x9FFF  # 基本区
        or 0xF900 <= code <= 0xFAFF  # 兼容汉字
        or 0x3040 <= code <= 0x30FF  # 日文假名
        or 0xAC00 <= code <= 0xD7AF  # 韩文
    )


def _indexable(ch: str) -> bool:
    """word 字符：字母数字或东亚文字；标点不算。"""
    return ch.isalnum() or _is_cjk(ch)


def query_segments(text: str) -> tuple[str, ...]:
    """按空白切段（不做分词），空段丢弃。"""
    return tuple(part for part in _SPACE_RE.split(str(text or "").strip()) if part)


def _trim(segment: str) -> str:
    """剥掉段首段尾的句读标点；段内标点与 ``%``／点号等检索内容保留。"""
    start = 0
    end = len(segment)
    while start < end and segment[start] in _TRIM_CHARS:
        start += 1
    while end > start and segment[end - 1] in _TRIM_CHARS:
        end -= 1
    return segment[start:end]


def _has_cjk(text: str) -> bool:
    return any(_is_cjk(ch) for ch in text)


def _grams(segment: str) -> list[str]:
    """连续 3 字片段（保序去重）。"""
    grams: list[str] = []
    for index in range(max(0, len(segment) - FTS_MIN_TERM + 1)):
        gram = segment[index : index + FTS_MIN_TERM]
        if any(_indexable(ch) for ch in gram) and gram not in grams:
            grams.append(gram)
    return grams


def _evenly(terms: Sequence[str], limit: int) -> tuple[str, ...]:
    """均匀抽稀：保留句首、句尾，中间等间隔取。"""
    if limit <= 0:
        return ()
    if len(terms) <= limit:
        return tuple(terms)
    if limit == 1:
        return (terms[0],)
    step = (len(terms) - 1) / (limit - 1)
    picked: list[str] = []
    for index in range(limit):
        term = terms[int(round(index * step))]
        if term not in picked:
            picked.append(term)
    return tuple(picked)


def fts_terms(
    text: str, *, max_terms: int = FTS_MAX_TERMS
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """把查询构造成 ``(match_terms, like_terms)``。

    ``match_terms`` 交给 ``MATCH ?``（OR 连接，见 :func:`fts_match_expression`）；
    ``like_terms`` 是 <3 字的段，交给 LIKE 回退。
    """
    match: list[str] = []
    short: list[str] = []
    for raw in query_segments(text):
        segment = _trim(raw)
        # 单字（"吗"、"x"）没有检索信号：LIKE '%X%' 会把整个域变成候选并给满分。
        if len(segment) < 2:
            continue
        if len(segment) < FTS_MIN_TERM:
            if segment not in short:
                short.append(segment)
            continue
        if not _has_cjk(segment):
            if segment not in match:
                match.append(segment)
            continue
        for gram in _grams(segment):
            if gram not in match:
                match.append(gram)
    return _evenly(match, int(max_terms)), tuple(short)


def fts_match_expression(terms: Sequence[str]) -> str:
    """OR 连接带引号的词项；双引号按 FTS5 语法翻倍转义。"""
    quoted = ['"' + str(term).replace('"', '""') + '"' for term in terms if str(term)]
    return " OR ".join(quoted)


def normalize_for_coverage(text: str) -> str:
    """覆盖率口径的归一化：去标点、转小写、去空白。"""
    return _PUNCT_RE.sub("", str(text or "").lower())


def _bigrams(normalized: str) -> set[str]:
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[index : index + 2] for index in range(len(normalized) - 1)}


def coverage(query: str, text: str) -> float:
    """查询字符二元组在正文里的覆盖率（0..1）；空查询为 0。"""
    grams = _bigrams(normalize_for_coverage(query))
    if not grams:
        return 0.0
    body = normalize_for_coverage(text)
    return sum(1 for gram in grams if gram in body) / len(grams)
