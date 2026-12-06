"""内联媒体 data URL 的摘取／回填（分节符正文解析与长度计量共用）。

长 data URL 会撑爆行长上限与分节计量，所以在解析／计量前先换成
⟦acp-media-N⟧ 占位，处理完再原样接回。这里只有这两个纯函数，
不引入新的媒体系统。
"""

from __future__ import annotations

import re

_DATA_URL_DETACH_RE = re.compile(r"data:[\w.+-]+/[\w.+-]+;base64,[A-Za-z0-9+/=]{256,}")
_DETACH_TOKEN_RE = re.compile(r"⟦acp-media-(\d+)⟧")


def _detach_data_urls(text: str) -> tuple[str, list[str]]:
    """把长 data URL 替换成 ⟦acp-media-N⟧,返回 (缩短后的文本, 原始 URL 列表)。"""
    urls: list[str] = []

    def _repl(match: re.Match) -> str:
        urls.append(match.group(0))
        return f"⟦acp-media-{len(urls) - 1}⟧"

    return _DATA_URL_DETACH_RE.sub(_repl, text), urls
