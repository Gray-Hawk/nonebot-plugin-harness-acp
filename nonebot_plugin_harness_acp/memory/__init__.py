"""长期记忆模块出口。

``store`` 会拉入 NoneBot 运行时，索引／嵌入／召回则只依赖各自的轻量库，
因此这里只做必要导出：数据类型立即加载，权威库按需加载（PEP 562）。
"""

from __future__ import annotations

from .models import (
    AddResult,
    Cursor,
    EnqueueResult,
    Fact,
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    FactVisibility,
    Job,
    JobKind,
    JobStatus,
    MemoryStoreError,
    SearchHit,
    Stats,
    SummaryIngestResult,
    SummaryPage,
    SummaryRecord,
    SummaryStatus,
    coerce_visibility,
    normalize_text,
    sha256_raw_text,
    sha256_text,
)

__all__ = [
    "AddResult",
    "Cursor",
    "EnqueueResult",
    "Fact",
    "FactDraft",
    "FactKind",
    "FactSource",
    "FactStatus",
    "FactVisibility",
    "Job",
    "JobKind",
    "JobStatus",
    "MemoryStore",
    "MemoryStoreError",
    "SearchHit",
    "Stats",
    "SummaryIngestResult",
    "SummaryPage",
    "SummaryRecord",
    "SummaryStatus",
    "coerce_visibility",
    "normalize_text",
    "sha256_raw_text",
    "sha256_text",
]

_LAZY = {"MemoryStore"}


def __getattr__(name: str):
    if name in _LAZY:
        from .store import MemoryStore  # noqa: PLC0415 - 避免无 NoneBot 环境导入

        return MemoryStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
