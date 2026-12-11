"""长期记忆的数据类型与不变量。

SQLite 是事实、来源、状态与任务游标的权威库；本模块只定义稳定的值对象，
不做 IO。所有正文都按规范化文本参与哈希，避免空白差异制造伪新事实。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Sequence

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

SCHEMA_VERSION = 1

_SPACE_RE = re.compile(r"\s+")

# 状态原因：只做为机器可读标签，绝不携带正文。
REASON_NO_SOURCES = "no_sources"
REASON_SOURCE_INCOMPLETE = "source_incomplete"
REASON_SOURCE_SCOPE = "source_scope_mismatch"


class MemoryStoreError(RuntimeError):
    """权威库拒绝该操作（状态非法、来源缺失、跨 scope 等）。"""


class FactStatus(str, Enum):
    ACTIVE = "active"
    QUARANTINED = "quarantined"
    RETRACTED = "retracted"


class FactKind(str, Enum):
    PERSON = "person"
    PREFERENCE = "preference"
    GROUP_EVENT = "group_event"
    DECISION = "decision"
    QUOTE = "quote"


class FactVisibility(str, Enum):
    """隐私分级：缺省 ``private``，只有显式标为 ``shareable`` 才允许跨域召回。

    ``shareable`` 只表示“这条事实本身没有隐私风险”，并不自动授权跨域：
    跨域召回还必须同时满足主人本人发言与开关打开。
    """

    PRIVATE = "private"
    SHAREABLE = "shareable"


def coerce_visibility(value: Any) -> str:
    """把任意输入收敛成稳定枚举值；非法值一律回退 ``private``（保守优先）。"""
    if isinstance(value, FactVisibility):
        return value.value
    try:
        return FactVisibility(str(value)).value
    except ValueError:
        return FactVisibility.PRIVATE.value


class SummaryStatus(str, Enum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class JobKind(str, Enum):
    EXTRACT = "extract"
    EMBED = "embed"
    DELETE = "delete"
    REBUILD = "rebuild"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    DEAD = "dead"


def normalize_text(text: Any) -> str:
    """折叠空白并去首尾空格。中文不插入空格，只压缩已有空白。"""
    return _SPACE_RE.sub(" ", str(text or "")).strip()


def sha256_text(text: Any) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def sha256_raw_text(content: Any) -> str:
    """按交出去的原文哈希（不折叠空白）。

    摘要重写识别必须与 A 出口一致：A 对客户端拿到的文本逐字节取 SHA-256，
    所以这里既不能折叠空白，也要容忍孤立代理字符。
    """
    body = content if isinstance(content, str) else str(content)
    return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()


def _coerce_kind(kind: Any) -> FactKind:
    if isinstance(kind, FactKind):
        return kind
    try:
        return FactKind(str(kind))
    except ValueError as exc:
        raise ValueError(f"unknown fact kind: {kind!r}") from exc


def _coerce_status(status: Any) -> FactStatus:
    if isinstance(status, FactStatus):
        return status
    try:
        return FactStatus(str(status))
    except ValueError as exc:
        raise ValueError(f"unknown fact status: {status!r}") from exc


def _coerce_timestamp(value: Any, name: str, *, end_of_day: bool = False) -> float | None:
    """把有效期统一成 UTC epoch 秒。

    存储层只有一个时间表示，比较才不会出现“ISO 字符串比数字”的静默错配。
    只给日期时：``valid_from`` 取当天 00:00:00，``valid_to`` 取当天 23:59:59.999999
    （含当天整天）。
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a timestamp")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO timestamp") from exc
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        else:
            moment = moment.astimezone(timezone.utc)
        if date_only:
            if end_of_day:
                moment = moment.replace(hour=23, minute=59, second=59, microsecond=999999)
            else:
                moment = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        return moment.timestamp()
    raise ValueError(f"{name} must be a timestamp")


@dataclass(frozen=True)
class FactSource:
    """一条可追溯来源。``message_id`` 是 NB 的 m:id。"""

    message_id: str
    scope: str
    session_id: str | None = None
    source_ts: Any = None
    speaker_id: str | None = None
    quoted_text: str | None = None
    source_kind: str = "message"

    def __post_init__(self) -> None:
        object.__setattr__(self, "message_id", str(self.message_id or "").strip())
        object.__setattr__(self, "scope", str(self.scope or "").strip())
        object.__setattr__(self, "source_kind", str(self.source_kind or "message").strip())


@dataclass(frozen=True)
class FactDraft:
    """待写入的一条原子事实。构造即校验，非法输入不进库。"""

    scope: str
    kind: Any
    text: str
    subject_id: str | None = None
    confidence: float = 0.0
    sources: Sequence[FactSource] = ()
    valid_from: Any = None
    valid_to: Any = None
    visibility: Any = FactVisibility.PRIVATE
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        scope = str(self.scope or "").strip()
        if not scope:
            raise ValueError("scope is required")
        text = normalize_text(self.text)
        if not text:
            raise ValueError("text is required")
        try:
            confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence must be a number") from exc
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        sources = tuple(self.sources or ())
        normalized: list[FactSource] = []
        for source in sources:
            if isinstance(source, FactSource):
                normalized.append(source)
            elif isinstance(source, Mapping):
                normalized.append(FactSource(**source))
            else:
                raise ValueError("sources must be FactSource or mapping")
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "sources", tuple(normalized))
        object.__setattr__(self, "subject_id", None if self.subject_id is None else str(self.subject_id))
        object.__setattr__(self, "valid_from", _coerce_timestamp(self.valid_from, "valid_from"))
        object.__setattr__(
            self, "valid_to", _coerce_timestamp(self.valid_to, "valid_to", end_of_day=True)
        )
        object.__setattr__(self, "visibility", coerce_visibility(self.visibility))
        object.__setattr__(self, "schema_version", int(self.schema_version))

    @property
    def content_sha256(self) -> str:
        return sha256_text(self.text)


@dataclass(frozen=True)
class Fact:
    fact_id: str
    scope: str
    kind: FactKind
    text: str
    subject_id: str | None
    confidence: float
    status: FactStatus
    status_reason: str | None
    valid_from: Any
    valid_to: Any
    superseded_by: str | None
    replaces_fact_id: str | None
    revision: int
    content_sha256: str
    created_at: float
    updated_at: float
    indexed_at: float | None
    schema_version: int = SCHEMA_VERSION
    embedding_fingerprint: str | None = None
    visibility: str = "private"
    last_recalled_at: float | None = None
    recall_count: int = 0


@dataclass(frozen=True)
class AddResult:
    """写入结果。

    ``capacity_blocked`` 为真表示**没有**创建新事实，而且不是去重合并：活跃事实数
    已达容量硬上限，权威库按设计拒绝这次新增（``fact`` 因此为 ``None``）。
    """

    created: bool
    fact: Fact | None = None
    merged_sources: tuple[str, ...] = ()
    capacity_blocked: bool = False


@dataclass(frozen=True)
class SummaryRecord:
    session_id: str
    summary_row_id: int
    logical_scope: str
    content: str
    content_sha256: str
    compacted_at: float | None
    captured_at: float
    extract_status: SummaryStatus
    attempts: int = 0
    last_error_code: str | None = None


@dataclass(frozen=True)
class SummaryIngestResult:
    created: bool
    rewritten: bool
    job_created: bool
    summary: SummaryRecord
    job: "Job | None" = None


@dataclass(frozen=True)
class SummaryPage:
    items: tuple[SummaryRecord, ...]
    has_more: bool
    next_row_id: int | None


@dataclass(frozen=True)
class Cursor:
    session_id: str
    logical_scope: str
    last_row_id: int
    updated_at: float


@dataclass(frozen=True)
class Job:
    job_id: str
    event_key: str
    kind: JobKind
    target_id: str
    status: JobStatus
    attempts: int
    next_attempt_at: float | None
    last_error_code: str | None
    payload: Mapping[str, Any] | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class EnqueueResult:
    created: bool
    job: Job


@dataclass(frozen=True)
class SearchHit:
    """FTS 命中的权威回读结果。

    ``score`` 是该命中在本查询里的真实相关性（归一化 bm25，1.0 = 本次查询最佳）；
    召回层用它做强度门，排序仍由 RRF 决定。ID 顺序绝不能冒充相关性。
    """

    fact_id: str
    scope: str
    subject_id: str | None
    kind: FactKind | str
    text: str
    status: FactStatus | str
    valid_from: Any
    valid_to: Any
    superseded_by: str | None
    revision: int
    indexed_at: float | None
    embedding_fingerprint: str | None
    score: float = 0.0
    visibility: str = "private"


@dataclass(frozen=True)
class Stats:
    active: int = 0
    quarantined: int = 0
    retracted: int = 0
    indexed: int = 0
    pending_jobs: int = 0
    summaries: int = 0
    cursors: int = 0
