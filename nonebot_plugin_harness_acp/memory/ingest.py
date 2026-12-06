"""摘要回采：幂等入库、游标、结构过滤（dry-run）与持久任务。

设计要点（design §5.1–§5.2）：

* 摘要按 ``session_id + summary_row_id`` 幂等：重复通知不改正文、不重置任务进度、
  不倒退游标；同来源正文被重写才替换正文并重新登记抽取任务；
* 结构过滤是**确定性、逐行**的保守规则，绝不拿一条大正则删真实内容。被删的只有
  已知协议包装、通知区、工具日志行、无意义进度话与完全重复的行；
* 过滤只决定送给抽取器的文本，入库的摘要原文与 A 出口逐字一致（正文哈希因此稳定）；
* 任务与重试沿用权威库 ``write_jobs``（唯一事件键、指数退避、次数上限），本模块
  不另造任务表。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Any, Awaitable, Callable, Mapping, Protocol

from .models import JobKind, JobStatus

__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "FilterResult",
    "IngestError",
    "IngestOutcome",
    "IngestReport",
    "MemoryIngestor",
    "SummaryPage",
    "SummaryPageItem",
    "SummarySource",
    "filter_dry_run",
    "structural_filter",
]

DEFAULT_PAGE_LIMIT = 20
MAX_PAGES_PER_PULL = 50

# 通知区/包装标记：只认逐字标记行，不做“所有尖括号内容”这种会误伤正文的规则。
_NOTICE_BEGIN = "<系统通知区域起始>"
_NOTICE_END = "<系统通知区域结束>"
_WRAPPER_LINES = frozenset(
    {
        _NOTICE_BEGIN,
        _NOTICE_END,
        "<recent_messages>",
        "</recent_messages>",
        "<当前消息>",
        "</当前消息>",
    }
)
_TOOL_LOG_PREFIXES = (
    "[tool]",
    "[tool_call]",
    "[tool_result]",
    "[工具]",
    "[工具调用]",
    "[工具结果]",
    "工具调用:",
    "工具调用：",
    "调用工具:",
    "调用工具：",
)
# 无意义进度话：只认整行逐字等于这些短语（含常见标点），带任何实义的句子都不删。
_FILLER_LINES = frozenset(
    {
        "好的",
        "好的。",
        "收到",
        "收到。",
        "稍等",
        "稍等。",
        "正在处理",
        "正在处理。",
        "处理中",
        "处理中。",
        "已处理",
        "已处理。",
        "明白了",
        "明白了。",
        "ok",
        "OK",
    }
)
_DUPLICATE_MIN_CHARS = 12

_SPACE_RE = re.compile(r"\s+")


class IngestError(RuntimeError):
    """回采失败：错误码只含机器可读标签，不含摘要正文。"""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SummaryPageItem:
    """网关只读出口交付的一条摘要。``timestamp`` 原样透传消息行时间。"""

    row_id: int
    session_id: str
    content: str
    timestamp: float | None = None
    content_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "row_id", int(self.row_id))
        object.__setattr__(self, "session_id", str(self.session_id or ""))
        object.__setattr__(self, "content", "" if self.content is None else str(self.content))


@dataclass(frozen=True)
class SummaryPage:
    items: tuple[SummaryPageItem, ...] = ()
    has_more: bool = False
    next_after_id: int = 0


class SummarySource(Protocol):
    """摘要来源：网关只读出口的客户端形态（有界分页）。"""

    async def fetch(self, *, session_key: str, after_id: int, limit: int) -> SummaryPage:
        ...  # pragma: no cover - 协议


@dataclass(frozen=True)
class FilterResult:
    """结构过滤结果。``reasons`` 是各原因的删除行数（不含正文）。"""

    text: str
    kept_lines: int
    removed_lines: int
    removed_chars: int
    reasons: Mapping[str, int] = field(default_factory=dict)


def _line_reason(line: str, *, in_notice: bool) -> str | None:
    stripped = line.strip()
    if in_notice:
        return "notice_block"
    if not stripped:
        return None
    if stripped in _WRAPPER_LINES:
        return "protocol_wrapper"
    lowered = stripped.lower()
    for prefix in _TOOL_LOG_PREFIXES:
        if lowered.startswith(prefix.lower()):
            return "tool_log"
    if stripped in _FILLER_LINES:
        return "progress_chatter"
    return None


def structural_filter(content: str) -> FilterResult:
    """逐行保守过滤；保留未知行与含实义的行，绝不删除行内片段。"""
    body = "" if content is None else str(content)
    reasons: dict[str, int] = {}
    kept: list[str] = []
    kept_lines = 0
    removed_lines = 0
    removed_chars = 0
    seen: set[str] = set()
    in_notice = False

    for raw_line in body.splitlines(keepends=True):
        stripped = raw_line.strip()
        if in_notice:
            reason = "notice_block"
            if stripped == _NOTICE_END:
                in_notice = False
        elif stripped == _NOTICE_BEGIN:
            reason = "notice_block"
            in_notice = True
        else:
            reason = _line_reason(raw_line, in_notice=False)
        if reason is None and stripped:
            key = _SPACE_RE.sub(" ", stripped)
            if len(key) >= _DUPLICATE_MIN_CHARS and key in seen:
                reason = "duplicate_line"
            else:
                seen.add(key)
        if reason is None:
            kept.append(raw_line)
            if stripped:
                kept_lines += 1
            continue
        removed_lines += 1
        removed_chars += len(raw_line)
        reasons[reason] = reasons.get(reason, 0) + 1

    text = "".join(kept)
    # 只裁首尾空白行，行内与行间内容保持原样（过滤后文本不参与入库正文哈希判定）。
    text = text.strip("\n")
    return FilterResult(
        text=text,
        kept_lines=kept_lines,
        removed_lines=removed_lines,
        removed_chars=removed_chars,
        reasons=dict(reasons),
    )


def filter_dry_run(content: str) -> dict[str, Any]:
    """过滤预演：只出计数报告，不回正文，不写任何状态。"""
    body = "" if content is None else str(content)
    result = structural_filter(body)
    return {
        "original_chars": len(body),
        "kept_chars": len(result.text),
        "removed_chars": result.removed_chars,
        "kept_lines": result.kept_lines,
        "removed_lines": result.removed_lines,
        "by_reason": dict(result.reasons),
        "changed": result.removed_lines > 0,
    }


@dataclass(frozen=True)
class IngestOutcome:
    row_id: int
    created: bool
    rewritten: bool
    job_created: bool
    kept_chars: int
    removed_lines: int


@dataclass(frozen=True)
class IngestReport:
    session_id: str
    pages: int = 0
    pulled: int = 0
    created: int = 0
    duplicates: int = 0
    rewritten: int = 0
    job_created: int = 0
    after_id: int = 0
    outcomes: tuple[IngestOutcome, ...] = ()
    errors: tuple[str, ...] = ()


class MemoryIngestor:
    """把一个逻辑会话的摘要增量回采进权威库。"""

    def __init__(
        self,
        store: Any,
        *,
        session_id: str,
        logical_scope: str,
        source: SummarySource,
        page_limit: int = DEFAULT_PAGE_LIMIT,
        max_pages: int = MAX_PAGES_PER_PULL,
        writer: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        session = str(session_id or "").strip()
        scope = str(logical_scope or "").strip()
        if not session:
            raise ValueError("session_id is required")
        if not scope:
            raise ValueError("logical_scope is required")
        self._store = store
        self.session_id = session
        self.logical_scope = scope
        self._source = source
        self._page_limit = max(1, int(page_limit))
        self._max_pages = max(1, int(max_pages))
        self._writer = writer

    def _cursor_after(self) -> int:
        cursor = self._store.get_cursor(self.session_id)
        if cursor is not None and cursor.logical_scope != self.logical_scope:
            raise IngestError('scope_mismatch')
        return 0 if cursor is None else int(cursor.last_row_id)

    def _validate_page(self, page: SummaryPage, after: int) -> None:
        if (not isinstance(page, SummaryPage) or len(page.items) > self._page_limit
                or type(page.has_more) is not bool or type(page.next_after_id) is not int):
            raise IngestError('invalid_page')
        previous = after
        for item in page.items:
            if (not isinstance(item, SummaryPageItem) or not previous < item.row_id < 2**63
                    or not item.session_id or not isinstance(item.content, str)
                    or (item.timestamp is not None and not isfinite(item.timestamp))):
                raise IngestError('invalid_page_item')
            if item.content_sha256 is not None and sha256(item.content.encode()).hexdigest() != item.content_sha256:
                raise IngestError('invalid_content_hash')
            previous = item.row_id
        if previous != page.next_after_id or (page.has_more and not page.items):
            raise IngestError('invalid_page_cursor')

    async def _ingest_item(self, item: SummaryPageItem) -> IngestOutcome:
        content = str(item.content or "")
        filtered = structural_filter(content)
        call = (
            self.session_id,
            int(item.row_id),
        )
        kwargs = dict(
            logical_scope=self.logical_scope,
            content=content,
            compacted_at=item.timestamp,
        )
        if self._writer is not None:
            # 服务门面：入库也走同一写队列，避免摘要工作器成为第二写者。
            result = await self._writer(self._store.record_summary, *call, **kwargs)
        else:
            result = self._store.record_summary(*call, **kwargs)
        return IngestOutcome(
            row_id=int(item.row_id),
            created=bool(result.created),
            rewritten=bool(result.rewritten),
            job_created=bool(result.job_created),
            kept_chars=len(filtered.text),
            removed_lines=filtered.removed_lines,
        )

    def recover(self) -> int:
        """重启恢复：给没有存活抽取任务的未完成摘要补登记任务。

        权威库构造时已把 ``running`` 恢复成 ``pending``（B 段语义），这里只补
        “任务已 dead／缺失”的缺口：事件键带尝试次数后缀，重复调用幂等，
        不会重置已消耗的尝试次数，也不会推进游标。
        """
        live = {JobStatus.PENDING, JobStatus.RUNNING, JobStatus.DONE}
        jobs_by_target: dict[str, list[Any]] = {}
        for job in self._store.list_jobs(kind=JobKind.EXTRACT):
            jobs_by_target.setdefault(job.target_id, []).append(job)
        recovered = 0
        for summary in self._store.pending_summaries(limit=500):
            target = f"{summary.session_id}#{summary.summary_row_id}"
            if any(job.status in live for job in jobs_by_target.get(target, ())):
                continue
            result = self._store.enqueue_job(
                JobKind.EXTRACT,
                target,
                event_key=(
                    f"extract:{target}:{summary.content_sha256}:resume{summary.attempts}"
                ),
            )
            if result.created:
                recovered += 1
                jobs_by_target.setdefault(target, []).append(result.job)
        return recovered

    async def pull(self, *, since_row_id: int | None = None) -> IngestReport:
        """有界增量：默认从持久游标起分页直到追上或到页数上限。

        ``since_row_id`` 只用于显式补偿（重放某段已交付范围）；权威去重仍由
        ``record_summary`` 的唯一键与正文哈希决定，重放不会重复入库或重置任务。
        """
        durable_after = self._cursor_after()
        after = durable_after if since_row_id is None else max(0, int(since_row_id))
        pages = 0
        pulled = 0
        created = 0
        duplicates = 0
        rewritten = 0
        job_created = 0
        outcomes: list[IngestOutcome] = []
        errors: list[str] = []

        while pages < self._max_pages:
            try:
                page = await self._source.fetch(
                    session_key=self.session_id, after_id=after, limit=self._page_limit
                )
            except IngestError:
                raise
            except Exception as exc:  # noqa: BLE001 - 传输失败统一收敛成错误码
                errors.append(f"source_failed:{type(exc).__name__}")
                break
            self._validate_page(page, after)
            pages += 1
            for item in page.items:
                outcome = await self._ingest_item(item)
                outcomes.append(outcome)
                pulled += 1
                created += 1 if outcome.created else 0
                rewritten += 1 if outcome.rewritten else 0
                job_created += 1 if outcome.job_created else 0
                duplicates += 0 if (outcome.created or outcome.rewritten) else 1
            advanced = int(page.next_after_id or 0)
            if advanced <= after:
                # 空页或游标未前进：结束本轮，绝不让游标自己前进。
                break
            after = advanced
            if not page.has_more:
                break

        return IngestReport(
            session_id=self.session_id,
            pages=pages,
            pulled=pulled,
            created=created,
            duplicates=duplicates,
            rewritten=rewritten,
            job_created=job_created,
            after_id=after,
            outcomes=tuple(outcomes),
            errors=tuple(errors),
        )
