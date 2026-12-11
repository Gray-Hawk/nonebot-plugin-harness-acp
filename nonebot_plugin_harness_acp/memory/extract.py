"""原子事实契约、来源校验与抽取流水线。

* 抽取器只产出 JSON 草案；本模块负责把草案变成可入库的 :class:`FactDraft`，
  并在这里完成字段枚举、置信度、时间、人物、m:id 与引用原文的校验；
* 校验不合格的事实**隔离**（quarantine）而不是静默丢弃：草案仍写入权威库，
  只是来源证据不足，自动召回会把它滤掉；
* 语义相似永远不触发覆盖。只有抽取器明确声明 ``relation.type == "supersede"``
  且目标事实同 scope／同人物／仍生效时，才走 ``revise_fact`` 生成新 revision；
  目标不成立时保留独立事实，等人工纠正；
* 抽取器是注入的异步接口（独立内部模型任务），读取链永不调用它。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Mapping, Protocol

from .ingest import structural_filter
from .models import (
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    SummaryRecord,
    SummaryStatus,
    normalize_text,
)

__all__ = [
    "DEFAULT_EXTRACT_TIMEOUT",
    "DEFAULT_MIN_CONFIDENCE",
    "ExtractInvalidReply",
    "ExtractTimeout",
    "ExtractUnavailable",
    "ExtractionContext",
    "ExtractionError",
    "ExtractionPipeline",
    "ExtractionPlan",
    "ExtractionReport",
    "Extractor",
    "FactPlan",
    "ModelFactExtractor",
    "QuarantinedFact",
    "RejectedFact",
    "SUPPORTED_KINDS",
    "build_extract_runner",
    "parse_extraction",
    "parse_model_reply",
]

SUPPORTED_KINDS = frozenset(kind.value for kind in FactKind)
DEFAULT_MIN_CONFIDENCE = 0.0
MAX_FACT_CHARS = 300
DEFAULT_EXTRACT_TIMEOUT = 45.0

_MESSAGE_REF_RE = re.compile(r"m:([0-9]+)(?:#[A-Za-z0-9_:.-]+)?")
_SUBJECT_RE = re.compile(r"^u:([0-9]+)$")
_SPACE_RE = re.compile(r"\s+")


class ExtractionError(RuntimeError):
    """抽取失败：错误码只含机器可读标签，不含摘要或事实正文。"""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ExtractUnavailable(ExtractionError):
    """抽取模型未就绪／未配置：任务应保留重试，而不是把摘要判死。"""

    def __init__(self, code: str = "extractor_unavailable") -> None:
        super().__init__(code)


class ExtractTimeout(ExtractionError):
    """抽取调用超过有界超时：可重试（不是把摘要判死）。"""

    def __init__(self, code: str = "extract_timeout") -> None:
        super().__init__(code)


class ExtractInvalidReply(ExtractionError):
    """模型回复不符合严格 JSON 契约（含空回复、包了代码围栏、多余顶层键）。"""

    def __init__(self, code: str = "invalid_json") -> None:
        super().__init__(code)


def normalize_message_ref(raw: Any) -> str:
    """把 ``m:123``／``123``／``m:123#f0`` 统一成消息级 ``m:123``。"""
    text = str(raw or "").strip()
    if not text:
        return ""
    match = _MESSAGE_REF_RE.fullmatch(text) or _MESSAGE_REF_RE.match(text)
    if match:
        return f"m:{match.group(1)}"
    if text.isdigit():
        return f"m:{text}"
    return ""


def _normalize_subject(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        return f"u:{text}"
    if _SUBJECT_RE.match(text):
        return text
    raise ValueError("invalid_subject")


def _collapse(text: Any) -> str:
    return _SPACE_RE.sub(" ", str(text or "")).strip()


@dataclass(frozen=True)
class ExtractionContext:
    """一次抽取的验证上下文。

    ``sources`` 是权威来源目录（m:id → 真实来源，带真实 scope）；``subjects`` 提供
    可归属人物集合，``None`` 表示调用方无法归属、不做人物存在性校验。
    """

    scope: str
    summary_text: str = ""
    sources: Mapping[str, FactSource] | None = None
    subjects: frozenset[str] | None = None

    def source_for(self, message_id: str) -> FactSource | None:
        if not self.sources:
            return None
        return self.sources.get(message_id)


@dataclass(frozen=True)
class RejectedFact:
    """整条拒绝的草案（字段非法，不产生任何写入）。"""

    index: int
    code: str


@dataclass(frozen=True)
class QuarantinedFact:
    """被隔离的事实：``reason`` 是抽取层的精确原因，``fact_id`` 是权威库行。"""

    index: int
    reason: str
    fact_id: str | None = None


@dataclass(frozen=True)
class FactPlan:
    """一条待写入草案。``quarantine_reason`` 非空只用于报告与日志。"""

    index: int
    draft: FactDraft
    relation: str = "add"
    target_fact_id: str | None = None
    quarantine_reason: str | None = None


@dataclass(frozen=True)
class ExtractionPlan:
    facts: tuple[FactPlan, ...] = ()
    rejected: tuple[RejectedFact, ...] = ()


def _extract_payload(payload: Any) -> list[Any]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError as exc:
            raise ExtractionError("invalid_json") from exc
    if not isinstance(payload, Mapping):
        raise ExtractionError("invalid_payload")
    facts = payload.get("facts")
    if facts is None:
        facts = []
    if not isinstance(facts, (list, tuple)):
        raise ExtractionError("invalid_payload")
    return list(facts)


def _relation(raw: Any) -> tuple[str, str | None]:
    if raw is None:
        return "add", None
    if not isinstance(raw, Mapping):
        raise ValueError("invalid_relation")
    kind = str(raw.get("type") or "").strip().lower()
    if kind in {"", "add", "new"}:
        return "add", None
    if kind != "supersede":
        raise ValueError("invalid_relation")
    target = str(raw.get("target_fact_id") or "").strip()
    if not target:
        raise ValueError("invalid_relation")
    return "supersede", target


def _quotes(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        return {"*": raw}
    if not isinstance(raw, Mapping):
        raise ValueError("invalid_quote")
    out: dict[str, str] = {}
    for key, value in raw.items():
        ref = normalize_message_ref(key) or str(key)
        out[ref] = str(value or "")
    return out


def _plan_one(index: int, raw: Any, context: ExtractionContext) -> FactPlan | RejectedFact:
    if not isinstance(raw, Mapping):
        return RejectedFact(index=index, code="invalid_fact")

    text = normalize_text(raw.get("text"))
    if not text:
        return RejectedFact(index=index, code="empty_text")
    if len(text) > MAX_FACT_CHARS:
        return RejectedFact(index=index, code="text_too_long")

    kind = str(raw.get("kind") or "").strip()
    if kind not in SUPPORTED_KINDS:
        return RejectedFact(index=index, code="invalid_kind")

    confidence_raw = raw.get("confidence", 0.0)
    if isinstance(confidence_raw, bool):
        return RejectedFact(index=index, code="invalid_confidence")
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        return RejectedFact(index=index, code="invalid_confidence")
    if not 0.0 <= confidence <= 1.0:
        return RejectedFact(index=index, code="invalid_confidence")

    try:
        subject_id = _normalize_subject(raw.get("subject_id"))
    except ValueError:
        return RejectedFact(index=index, code="invalid_subject")

    try:
        relation, target = _relation(raw.get("relation"))
    except ValueError:
        return RejectedFact(index=index, code="invalid_relation")

    raw_sources = raw.get("sources")
    if raw_sources is None:
        raw_sources = []
    if not isinstance(raw_sources, (list, tuple)):
        return RejectedFact(index=index, code="invalid_sources")
    refs: list[str] = []
    for item in raw_sources:
        ref = normalize_message_ref(item)
        if not ref:
            return RejectedFact(index=index, code="invalid_sources")
        if ref not in refs:
            refs.append(ref)

    try:
        quotes = _quotes(raw.get("quotes") if "quotes" in raw else raw.get("quote"))
    except ValueError:
        return RejectedFact(index=index, code="invalid_quote")

    # ---- 来源校验：证据不完整的事实隔离，绝不静默降级成 active ----
    quarantine: str | None = None
    resolved: list[FactSource] = []
    if not refs:
        quarantine = "no_sources"
    else:
        for ref in refs:
            source = context.source_for(ref)
            if source is None:
                quarantine = quarantine or "unknown_source"
                # 保留引用原样为证据，但 scope 用空值（对不上就必然隔离）。
                resolved.append(FactSource(message_id=ref, scope=""))
                continue
            if str(source.scope or "") != context.scope:
                quarantine = quarantine or "cross_scope_source"
            resolved.append(source)

    if quarantine is None and context.subjects is not None:
        if subject_id is not None and subject_id not in context.subjects:
            quarantine = "unknown_subject"

    if quarantine is None and quotes:
        haystack = _collapse(context.summary_text)
        for ref, quote in quotes.items():
            if not quote.strip():
                continue
            if _collapse(quote) not in haystack:
                quarantine = "quote_mismatch"
                break
            if ref != "*" and ref not in refs:
                quarantine = "quote_mismatch"
                break

    if quarantine is None and quotes:
        # 校验通过的引用原文挂到来源上：原始消息缓冲过期后仍可追溯。
        by_ref: dict[str, str] = {}
        for ref, quote in quotes.items():
            if not quote.strip():
                continue
            for message_id in (refs if ref == "*" else [ref]):
                by_ref[message_id] = quote.strip()
        if by_ref:
            resolved = [
                replace(source, quoted_text=by_ref.get(source.message_id) or source.quoted_text)
                for source in resolved
            ]

    # 隔离原因若无法由权威库的三种状态表达，就把草案的来源清空，让 store 判
    # “来源不完整／缺失”；引用缺失（unknown_source）保留证据，由 scope 不匹配隔离。
    sources = resolved
    if quarantine in {"no_sources", "unknown_subject", "quote_mismatch"}:
        sources = []

    try:
        draft = FactDraft(
            scope=context.scope,
            kind=kind,
            text=text,
            subject_id=subject_id,
            confidence=confidence,
            sources=tuple(sources),
            valid_from=raw.get("valid_from"),
            valid_to=raw.get("valid_to"),
            # 隐私分级：缺省/非法值一律 private（由 FactDraft 收敛），绝不因为
            # 模型乱写就放宽到可跨域。
            visibility=raw.get("visibility"),
        )
    except ValueError as exc:
        code = "invalid_time" if "timestamp" in str(exc) or "ISO" in str(exc) else "invalid_fact"
        return RejectedFact(index=index, code=code)

    return FactPlan(
        index=index,
        draft=draft,
        relation=relation,
        target_fact_id=target,
        quarantine_reason=quarantine,
    )


def parse_extraction(
    payload: Any,
    *,
    context: ExtractionContext,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> ExtractionPlan:
    """把抽取器 JSON 变成带校验的草案计划；字段非法的整条拒绝。"""
    raw_facts = _extract_payload(payload)
    facts: list[FactPlan] = []
    rejected: list[RejectedFact] = []
    for index, raw in enumerate(raw_facts):
        plan = _plan_one(index, raw, context)
        if isinstance(plan, RejectedFact):
            rejected.append(plan)
            continue
        if min_confidence > 0.0 and plan.draft.confidence < float(min_confidence):
            rejected.append(RejectedFact(index=index, code="low_confidence"))
            continue
        facts.append(plan)
    return ExtractionPlan(facts=tuple(facts), rejected=tuple(rejected))


class Extractor(Protocol):
    """抽取器接口：独立内部模型任务，输入清洗后摘要，输出 JSON 草案。"""

    async def extract(self, *, summary: str, scope: str) -> Any:
        ...  # pragma: no cover - 协议


#: 一次性内部任务的系统提示：与聊天会话无关，也不带任何会话身份。
EXTRACTION_SYSTEM_PROMPT = (
    "你是一次性内部记忆抽取任务。只输出一个 JSON 对象，不寒暄、不解释、"
    "不使用代码围栏、不输出 JSON 之外的任何字符。"
)


def parse_model_reply(raw: Any) -> dict[str, Any]:
    """严格 JSON 契约：模型回复必须就是 ``{"facts": [...]}``。

    不做模糊捞取（不剥代码围栏、不在散文里找第一个花括号）——抽取结果的形状
    直接决定入库内容，宁可把这一轮判成 ``invalid_json`` 交给任务重试。
    """
    if isinstance(raw, Mapping):
        payload: Any = dict(raw)
    else:
        text = str(raw or "").strip()
        if not text:
            raise ExtractInvalidReply("empty_reply")
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise ExtractInvalidReply("invalid_json") from exc
    if not isinstance(payload, Mapping):
        raise ExtractInvalidReply("invalid_payload")
    if set(payload) != {"facts"}:
        raise ExtractInvalidReply("invalid_payload")
    facts = payload.get("facts")
    if not isinstance(facts, (list, tuple)):
        raise ExtractInvalidReply("invalid_payload")
    return {"facts": list(facts)}


def build_extract_runner(
    *,
    model: str = "",
    timeout: float = DEFAULT_EXTRACT_TIMEOUT,
) -> Callable[[str], Awaitable[str]]:
    """Independent standard ACP session; never use the IM binding or HTTP model API.

    The queue executes on a fresh event loop per write. Build the connection
    inside the call so no socket/process belongs to the NB chat event loop.
    """
    from ..config import plugin_config
    from ..core.acp.internal_task import IndependentTaskUnsupported, run_text_task
    from ..core.acp.rpc import ACPError, ACPTimeout

    async def run(prompt: str) -> str:
        text = f"{EXTRACTION_SYSTEM_PROMPT}\n不使用任何工具。\n\n{prompt}"
        try:
            return await asyncio.wait_for(run_text_task(plugin_config, text, timeout, model=model), timeout)
        except (ACPTimeout, asyncio.TimeoutError) as exc:
            raise ExtractTimeout() from exc
        except IndependentTaskUnsupported as exc:
            logging.getLogger(__name__).warning('memory: independent extraction skipped: %s', exc)
            raise ExtractUnavailable(exc.code) from exc
        except (ACPError, OSError) as exc:
            raise ExtractUnavailable('extract_transport_error') from exc

    return run


_EXTRACTION_PROMPT = """你是记忆抽取器。只输出 JSON，不要解释。
把下面的会话摘要拆成原子事实，每条事实必须满足：
- "text"：一句独立可读的短事实（不超过 120 字），不含进度话与寒暄；
- "kind"：person / preference / group_event / decision / quote 之一；
- "subject_id"：人物事实写 "u:<QQ号>"，群级事实写 null；
- "confidence"：0 到 1 之间的小数；
- "sources"：这条事实依据的 m:id 列表，只能引用摘要里出现过的 m:id；
- "quotes"：可选，m:id → 该消息里支持这条事实的原文片段（必须逐字出现在摘要中）；
- "valid_from"/"valid_to"：可选，ISO 日期；
- "visibility"：可选，private / shareable 之一，缺省 private。判断标准：
  通用习惯、输入／操作习惯、沟通与工程原则这类没有隐私风险的个人事实可标 shareable，并同时写明该用户的 subject_id（"u:<QQ号>"）；
  私密关系、个人隐私、只在本群成立的梗与事件一律标 private，拿不准就 private；
- "relation"：新增写 {"type": "add"}；只有摘要明确说明“新事实替代旧事实”时才写
  {"type": "supersede", "target_fact_id": "<旧事实 ID>"}，否则一律 add。
输出形状：{"facts": [...]}。
"""


class ModelFactExtractor:
    """把注入的模型调用包成抽取器。

    ``runner`` 是独立内部任务（不得复用用户聊天会话）：接收完整提示词，返回模型
    原始文本。模型未配置／调用失败统一抛 :class:`ExtractUnavailable`，任务保留重试；
    回复不符合严格 JSON 契约抛 :class:`ExtractInvalidReply`（携带精确错误码）。
    """

    def __init__(
        self,
        runner: Callable[[str], Awaitable[Any]],
        *,
        prompt: str = _EXTRACTION_PROMPT,
    ) -> None:
        self._runner = runner
        self._prompt = prompt

    async def extract(self, *, summary: str, scope: str) -> Any:
        if not str(summary or "").strip():
            # 空摘要永不进模型：既省一次调用，也不让空白喂出假事实。
            raise ExtractionError("empty_summary")
        prompt = (
            f"{self._prompt}\n逻辑域：{scope}\n<m: 摘要开始>\n{summary}\n<m: 摘要结束>\n"
        )
        try:
            reply = await self._runner(prompt)
        except ExtractionError:
            raise
        except Exception as exc:  # noqa: BLE001 - 模型失败收敛成可重试错误码
            raise ExtractUnavailable("extractor_failed") from exc
        return parse_model_reply(reply)


@dataclass(frozen=True)
class ExtractionReport:
    session_id: str
    row_id: int
    kept_chars: int = 0
    created: int = 0
    duplicates: int = 0
    rewritten: int = 0
    superseded: int = 0
    capacity_rejected: int = 0
    facts_written: int = 0
    quarantined: tuple[QuarantinedFact, ...] = ()
    rejected: tuple[RejectedFact, ...] = ()
    conflict_candidates: tuple[str, ...] = ()
    error_code: str | None = None


class ExtractionPipeline:
    """摘要 → 结构过滤 → 抽取 → 校验 → 权威写入（含明确替代）。"""

    def __init__(
        self,
        store: Any,
        extractor: Extractor,
        *,
        filter_fn: Callable[[str], Any] = structural_filter,
        source_resolver: Callable | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        clock: Callable[[], float] = time.time,
        max_active: int | None = None,
    ) -> None:
        self._store = store
        self._extractor = extractor
        self._filter = filter_fn
        self._source_resolver = source_resolver
        self._min_confidence = float(min_confidence)
        self._clock = clock
        # 容量硬上限：None = 不限制（默认），由服务层按配置注入。
        self._max_active = max_active

    @staticmethod
    def _catalog(text: str, scope: str) -> dict[str, FactSource]:
        catalog: dict[str, FactSource] = {}
        for match in _MESSAGE_REF_RE.finditer(text):
            message_id = f"m:{match.group(1)}"
            catalog.setdefault(message_id, FactSource(message_id=message_id, scope=scope))
        return catalog

    def _write(self, plan: FactPlan) -> tuple[str, str | None]:
        """返回 (结果类型, fact_id)。结果类型：created/duplicate/revised/conflict/blocked。"""
        draft = plan.draft
        if plan.quarantine_reason is None and plan.relation == "supersede" and plan.target_fact_id:
            target = self._store.get_fact(plan.target_fact_id)
            if (
                target is not None
                and str(target.scope) == draft.scope
                and str(target.subject_id or "") == str(draft.subject_id or "")
                and target.status is FactStatus.ACTIVE
                and not target.superseded_by
            ):
                result = self._store.revise_fact(
                    target.fact_id,
                    text=draft.text,
                    sources=draft.sources,
                    subject_id=draft.subject_id,
                    kind=draft.kind,
                    confidence=draft.confidence,
                    valid_from=draft.valid_from,
                    valid_to=draft.valid_to,
                )
                return "revised", result.fact.fact_id
            # 目标不存在/跨域/已失效：保留独立事实，等人工纠正，绝不语义覆盖。
            added = self._store.add_fact(draft, max_active=self._max_active)
            return self._add_outcome(added)

        added = self._store.add_fact(draft, max_active=self._max_active)
        return self._add_outcome(added)

    @staticmethod
    def _add_outcome(added: Any) -> tuple[str, str | None]:
        """把权威库的写入结果翻译成抽取报告口径。

        容量硬上限拒写（``capacity_blocked``）必须与“重复／已存在”区分开，否则
        报告会把一次真实的丢弃说成幂等命中；这里既不重试也不伪装成功。
        """
        if getattr(added, "capacity_blocked", False):
            return "blocked", None
        fact = getattr(added, "fact", None)
        fact_id = None if fact is None else fact.fact_id
        return ("created" if added.created else "duplicate"), fact_id

    async def process(
        self,
        summary: SummaryRecord,
        *,
        sources: Mapping[str, FactSource] | None = None,
        subjects: frozenset[str] | None = None,
    ) -> ExtractionReport:
        """处理一条摘要；抽取失败把摘要标 failed 并上抛给任务层重试。"""
        filtered = self._filter(summary.content)
        text = filtered.text if hasattr(filtered, "text") else str(filtered or "")
        if not text.strip():
            self._store.mark_summary(
                summary.session_id,
                summary.summary_row_id,
                SummaryStatus.DONE,
                error_code="empty_after_filter",
                now=self._clock(),
            )
            return ExtractionReport(
                session_id=summary.session_id, row_id=summary.summary_row_id
            )

        try:
            payload = await self._extractor.extract(summary=text, scope=summary.logical_scope)
        except ExtractionError as exc:
            self._fail(summary, exc.code)
            raise
        except Exception as exc:  # noqa: BLE001 - 抽取器未知异常同样可重试
            self._fail(summary, f"extractor_error:{type(exc).__name__}")
            raise ExtractionError("extractor_error") from exc

        if sources is None:
            sources = self._catalog(text, summary.logical_scope)
            if self._source_resolver is not None:
                sources = self._source_resolver(sources, summary.logical_scope)
        catalog = dict(sources)
        context = ExtractionContext(
            scope=summary.logical_scope,
            summary_text=text,
            sources=catalog,
            subjects=subjects,
        )
        try:
            plan = parse_extraction(
                payload, context=context, min_confidence=self._min_confidence
            )
        except ExtractionError as exc:
            self._fail(summary, exc.code)
            raise

        created = duplicates = rewritten = superseded = capacity_rejected = 0
        quarantined: list[QuarantinedFact] = []
        conflict_candidates: list[str] = []
        for fact_plan in plan.facts:
            outcome, fact_id = self._write(fact_plan)
            if outcome == "created":
                created += 1
            elif outcome == "duplicate":
                duplicates += 1
            elif outcome == "revised":
                rewritten += 1
                superseded += 1
            elif outcome == "blocked":
                # 容量硬上限拒写：既不是重复也不是失败，单独计数交给运维看。
                capacity_rejected += 1
            if fact_plan.quarantine_reason:
                quarantined.append(
                    QuarantinedFact(
                        index=fact_plan.index,
                        reason=fact_plan.quarantine_reason,
                        fact_id=fact_id,
                    )
                )
            if (
                fact_plan.relation == "supersede"
                and outcome in {"created", "duplicate"}
                and fact_plan.target_fact_id
            ):
                conflict_candidates.append(fact_plan.target_fact_id)

        self._store.mark_summary(
            summary.session_id,
            summary.summary_row_id,
            SummaryStatus.DONE,
            now=self._clock(),
        )
        return ExtractionReport(
            session_id=summary.session_id,
            row_id=summary.summary_row_id,
            kept_chars=len(text),
            created=created,
            duplicates=duplicates,
            rewritten=rewritten,
            superseded=superseded,
            capacity_rejected=capacity_rejected,
            facts_written=len(plan.facts),
            quarantined=tuple(quarantined),
            rejected=plan.rejected,
            conflict_candidates=tuple(conflict_candidates),
        )

    def _fail(self, summary: SummaryRecord, code: str) -> None:
        self._store.mark_summary(
            summary.session_id,
            summary.summary_row_id,
            SummaryStatus.FAILED,
            error_code=code,
            increment_attempts=True,
            now=self._clock(),
        )
