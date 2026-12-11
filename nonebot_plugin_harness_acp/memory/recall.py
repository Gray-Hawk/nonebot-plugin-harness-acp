"""长期记忆召回：FTS＋向量 RRF 融合、硬过滤、空置门、预算与注入块。

本模块刻意只依赖标准库，可由文件路径单独加载（不拉入 nonebot／store／qdrant）。
调用方负责提供已回读的权威事实、FTS 命中与向量命中；这里只做排序、过滤与格式化。
任何异常都收敛成空结果，召回失败不得影响聊天。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "ABSOLUTE_RELEVANCE_FLOOR",
    "BLOCK_HEADER",
    "DEFAULT_POLICY",
    "DroppedFact",
    "FactRecord",
    "FtsHit",
    "RecallPolicy",
    "RecallResult",
    "RecalledFact",
    "SourceRecord",
    "VectorHit",
    "recall",
]

# 注入块表头：只说明用途，不含内部 ID、状态或任务信息。
BLOCK_HEADER = "【记忆参考】以下为既往记录，仅在相关时参考："

# RRF 只排序，不能单独当相关性门。向量相似度低于此绝对下限视为低置信，
# 除非 FTS 侧有足量且带真实词面覆盖的强命中。
ABSOLUTE_RELEVANCE_FLOOR = 0.35

_SPACE_RE = re.compile(r"\s+")

try:  # 包内正常导入
    from .query import coverage as _shared_coverage
except Exception:  # noqa: BLE001 - 按路径单独加载时没有可导入的父包
    import importlib.util as _importlib_util

    _QUERY_SPEC = _importlib_util.spec_from_file_location(
        "_memory_query", Path(__file__).resolve().with_name("query.py")
    )
    if _QUERY_SPEC is None or _QUERY_SPEC.loader is None:  # pragma: no cover
        raise
    _QUERY_MODULE = _importlib_util.module_from_spec(_QUERY_SPEC)
    _QUERY_SPEC.loader.exec_module(_QUERY_MODULE)
    _shared_coverage = _QUERY_MODULE.coverage



@dataclass(frozen=True)
class SourceRecord:
    """一条来源证据（NB m:id 与原文片段）。"""

    message_id: str = ""
    scope: str = ""
    source_ts: Any = None
    speaker_id: Any = None
    quoted_text: Any = None
    source_kind: str = "message"


@dataclass(frozen=True)
class FactRecord:
    """回读自权威库的一条事实（扁平字段，便于直接由 SQLite 行构造）。"""

    fact_id: str
    scope: str
    text: str
    subject_name: str = ""
    subject_id: str = ""
    sources: tuple[SourceRecord, ...] = ()
    kind: str = "person_fact"
    status: str = "active"
    visibility: str = "private"
    valid_from: Any = None
    valid_to: Any = None
    indexed_at: Any = None
    superseded_by: Any = None


@dataclass(frozen=True)
class VectorHit:
    """向量通道命中。``score`` 是 cosine 相似度（1.0 = 完全相同）。"""

    fact_id: str
    score: float
    scope: str | None = None

    @property
    def similarity(self) -> float:
        """兼容旧调用方：``similarity`` 就是 ``score``。"""
        return self.score


@dataclass(frozen=True)
class FtsHit:
    """FTS 通道命中。``score`` 是本查询内归一化的相关性（1.0 = 最佳）。"""

    fact_id: str
    score: float


@dataclass(frozen=True)
class RecallPolicy:
    """召回策略。阈值与预算先作为内部常量，评测后再开放配置。

    ``vector_floor=0.55`` 为当前固定基线阈值，调整需以独立评测集验证为据。
    """

    top_k: int = 5
    char_budget: int = 1200
    rrf_k: int = 60
    channel_depth: int = 20
    vector_floor: float = 0.55
    fts_strong_score: float = 0.5
    fts_lexical_strong: float = 0.3
    max_sources_per_fact: int = 2


DEFAULT_POLICY = RecallPolicy()


@dataclass(frozen=True)
class RecalledFact:
    """进入注入块的一条事实（已过全部过滤与门控）。"""

    fact_id: str
    text: str
    subject_name: str
    subject_id: str
    source_refs: tuple[str, ...]
    happened_at: str
    fused_score: float
    vector_similarity: float
    fts_score: float


@dataclass(frozen=True)
class DroppedFact:
    """被剔除的候选及原因（只含 ID 与原因，不含正文）。"""

    fact_id: str
    reason: str


@dataclass(frozen=True)
class RecallResult:
    """召回结果快照。空置时 facts 与 block 都为空。

    ``degraded`` 非空表示**只跑了部分通道**（目前只有“向量区不可用 → 只剩 FTS”）：
    字段默认空串，老调用方读 ``facts``／``block``／``reason`` 的契约不变；但降级结果
    不再与正常结果长得一样，调用方与运维都能看见“这次不是完整召回”。
    """

    facts: tuple[RecalledFact, ...] = ()
    block: str = ""
    reason: str = "ok"
    dropped: tuple[DroppedFact, ...] = ()
    candidate_count: int = 0
    degraded: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.facts


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _as_mapping_or_record(raw: Any) -> Any:
    if isinstance(raw, Mapping) or isinstance(raw, FactRecord):
        return raw
    raise TypeError("fact payload is neither mapping nor FactRecord")


def _field(raw: Any, name: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name, default)
    return getattr(raw, name, default)


def _hits_attr(hit: Any, name: str, default: Any = None) -> Any:
    if isinstance(hit, Mapping):
        return hit.get(name, default)
    return getattr(hit, name, default)


def _hit_score(hit: Any, *, legacy: str | None = None) -> float:
    """统一命中契约：两路都用 ``score``；只有旧式向量命中才回退 ``similarity``。

    向量索引（FactIndex）与 FTS 均返回 ``score``；仅对历史调用方传入的 ``similarity`` 字段做兼容回退。
    """
    raw = _hits_attr(hit, "score", None)
    if raw is None and legacy is not None:
        raw = _hits_attr(hit, legacy, None)
    try:
        return float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _lexical_coverage(query: str, text: str) -> float:
    """查询对正文的词面覆盖率：字符二元组口径（中文按字，不依赖空格分词）。"""
    return _shared_coverage(query, text)


def _as_utc(value: Any, *, end_of_day: bool) -> datetime | None:
    """把有效期字段解析成 UTC 时间；无法解析时抛 ValueError。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, bool):
        raise ValueError("boolean is not a timestamp")
    elif isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(float(value), tz=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        date_only = len(text) == 10 and text[4] == "-" and text[7] == "-"
        moment = datetime.fromisoformat(text)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        else:
            moment = moment.astimezone(timezone.utc)
        if date_only:
            if end_of_day:
                moment = moment.replace(hour=23, minute=59, second=59, microsecond=999999)
            else:
                moment = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        return moment
    else:
        raise ValueError("unsupported validity value")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _normalize_message_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if text.startswith("m:"):
        return text
    return f"m:{text}"


def _flatten(text: Any) -> str:
    return _SPACE_RE.sub(" ", str(text or "")).strip()


def _time_label(record: Any, sources: Sequence[Any]) -> str:
    try:
        moment = _as_utc(_field(record, "valid_from"), end_of_day=False)
    except ValueError:
        moment = None
    if moment is not None:
        return moment.strftime("%Y-%m-%d")
    for source in sources:
        stamp = _field(source, "source_ts")
        try:
            moment = _as_utc(stamp, end_of_day=False)
        except ValueError:
            moment = None
        if moment is not None:
            return moment.strftime("%Y-%m-%d")
    return ""


def _render_line(fact: RecalledFact) -> str:
    text = _flatten(fact.text)
    subject = _flatten(fact.subject_name)
    line = f"- {subject}：{text}" if subject else f"- {text}"
    details: list[str] = []
    if fact.happened_at:
        details.append(fact.happened_at)
    if fact.source_refs:
        details.append("来源 " + "、".join(fact.source_refs))
    if details:
        line += "（" + "，".join(details) + "）"
    return line


def _ranked(fact_scores: dict[str, float], depth: int) -> list[tuple[str, float]]:
    ordered = sorted(fact_scores.items(), key=lambda item: (-item[1], item[0]))
    if depth > 0:
        ordered = ordered[:depth]
    return ordered


def _source_records(raw: Any) -> tuple[Any, ...]:
    sources = _field(raw, "sources") or ()
    return tuple(sources)


def _reject_reason(
    fact_id: str,
    scope: str,
    facts: Mapping[str, Any],
    channels: Mapping[str, Any],
    now: datetime,
    subject_id: str | None = None,
    extra_shareable_scopes: Sequence[str] = (),
    cross_scope_subject_id: str | None = None,
) -> str | None:
    """二次过滤：状态、scope、可见性、人物、来源、有效期、索引可见性。

    返回剔除原因或 None。scope 判定是**唯一一次**跨域放行点：

    * 命中事实的 ``scope`` 与当前逻辑域一致 —— 正常单域召回；
    * 跨域事实时，**红线**为 ``visibility == "shareable"``（``private`` 零例外）；
      同时必须归属发言者本人：
      - 来自 ``extra_shareable_scopes``（如本人私聊域）：允许 ``subject_id`` 为本人或留空，
        但若显式挂在他人名下则拦截；
      - 来自同平台域的其它群聊／私聊域：必须提供 ``cross_scope_subject_id`` 且
        ``fact.subject_id == cross_scope_subject_id``；
    * 其余一律剔除（``scope_mismatch`` / ``visibility_not_shareable`` / ``subject_mismatch``）。

    跨域放行之后，来源归属仍按**事实自身 scope**校验，所以跨出来的只是
    “同一条事实在同域内证据齐全”的记录，不是半条跨域拼装的记录。
    """
    if fact_id not in facts:
        return "unknown_fact"
    raw = _as_mapping_or_record(facts[fact_id])

    text = _flatten(_field(raw, "text"))
    if not text:
        return "empty_text"

    fact_scope = str(_field(raw, "scope") or "")
    shareable_scopes = {str(item) for item in extra_shareable_scopes or () if str(item)}
    cross_subject = str(cross_scope_subject_id or "").strip()
    cross_scope = fact_scope != scope
    if cross_scope:
        if fact_scope in shareable_scopes:
            if str(_field(raw, "visibility") or "private") != "shareable":
                return "visibility_not_shareable"
            fact_subject = str(_field(raw, "subject_id") or "")
            if cross_subject and fact_subject and fact_subject != cross_subject:
                return "subject_mismatch"
        elif cross_subject:
            domain = scope.split(":", 1)[0] if ":" in scope else ""
            if not domain or not fact_scope.startswith(f"{domain}:"):
                return "scope_mismatch"
            if str(_field(raw, "visibility") or "private") != "shareable":
                return "visibility_not_shareable"
            if str(_field(raw, "subject_id") or "") != cross_subject:
                return "subject_mismatch"
        else:
            return "scope_mismatch"

    # 索引命中的 scope 必须与事实自身 scope 一致：跨域候选也只有在它就是
    # 那条 shareable 事实时才算数，别的域的高排名向量一律剔除。
    hit_scopes = channels.get("vector_scopes", {}).get(fact_id, ())
    for hit_scope in hit_scopes:
        if hit_scope and hit_scope != fact_scope:
            return "scope_mismatch"

    # 调用方已知目标人物时才过滤；召回层不猜测查询目标，人物过滤两种通道都要生效。
    if subject_id is not None and str(_field(raw, "subject_id") or "") != subject_id:
        return "subject_mismatch"

    status = str(_field(raw, "status") or "active")
    if status != "active":
        return "status_not_active"

    if _field(raw, "superseded_by"):
        return "superseded"

    try:
        valid_from = _as_utc(_field(raw, "valid_from"), end_of_day=False)
        valid_to = _as_utc(_field(raw, "valid_to"), end_of_day=True)
    except (ValueError, TypeError):
        return "invalid_validity"
    if valid_to is not None and valid_to <= now:
        return "expired"
    if valid_from is not None and valid_from > now:
        return "not_yet_valid"

    sources = _source_records(raw)
    if not sources:
        return "missing_sources"
    for source in sources:
        if _blank(_field(source, "message_id")):
            return "source_incomplete"
    for source in sources:
        # 来源永远跟着事实自己的域：跨域事实的证据也必须来自它自己的域。
        if str(_field(source, "scope") or "") != fact_scope:
            return "source_scope_mismatch"

    if _blank(_field(raw, "indexed_at")):
        return "not_indexed"
    return None


def _build_recalled(
    fact_id: str,
    raw: Any,
    channels: Mapping[str, Any],
    fused_score: float,
    policy: RecallPolicy,
) -> RecalledFact:
    sources = _source_records(raw)
    refs: list[str] = []
    for source in sources:
        message_id = _normalize_message_id(_field(source, "message_id"))
        if message_id and message_id not in refs:
            refs.append(message_id)
    limit = policy.max_sources_per_fact
    if limit > 0:
        refs = refs[:limit]
    return RecalledFact(
        fact_id=fact_id,
        text=_flatten(_field(raw, "text")),
        subject_name=_flatten(_field(raw, "subject_name")),
        subject_id=str(_field(raw, "subject_id") or ""),
        source_refs=tuple(refs),
        happened_at=_time_label(raw, sources),
        fused_score=fused_score,
        vector_similarity=float(channels["vector"].get(fact_id, 0.0)),
        fts_score=float(channels["fts"].get(fact_id, 0.0)),
    )


def _passes_gate(item: RecalledFact, query: str, policy: RecallPolicy) -> bool:
    vector_floor = max(policy.vector_floor, ABSOLUTE_RELEVANCE_FLOOR)
    if item.vector_similarity >= vector_floor:
        return True
    if item.fts_score <= 0.0:
        return False
    coverage = _lexical_coverage(query, item.text)
    if coverage <= 0.0:
        return False
    return item.fts_score >= policy.fts_strong_score and coverage >= policy.fts_lexical_strong


def _fuse(
    vector_hits: Sequence[Any],
    fts_hits: Sequence[Any],
    policy: RecallPolicy,
) -> tuple[dict[str, Any], dict[str, float]]:
    """按通道排名做 RRF；同通道重复命中折叠为一条，取最高分。"""
    vector_best: dict[str, float] = {}
    vector_scopes: dict[str, set[str]] = {}
    for hit in vector_hits:
        fact_id = str(_hits_attr(hit, "fact_id", "") or "").strip()
        if not fact_id:
            continue
        similarity = _hit_score(hit, legacy="similarity")
        previous = vector_best.get(fact_id)
        if previous is None or similarity > previous:
            vector_best[fact_id] = similarity
        hit_scope = str(_hits_attr(hit, "scope", "") or "")
        if hit_scope:
            vector_scopes.setdefault(fact_id, set()).add(hit_scope)

    fts_best: dict[str, float] = {}
    for hit in fts_hits:
        fact_id = str(_hits_attr(hit, "fact_id", "") or "").strip()
        if not fact_id:
            continue
        score = _hit_score(hit)
        previous = fts_best.get(fact_id)
        if previous is None or score > previous:
            fts_best[fact_id] = score

    fused: dict[str, float] = {}
    k = policy.rrf_k
    for rank, (fact_id, _) in enumerate(_ranked(vector_best, policy.channel_depth), start=1):
        fused[fact_id] = fused.get(fact_id, 0.0) + 1.0 / (k + rank)
    for rank, (fact_id, _) in enumerate(_ranked(fts_best, policy.channel_depth), start=1):
        fused[fact_id] = fused.get(fact_id, 0.0) + 1.0 / (k + rank)

    channels = {"vector": vector_best, "fts": fts_best, "vector_scopes": vector_scopes}
    return channels, fused


def _recall_inner(
    query: str,
    scope: str,
    facts: Mapping[str, Any],
    vector_hits: Sequence[Any],
    fts_hits: Sequence[Any],
    policy: RecallPolicy,
    now: datetime,
    subject_id: str | None = None,
    extra_shareable_scopes: Sequence[str] = (),
    cross_scope_subject_id: str | None = None,
) -> RecallResult:
    if policy.top_k <= 0:
        return RecallResult(reason="disabled")
    query_text = _flatten(query)
    if not query_text:
        return RecallResult(reason="empty_query")
    if _blank(scope):
        return RecallResult(reason="invalid_scope")
    if not vector_hits and not fts_hits:
        return RecallResult(reason="no_candidates")

    channels, fused = _fuse(vector_hits, fts_hits, policy)
    if not fused:
        return RecallResult(reason="no_candidates")

    dropped: list[DroppedFact] = []

    # ---- 二次状态过滤：所有命中都要回读权威记录，任何一条不合格只剔除自己 ----
    survivors: list[RecalledFact] = []
    for fact_id in sorted(fused, key=lambda fid: (-fused[fid], fid)):
        reason = _reject_reason(
            fact_id,
            scope,
            facts,
            channels,
            now,
            subject_id,
            extra_shareable_scopes,
            cross_scope_subject_id,
        )
        if reason is not None:
            dropped.append(DroppedFact(fact_id=fact_id, reason=reason))
            continue
        survivors.append(_build_recalled(fact_id, facts[fact_id], channels, fused[fact_id], policy))

    if not survivors:
        reason = "all_filtered" if dropped else "no_candidates"
        return RecallResult(reason=reason, dropped=tuple(dropped), candidate_count=len(fused))

    # ---- 相关性空置门：RRF 只排序，强向量或强 FTS 才能放行 ----
    admitted: list[RecalledFact] = []
    for item in survivors:
        if _passes_gate(item, query_text, policy):
            admitted.append(item)
        else:
            dropped.append(DroppedFact(fact_id=item.fact_id, reason="below_relevance_floor"))
    if not admitted:
        return RecallResult(
            reason="below_relevance_floor", dropped=tuple(dropped), candidate_count=len(fused)
        )

    # ---- TopK 与字符预算 ----
    chosen: list[RecalledFact] = []
    lines: list[str] = []
    block_len = len(BLOCK_HEADER)
    for item in admitted:
        if len(chosen) >= policy.top_k:
            dropped.append(DroppedFact(fact_id=item.fact_id, reason="top_k"))
            continue
        line = _render_line(item)
        projected = block_len + 1 + len(line)
        if projected > policy.char_budget:
            dropped.append(DroppedFact(fact_id=item.fact_id, reason="char_budget"))
            continue
        chosen.append(item)
        lines.append(line)
        block_len = projected

    if not chosen:
        return RecallResult(
            reason="char_budget", dropped=tuple(dropped), candidate_count=len(fused)
        )
    block = BLOCK_HEADER + "\n" + "\n".join(lines)
    return RecallResult(
        facts=tuple(chosen), block=block, reason="ok", dropped=tuple(dropped),
        candidate_count=len(fused),
    )


def recall(
    query: str,
    *,
    scope: str,
    facts: Mapping[str, Any] | None = None,
    vector_hits: Sequence[Any] | None = None,
    fts_hits: Sequence[Any] | None = None,
    policy: RecallPolicy | None = None,
    now: datetime | None = None,
    subject_id: str | None = None,
    extra_shareable_scopes: Sequence[str] = (),
    cross_scope_subject_id: str | None = None,
) -> RecallResult:
    """召回入口。任何异常都收敛为空结果，绝不影响聊天主流程。

    ``subject_id`` 只在调用方已经知道目标人物时传入；人物过滤会同时作用于
    索引查询结果与 SQLite 回读记录，不在这里猜查询目标。

    ``extra_shareable_scopes`` 与 ``cross_scope_subject_id`` 共同构成跨域放行条件：
    跨域事实的红线是 ``visibility == "shareable"`` 且来源与事实同域；来自本人私聊域
    时允许 ``subject_id`` 为本人或留空，来自同平台域其它群／私聊时必须严格匹配
    ``cross_scope_subject_id``。两者缺省时与单域硬隔离完全一致。
    """
    active_policy = policy or DEFAULT_POLICY
    moment = now or datetime.now(tz=timezone.utc)
    target = None if subject_id is None else str(subject_id)
    try:
        return _recall_inner(
            query,
            scope,
            facts or {},
            tuple(vector_hits or ()),
            tuple(fts_hits or ()),
            active_policy,
            moment,
            target,
            tuple(extra_shareable_scopes or ()),
            cross_scope_subject_id,
        )
    except Exception:  # noqa: BLE001 - 召回失败必须空置
        return RecallResult(reason="error")
