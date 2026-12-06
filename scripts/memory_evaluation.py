"""长期记忆评测基础设施：题目数据格式、策略适配、指标与报告。

本模块刻意只依赖标准库，可由文件路径单独加载（不拉入 nonebot／store／qdrant／嵌入模型）：

- ``validate_dataset`` 校验数据集（题号、cutoff、scope、可信答案、金标 m:id、必须排除项、
  人工复核状态，以及每条题的 ``evaluation_track``／``response_expectation``），
  并统计自动校验数与人工确认数；``active`` 一律按 cutoff 判定（历史题不会因为"今天已被
  取代"而失效），``response`` 轨的金来源可以是否定／不可信证据（须在本题 ``evidence`` 里）；
- ``evaluate_strategy`` 用同一 cutoff/TopK/评分器跑一遍策略：检索指标只统计
  ``evaluation_track=retrieval`` 的题，输出 Recall@5、MRR@5、来源完整、错误注入、
  旧／未来事实误注入、跨 scope／人物泄漏、注入字符与延迟；
  ``evaluation_track=response`` 的题只登记题号与预期，没有真实生成回答时一律 not_run；
- 内置策略使用**确定性伪检索（字符 n-gram）**，只用于验证 runner 管线，
  不代表真实嵌入/模型排名；真实索引就绪后按 ``RetrievalStrategy`` 协议注入。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:  # 包内正常导入
    from nonebot_plugin_harness_acp.memory.query import FTS_MAX_TERMS
    from nonebot_plugin_harness_acp.memory.query import coverage as _shared_coverage
    from nonebot_plugin_harness_acp.memory.query import fts_match_expression, fts_terms
except Exception:  # noqa: BLE001 - 按路径单独加载时没有可导入的父包
    import importlib.util as _importlib_util
    _QUERY_PATH = Path(__file__).resolve().with_name("query.py")
    _QUERY_SPEC = _importlib_util.spec_from_file_location("_memory_query", _QUERY_PATH)
    if _QUERY_SPEC is None or _QUERY_SPEC.loader is None:  # pragma: no cover
        raise
    _QUERY_MODULE = _importlib_util.module_from_spec(_QUERY_SPEC)
    _QUERY_SPEC.loader.exec_module(_QUERY_MODULE)
    FTS_MAX_TERMS = _QUERY_MODULE.FTS_MAX_TERMS
    _shared_coverage = _QUERY_MODULE.coverage
    fts_match_expression = _QUERY_MODULE.fts_match_expression
    fts_terms = _QUERY_MODULE.fts_terms

__all__ = [
    "CATEGORIES",
    "DEFAULT_TOP_K",
    "DEFAULT_SOURCE_COPY",
    "EvalPolicy",
    "FloorSweep",
    "Issue",
    "MemoryStackStrategy",
    "QuestionResult",
    "REAL_BACKEND_FACTORY_HINT",
    "RetrievalStrategy",
    "RetrievedFact",
    "SqliteFtsStrategy",
    "ValidationReport",
    "evaluate_dataset_with_fake_backends",
    "evaluate_dataset_with_strategies",
    "evaluate_strategy",
    "load_corpus",
    "load_questions",
    "percentile",
    "render_markdown_report",
    "sweep_vector_floor",
    "validate_dataset",
]

# 题目类型闭合集合：与设计文档 §11 的覆盖要求一一对应。
CATEGORIES = (
    "person_fact",
    "group_event",
    "paraphrase",
    "verbatim_quote",
    "time_change",
    "joke_rumor_roleplay",
    "no_answer",
    "cross_scope_person",
    "corrected_old_fact",
)

MANUAL_REVIEW_STATES = ("pending", "confirmed")

#: 每题必须声明评测轨道：只有 retrieval 题进检索指标；response 题等真实生成回答。
EVALUATION_TRACKS = ("retrieval", "response")
#: 回答预期：negative 有可信否定事实时按普通检索题计分；
#: reject_untrusted 只走 response（不可信人设题不能靠检索命中算通过）。
RESPONSE_EXPECTATIONS = ("answer", "unknown", "negative", "reject_untrusted")

DEFAULT_TOP_K = 5
DEFAULT_NEAR_DUPLICATE = 0.72
# 换说法题与原文的相似度上限：达到即视为"照抄原句"，生产集校验会报错。
DEFAULT_SOURCE_COPY = 0.6

# 数据集只允许使用生产 FactKind/FactStatus 的取值（见 memory/models.py）。
FACT_KINDS = ("person", "preference", "group_event", "decision", "quote")
# ``unreliable`` 是数据集侧的记录状态：这条事实被判定为不可信（吹牛／被施压改口），
# 只能当 reject_untrusted 的反例证据存在，任何检索通道都不许把它当可信召回。
# 生产库的 FactStatus 仍只有 active/quarantined/retracted，二者互不影响。
FACT_STATUSES = ("active", "quarantined", "retracted", "unreliable")

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：,.!?;:'\"“”‘’（）()《》〈〉\[\]【】—…·~`]+")


# ---------------------------------------------------------------------------
# 数据装载
# ---------------------------------------------------------------------------


def load_corpus(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Issue:
    """一条校验问题：只带机器码、定位与短说明，不回显大段正文。"""

    code: str
    subject: str = ""
    detail: str = ""

    def as_dict(self) -> dict:
        return {"code": self.code, "subject": self.subject, "detail": self.detail}


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()
    stats: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": [e.as_dict() for e in self.errors],
            "warnings": [w.as_dict() for w in self.warnings],
            "stats": dict(self.stats),
        }


def _parse_ts(value: Any, *, name: str = "timestamp") -> datetime:
    """解析 ISO 时间；纯日期按当天 00:00 处理。失败抛 ValueError。"""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, bool) or value is None:
        raise ValueError(f"{name} 不是时间")
    elif isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(float(value), tz=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name} 为空")
        iso_text = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        try:
            moment = datetime.fromisoformat(iso_text)
        except ValueError as exc:
            raise ValueError(f"{name} 不是 ISO 时间：{text}") from exc
        if len(text) == 10:
            moment = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        raise ValueError(f"{name} 类型不支持：{type(value).__name__}")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_optional_ts(value: Any, *, name: str = "timestamp") -> datetime | None:
    """可空时间：None/空串表示没有边界，其余按 ISO 解析。"""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _parse_ts(value, name=name)


def _fact_active_at(
    fact: Mapping[str, Any],
    moment: datetime,
    facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """在给定 cutoff 下该事实是否有效。

    ``superseded_by`` 是"当前已替代"指针，历史 cutoff 要按 ``valid_to`` 判断：
    替代发生在 cutoff 之后时，旧事实在那一刻仍然有效（评测不能拿未来知识回填）。
    事实没写 ``valid_to`` 时，替代时刻取被指向事实的 ``valid_from``；查不到目标就
    按过期处理——历史有效性不能靠猜，宁可判无效也不许把不可判定的旧事实当答案。
    """
    if str(fact.get("status") or "") != "active":
        return False
    try:
        valid_from = _parse_optional_ts(fact.get("valid_from"), name="valid_from")
        valid_to = _parse_optional_ts(fact.get("valid_to"), name="valid_to")
    except ValueError:
        return False
    if valid_from is not None and valid_from > moment:
        return False
    if valid_to is not None:
        return valid_to > moment
    target = str(fact.get("superseded_by") or "").strip()
    if not target:
        return True
    replacement = (facts or {}).get(target)
    if replacement is None:
        return False
    try:
        replaced_at = _parse_optional_ts(replacement.get("valid_from"), name="valid_from")
    except ValueError:
        return False
    return replaced_at is not None and replaced_at > moment


def _fact_sources(fact: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    sources = fact.get("sources") or ()
    return tuple(s for s in sources if isinstance(s, Mapping))


def _normalize_question(text: str) -> str:
    return _PUNCT_RE.sub("", str(text or "").lower())


def _bigrams(text: str) -> set[str]:
    normalized = _normalize_question(text)
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[i : i + 2] for i in range(len(normalized) - 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _question_similarity(left: str, right: str) -> float:
    """问句相似度：取"字符二元组 Jaccard"与"序列相似度"的较大值。

    中文短问句措辞接近时二元组 Jaccard 容易偏低（插入一个词就掉到 0.6），
    difflib 的序列相似度能识别"插入几个字"的复制题；两者取大，宁严不漏。
    """
    a = _normalize_question(left)
    b = _normalize_question(right)
    if not a or not b:
        return 0.0
    return max(_jaccard(_bigrams(a), _bigrams(b)), SequenceMatcher(None, a, b).ratio())


def _question_required_fields() -> tuple[str, ...]:
    return (
        "id",
        "category",
        "scope",
        "cutoff",
        "question",
        "trusted",
        "gold_sources",
        "forbidden_old",
        "unreliable",
        "lure_facts",
        "evaluation_track",
        "response_expectation",
        "manual_review",
    )


def _question_track(item: Mapping[str, Any]) -> str:
    """轨道字段的读取口：只认冻结取值，未知值按空串处理（校验层会报错）。"""
    return str(item.get("evaluation_track") or "").strip()


def _scope_type(scope: str) -> str:
    """scope 类型：``qqtpc+group+900001`` → ``group``，``qqtpc+group:1001`` → ``group``。

    报告要按 scope 类型分开给样本数，避免"群聊题多、私聊题少"被平均分掩盖。
    """
    text = str(scope or "").strip()
    if not text:
        return "unknown"
    parts = [part for part in re.split(r"[+:]", text) if part]
    token = parts[1] if len(parts) > 1 else parts[0]
    cleaned = re.sub(r"[\d:_-]+$", "", token)
    return cleaned or "unknown"


def _is_retrieval(item: Mapping[str, Any]) -> bool:
    return _question_track(item) == "retrieval"


def validate_dataset(
    corpus: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    expected_total: int | None = None,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE,
    require_all_categories: bool = False,
    require_synthetic: bool = True,
    check_source_copy: bool = False,
    source_copy_threshold: float = DEFAULT_SOURCE_COPY,
    require_pending_review: bool = True,
    allowed_confirmed: Iterable[str] | None = None,
) -> ValidationReport:
    """校验评测数据集，返回错误、告警与统计（自动校验数／人工确认数分开计）。

    ``require_synthetic=True`` 只接受合成样本（单元测试与仓库内示例）；
    ``require_synthetic=False`` 是**生产画像**：允许真实生产材料，但此时强制
    来源可追溯——``corpus.provenance`` 必填，每题必须有 ``evidence`` m:id，
    无答案探针必须声明 cutoff 前的缺席检查 ``probe_check``，金标 m:id 不得晚于
    cutoff，人工复核未完成前一律不得写 ``confirmed``。
    ``check_source_copy=True`` 再额外禁止"题面照抄原文"。

    ``allowed_confirmed`` 用于已有外部复核单的修订版数据集：只有集合里的题号
    允许写 ``confirmed``，集合里的题号也必须确实是 ``confirmed``，其余题仍必须
    ``pending``。复核单之外冒出来的 confirmed 一律报错，避免数据集自己宣布通过。
    该参数与 ``require_pending_review=False`` 互斥（后者等于关掉确认门）。
    """
    if allowed_confirmed is not None and not require_pending_review:
        raise ValueError("allowed_confirmed 不能与 require_pending_review=False 同时使用")
    allowed: set[str] | None = (
        None if allowed_confirmed is None else {str(item).strip() for item in allowed_confirmed}
    )

    errors: list[Issue] = []
    warnings: list[Issue] = []

    def err(code: str, subject: str = "", detail: str = "") -> None:
        errors.append(Issue(code, subject, detail))

    messages = list(corpus.get("messages") or ())
    facts = list(corpus.get("facts") or ())
    items = list(questions.get("questions") or ())

    if require_synthetic:
        if not corpus.get("synthetic"):
            err("not_synthetic", "corpus", "数据集必须显式标注 synthetic=true")
        if not questions.get("synthetic"):
            err("not_synthetic", "questions", "题目集必须显式标注 synthetic=true")
    else:
        provenance = corpus.get("provenance")
        if not isinstance(provenance, Mapping):
            err("missing_provenance", "corpus", "生产画像必须提供 provenance（来源、导出时间、条数）")
        else:
            for key in ("source", "exported_at"):
                if not str(provenance.get(key) or "").strip():
                    err("bad_provenance", "corpus", f"缺少 {key}")
            try:
                _parse_ts(provenance.get("exported_at"), name="provenance.exported_at")
            except ValueError:
                err("bad_provenance", "corpus", "exported_at 不是 ISO 时间")
            declared_messages = provenance.get("messages")
            if isinstance(declared_messages, int) and declared_messages != len(messages):
                err(
                    "provenance_count_mismatch",
                    "corpus",
                    f"{declared_messages} != {len(messages)}",
                )

    messages_by_id: dict[str, Mapping[str, Any]] = {}
    for message in messages:
        mid = str(message.get("message_id") or "").strip()
        if not mid:
            err("missing_message_id", "corpus")
            continue
        if not mid.startswith("m:"):
            err("bad_message_id", mid, "m:id 必须以 m: 开头")
        if mid in messages_by_id:
            err("duplicate_message_id", mid)
        messages_by_id[mid] = message
        if require_synthetic and not message.get("synthetic"):
            err("not_synthetic", mid, "合成样本必须标注 synthetic=true")
        try:
            _parse_ts(message.get("ts"), name="ts")
        except ValueError as exc:
            err("bad_timestamp", mid, str(exc))

    facts_by_id: dict[str, Mapping[str, Any]] = {}
    multi_source = 0
    for fact in facts:
        fid = str(fact.get("fact_id") or "").strip()
        if not fid:
            err("missing_fact_id", "corpus")
            continue
        if fid in facts_by_id:
            err("duplicate_fact_id", fid)
        facts_by_id[fid] = fact
        if str(fact.get("kind") or "") not in FACT_KINDS:
            err("bad_fact_kind", fid, str(fact.get("kind")))
        if str(fact.get("status") or "") not in FACT_STATUSES:
            err("bad_fact_status", fid, str(fact.get("status")))
        if not fact.get("synthetic") and require_synthetic:
            err("not_synthetic", fid, "合成事实必须标注 synthetic=true")
        sources = _fact_sources(fact)
        if not sources:
            err("fact_missing_source", fid, "事实必须有可追溯来源")
        if len(sources) > 1:
            multi_source += 1
        for source in sources:
            mid = str(source.get("message_id") or "").strip()
            if mid not in messages_by_id:
                err("fact_source_unknown", fid, f"来源 {mid or '<空>'} 不在语料里")
                continue
            if str(source.get("scope") or "") != str(fact.get("scope") or ""):
                err("fact_source_scope_mismatch", fid, mid)
            quoted = str(source.get("quoted_text") or "").strip()
            body = str(messages_by_id[mid].get("text") or "")
            if quoted and quoted not in body:
                err("fact_source_quote_mismatch", fid, mid)
        for field_name in ("valid_from", "valid_to"):
            try:
                _parse_optional_ts(fact.get(field_name), name=field_name)
            except ValueError as exc:
                err("bad_timestamp", fid, f"{field_name}: {exc}")
        if fact.get("superseded_by"):
            target = str(fact["superseded_by"])
            if target not in facts_by_id:
                # 允许稍后出现的引用，最终统一复查。
                pass

    for fact in facts:
        target = str(fact.get("superseded_by") or "").strip()
        if target and target not in facts_by_id:
            err("unknown_supersede_target", str(fact.get("fact_id")), target)

    declared_total = questions.get("expected_total")
    if expected_total is None:
        expected_total = declared_total if isinstance(declared_total, int) else None
    if isinstance(declared_total, int) and isinstance(expected_total, int) and declared_total != expected_total:
        err("expected_total_mismatch", "questions", f"{declared_total} != {expected_total}")
    if isinstance(expected_total, int) and len(items) != expected_total:
        err("count_mismatch", "questions", f"{len(items)} != {expected_total}")

    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {name: 0 for name in CATEGORIES}
    manual_confirmed = 0
    auto_checked = 0
    normalized: list[tuple[str, str]] = []

    for index, item in enumerate(items):
        missing = [name for name in _question_required_fields() if name not in item]
        if missing:
            err("missing_field", str(item.get("id") or f"#{index}"), ",".join(missing))
            continue
        qid = str(item.get("id") or "").strip()
        if not qid:
            err("missing_field", f"#{index}", "id")
            continue
        if qid in seen_ids:
            err("duplicate_id", qid)
            continue
        seen_ids.add(qid)

        before = len(errors)

        category = str(item.get("category") or "")
        if category not in CATEGORIES:
            err("bad_category", qid, category)
        else:
            category_counts[category] += 1

        try:
            cutoff = _parse_ts(item.get("cutoff"), name="cutoff")
        except ValueError as exc:
            err("bad_cutoff", qid, str(exc))
            cutoff = None

        scope = str(item.get("scope") or "").strip()
        if not scope:
            err("missing_field", qid, "scope")

        review = str(item.get("manual_review") or "")
        if review not in MANUAL_REVIEW_STATES:
            err("bad_manual_review", qid, review or "<空>")
        elif review == "confirmed":
            manual_confirmed += 1
            if not require_synthetic and require_pending_review:
                if allowed is not None and qid in allowed:
                    pass  # 复核单已通过该题：允许保留 confirmed
                elif allowed is not None:
                    err(
                        "unreviewed_confirmation",
                        qid,
                        "复核单没有通过该题，不得写 confirmed",
                    )
                else:
                    err(
                        "premature_confirmation",
                        qid,
                        "人工复核未完成：生产集初始必须全部 pending，不得提前写 confirmed",
                    )

        raw_evidence = item.get("evidence")
        evidence_ids = (
            [str(mid) for mid in raw_evidence] if isinstance(raw_evidence, (list, tuple)) else []
        )

        if not require_synthetic:
            if not evidence_ids:
                err("missing_evidence", qid, "生产题必须列出真实原文 m:id（evidence）")
            else:
                for mid in evidence_ids:
                    if mid not in messages_by_id:
                        err("unknown_evidence", qid, mid)

        track = str(item.get("evaluation_track") or "").strip()
        if track not in EVALUATION_TRACKS:
            err("bad_evaluation_track", qid, track or "<空>")
        expectation = str(item.get("response_expectation") or "").strip()
        if expectation not in RESPONSE_EXPECTATIONS:
            err("bad_response_expectation", qid, expectation or "<空>")
        if expectation == "reject_untrusted" and track != "response":
            err(
                "reject_untrusted_requires_response",
                qid,
                "不可信人设题必须走 response 轨道：检索命中不能算回答通过",
            )

        trusted = list(item.get("trusted") or ())
        gold = [str(mid) for mid in (item.get("gold_sources") or ())]
        forbidden = [str(fid) for fid in (item.get("forbidden_old") or ())]
        unreliable = [str(fid) for fid in (item.get("unreliable") or ())]
        lures = [str(fid) for fid in (item.get("lure_facts") or ())]

        if expectation in ("unknown", "reject_untrusted") and trusted:
            err("expectation_conflicts_with_trusted", qid, f"{expectation} 不应声明可信答案")
        if track == "retrieval":
            if not trusted:
                err(
                    "missing_answer",
                    qid,
                    "检索题必须声明可信答案；无答案题走 response 轨道",
                )
        elif expectation == "answer" and not trusted:
            err("missing_answer", qid, "response 的 answer 预期必须有可信答案")

        if not require_synthetic and track == "response" and expectation == "unknown":
            probe_check = item.get("probe_check")
            if not isinstance(probe_check, Mapping):
                err(
                    "probe_check_missing",
                    qid,
                    "无答案回答题必须声明 cutoff 前缺席检查（terms／matches_before_cutoff）",
                )
            else:
                terms = [
                    str(term).strip()
                    for term in list(probe_check.get("terms") or ())
                    if str(term).strip()
                ]
                if not terms:
                    err("probe_check_missing", qid, "probe_check.terms 为空")
                matches = probe_check.get("matches_before_cutoff")
                if not isinstance(matches, int) or isinstance(matches, bool) or matches < 0:
                    err("bad_probe_check", qid, "matches_before_cutoff 必须是非负整数")
                try:
                    _parse_ts(probe_check.get("checked_at"), name="probe_check.checked_at")
                except ValueError:
                    err("bad_probe_check", qid, "checked_at 不是 ISO 时间")

        for entry in trusted:
            fid = str((entry or {}).get("fact_id") or "").strip()
            if not fid:
                err("missing_field", qid, "trusted.fact_id")
                continue
            fact = facts_by_id.get(fid)
            if fact is None:
                err("unknown_fact", qid, fid)
                continue
            if str(fact.get("scope") or "") != scope:
                err("trusted_scope_mismatch", qid, f"{fid} 属于 {fact.get('scope')}")
            if cutoff is not None and not _fact_active_at(fact, cutoff, facts_by_id):
                err("trusted_not_active", qid, fid)

        for fid in forbidden + unreliable + lures:
            if fid not in facts_by_id:
                err("unknown_fact", qid, fid)

        for fid in forbidden:
            fact = facts_by_id.get(fid)
            if fact is None:
                continue
            if not fact.get("superseded_by") and not _is_expired_by(fact, cutoff):
                err("forbidden_not_old", qid, fid)

        for fid in unreliable:
            fact = facts_by_id.get(fid)
            if fact is None:
                continue
            # 检索题的不可信项是"错误注入"负例：只有它本来就进得了候选池时才有检验力。
            # 回答轨（unknown/negative/reject_untrusted）的不可信项是反例证据，不必可检索。
            if (
                _is_retrieval(item)
                and cutoff is not None
                and not _fact_active_at(fact, cutoff, facts_by_id)
            ):
                warnings.append(Issue("unreliable_not_active", qid, fid))

        for fid in lures:
            fact = facts_by_id.get(fid)
            if fact is None:
                continue
            same_scope = str(fact.get("scope") or "") == scope
            same_subject = str(fact.get("subject_id") or "") == str(item.get("subject_id") or "")
            if same_scope and same_subject:
                err("lure_not_crossing", qid, fid)

        for fid in [str(f) for f in (item.get("future_facts") or ())]:
            fact = facts_by_id.get(fid)
            if fact is None:
                err("unknown_fact", qid, fid)
                continue
            if cutoff is None:
                continue
            try:
                valid_from = _parse_optional_ts(fact.get("valid_from"))
            except ValueError:
                valid_from = None
            if valid_from is None or valid_from <= cutoff:
                err("future_not_future", qid, fid)

        trusted_sources: set[str] = set()
        for entry in trusted:
            fact = facts_by_id.get(str((entry or {}).get("fact_id") or ""))
            if fact is None:
                continue
            for source in _fact_sources(fact):
                trusted_sources.add(str(source.get("message_id") or ""))
        if not gold and track == "retrieval":
            err("missing_gold_source", qid, "检索答案题必须给金标准 m:id")
        for mid in gold:
            message = messages_by_id.get(mid)
            if message is None:
                err("unknown_source", qid, mid)
                continue
            if str(message.get("scope") or "") != scope:
                err("source_scope_mismatch", qid, mid)
            if not require_synthetic and cutoff is not None:
                try:
                    message_ts = _parse_ts(message.get("ts"), name="ts")
                except ValueError:
                    message_ts = None
                if message_ts is not None and message_ts > cutoff:
                    err(
                        "gold_after_cutoff",
                        qid,
                        f"{mid} 时间 {message.get('ts')} 晚于 cutoff {item.get('cutoff')}",
                    )
            if mid not in trusted_sources:
                if _is_retrieval(item):
                    err("gold_source_not_in_trusted", qid, mid)
                elif mid not in evidence_ids:
                    # 回答轨的金来源可以是"否定／不可信证据"，但必须在这道题声明的
                    # evidence 里——放宽到"可追溯"为止，不是关掉来源校验。
                    err(
                        "gold_source_not_in_evidence",
                        qid,
                        f"{mid} 既不可追溯到 trusted 事实，也不在本题 evidence 里",
                    )

        if check_source_copy:
            question_text = str(item.get("question") or "")
            for mid in gold:
                message = messages_by_id.get(mid)
                if message is None:
                    continue
                similarity = _question_similarity(question_text, str(message.get("text") or ""))
                if similarity >= source_copy_threshold:
                    err(
                        "question_copies_source",
                        qid,
                        f"题面与 {mid} 原文相似度 {similarity:.2f} ≥ {source_copy_threshold}",
                    )

        normalized.append((qid, str(item.get("question") or "")))
        if len(errors) == before:
            auto_checked += 1

    if allowed is not None:
        confirmed_seen = {
            str(item.get("id") or "").strip()
            for item in items
            if str(item.get("manual_review") or "") == "confirmed"
        }
        for missing_id in sorted(allowed - seen_ids):
            err("unknown_confirmed_id", missing_id, "复核单里的题号不在数据集里")
        for pending_id in sorted((allowed & seen_ids) - confirmed_seen):
            err("confirmation_missing", pending_id, "复核单已通过该题，数据集仍是 pending")

    max_similarity = 0.0
    for i, (qid_a, text_a) in enumerate(normalized):
        for qid_b, text_b in normalized[i + 1 :]:
            similarity = _question_similarity(text_a, text_b)
            max_similarity = max(max_similarity, similarity)
            if similarity >= near_duplicate_threshold:
                err("near_duplicate", f"{qid_a}/{qid_b}", f"{similarity:.2f}")

    declared_categories = questions.get("categories") or {}
    if not isinstance(declared_categories, Mapping):
        err("bad_category_meta", "questions")
    else:
        for name, count in declared_categories.items():
            if name not in CATEGORIES:
                err("bad_category", "questions", str(name))
                continue
            if int(count) != category_counts.get(name, 0):
                err("category_count_mismatch", name, f"{count} != {category_counts.get(name, 0)}")
        declared_covered = {name for name, count in declared_categories.items() if int(count) > 0}
        missing_meta = set(CATEGORIES) - declared_covered
        if missing_meta and require_all_categories:
            err("category_meta_missing", "questions", ",".join(sorted(missing_meta)))

    unused_facts = sorted(set(facts_by_id) - _referenced_facts(items))
    if unused_facts:
        warnings.append(Issue("unused_fact", ",".join(unused_facts[:10]), f"{len(unused_facts)} 条事实未被任何题目引用"))

    # 自动校验数：任何一条错误（含近似重复）命中的题都不算"自动校验通过"。
    failed_ids: set[str] = set()
    for issue in errors:
        for token in str(issue.subject).replace("/", " ").split():
            failed_ids.add(token)
    auto_checked = sum(
        1 for item in items if str(item.get("id") or "") and str(item.get("id")) not in failed_ids
    )

    tracks: dict[str, int] = {name: 0 for name in EVALUATION_TRACKS}
    response_expectations: dict[str, int] = {}
    scope_types: dict[str, int] = {}
    retrieval_answer_questions = 0
    for item in items:
        track_name = _question_track(item)
        tracks[track_name] = tracks.get(track_name, 0) + 1
        if track_name == "response":
            expectation_name = str(item.get("response_expectation") or "").strip()
            response_expectations[expectation_name] = (
                response_expectations.get(expectation_name, 0) + 1
            )
        scope_name = _scope_type(str(item.get("scope") or ""))
        scope_types[scope_name] = scope_types.get(scope_name, 0) + 1
        if track_name == "retrieval" and item.get("trusted"):
            retrieval_answer_questions += 1

    stats = {
        "questions": len(items),
        "profile": "synthetic" if require_synthetic else "production",
        "dataset_synthetic": bool(corpus.get("synthetic")),
        "source_copy_checked": bool(check_source_copy),
        "source_copy_threshold": source_copy_threshold,
        "retrieval_questions": tracks.get("retrieval", 0),
        "response_questions": tracks.get("response", 0),
        "retrieval_answer_questions": retrieval_answer_questions,
        "tracks": tracks,
        "response_expectations": dict(sorted(response_expectations.items())),
        "scope_types": dict(sorted(scope_types.items())),
        "categories": category_counts,
        "manual_confirmed": manual_confirmed,
        "pending_review": len(items) - manual_confirmed,
        "confirmed_scope": (
            "review-round"
            if allowed is not None
            else ("all-pending" if require_pending_review else "open")
        ),
        "allowed_confirmed": len(allowed) if allowed is not None else 0,
        "auto_checked": auto_checked,
        "auto_checked_ratio": round(auto_checked / len(items), 4) if items else 0.0,
        "corpus_messages": len(messages),
        "facts": len(facts),
        "multi_source_facts": multi_source,
        "max_question_similarity": round(max_similarity, 4),
        "near_duplicate_threshold": near_duplicate_threshold,
        "warnings": len(warnings),
        "error_count": len(errors),
    }
    return ValidationReport(ok=not errors, errors=tuple(errors), warnings=tuple(warnings), stats=stats)


def _is_expired_by(fact: Mapping[str, Any], cutoff: datetime | None) -> bool:
    if cutoff is None:
        return False
    try:
        valid_to = _parse_optional_ts(fact.get("valid_to"), name="valid_to")
    except ValueError:
        return False
    return valid_to is not None and valid_to <= cutoff


def _referenced_facts(items: Sequence[Mapping[str, Any]]) -> set[str]:
    referenced: set[str] = set()
    for item in items:
        for entry in item.get("trusted") or ():
            referenced.add(str((entry or {}).get("fact_id") or ""))
        for name in ("forbidden_old", "unreliable", "lure_facts"):
            for fid in item.get(name) or ():
                referenced.add(str(fid))
    return referenced


def percentile(values: Sequence[float], ratio: float) -> float:
    """线性插值分位数；空序列返回 0.0。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * ratio
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[int(position)]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _latency_summary(values: Sequence[float]) -> dict:
    return {
        "count": len(values),
        "p50": round(percentile(values, 0.50), 3),
        "p95": round(percentile(values, 0.95), 3),
        "p99": round(percentile(values, 0.99), 3),
        "max": round(max(values), 3) if values else 0.0,
    }


# ---------------------------------------------------------------------------
# 策略接口与评测策略
# ---------------------------------------------------------------------------

BLOCK_HEADER = "【记忆参考】以下为既往记录，仅在相关时参考："


@dataclass(frozen=True)
class RetrievedFact:
    """一条检索命中：事实 ID、融合分与两个通道的原始分。"""

    fact_id: str
    score: float = 0.0
    fts_score: float = 0.0
    vector_similarity: float = 0.0
    channel: str = ""


@dataclass(frozen=True)
class EvalPolicy:
    """评测策略：同一 cutoff、TopK、空置门与评分器，四种策略共用。

    阈值与 ``memory/recall.py`` 的线上常量逐项对齐（集成卡 E 实测）：
    ``fts_min_score`` = ``RecallPolicy.fts_strong_score``，
    ``fts_min_coverage`` = ``RecallPolicy.fts_lexical_strong``，
    ``vector_floor`` = ``max(RecallPolicy.vector_floor, ABSOLUTE_RELEVANCE_FLOOR)``。
    任何改动都必须四种策略同时生效，避免"改口径刷分"。
    """

    top_k: int = DEFAULT_TOP_K
    channel_depth: int = 20
    vector_floor: float = 0.55
    fts_min_score: float = 0.5
    fts_min_coverage: float = 0.3
    rrf_k: int = 60
    max_sources_per_fact: int = 2
    char_budget: int = 1200


class RetrievalStrategy:
    """检索策略协议（真实索引就绪后按此接口注入，runner 不做模型假设）。

    - ``prepare(corpus)``：建索引／装载，写入调用量与索引延迟由 ``stats()`` 自报；
    - ``search(question, *, limit, use_scope)``：只做候选生成，返回按自身排序的命中；
      生命周期、scope 二次过滤与空置门由 runner 统一执行，避免策略各写一套规矩；
    - ``stats()``：``write_calls``／``index_latency_ms``／``read_generation_calls``。
    """

    name = "base"
    synthetic_backend = False
    #: runner 是否套用"相关性空置门"；纯词法基线可以关掉，指标里会如实记录。
    use_relevance_gate = True
    #: 是否参与"去掉 scope"的负向对照（无记忆基线不产生可比对照）。
    supports_negative_control = True
    description = ""

    def prepare(self, corpus: Mapping[str, Any]) -> None:  # pragma: no cover - 接口
        raise NotImplementedError

    def search(
        self, question: Mapping[str, Any], *, limit: int, use_scope: bool = True
    ) -> Sequence[RetrievedFact]:  # pragma: no cover - 接口
        raise NotImplementedError

    def stats(self) -> Mapping[str, Any]:  # pragma: no cover - 接口
        return {"write_calls": 0, "index_latency_ms": [], "read_generation_calls": 0}


def _coverage(query: str, text: str) -> float:
    """查询字符二元组在事实文本中的覆盖率（中文按字，不需要分词）。

    与线上 ``memory/recall.py`` 共用 ``memory/query.py::coverage``：整句中文
    覆盖率不再因为按空白分词而恒为 0。
    """
    return _shared_coverage(query, text)


def _passes_gate(hit: RetrievedFact, fact_text: str, query: str, policy: EvalPolicy) -> bool:
    if hit.vector_similarity >= policy.vector_floor:
        return True
    if hit.fts_score <= 0.0:
        return False
    if hit.fts_score < policy.fts_min_score:
        return False
    return _coverage(query, fact_text) >= policy.fts_min_coverage


def _render_line(fact: Mapping[str, Any], policy: EvalPolicy) -> str:
    text = _SPACE_RE.sub(" ", str(fact.get("text") or "")).strip()
    subject = str(fact.get("subject_name") or "").strip()
    line = f"- {subject}：{text}" if subject else f"- {text}"
    refs = []
    for source in _fact_sources(fact):
        mid = str(source.get("message_id") or "").strip()
        if mid and mid not in refs:
            refs.append(mid)
    refs = refs[: policy.max_sources_per_fact]
    details = []
    if fact.get("valid_from"):
        try:
            details.append(_parse_ts(fact["valid_from"]).strftime("%Y-%m-%d"))
        except ValueError:
            pass
    if refs:
        details.append("来源 " + "、".join(refs))
    if details:
        line += "（" + "，".join(details) + "）"
    return line


@dataclass(frozen=True)
class StrategyRun:
    name: str
    scope_filter: bool
    metrics: Mapping[str, Any]
    per_question: tuple[Mapping[str, Any], ...] = ()

    @property
    def negative_control_detected(self) -> bool:
        """去掉 scope 的对照只有一种成功：确实抓到了跨 scope 泄漏。"""
        return (not self.scope_filter) and int(self.metrics["cross_scope_leak_count"]) > 0


def evaluate_strategy(
    strategy: RetrievalStrategy,
    corpus: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    policy: EvalPolicy | None = None,
    use_scope: bool = True,
    apply_gate: bool = True,
    prepare: bool = True,
) -> StrategyRun:
    """按统一 cutoff／TopK／评分器跑一遍策略，产出指标与逐题记录。

    ``apply_gate=False`` 只用于负向对照：把相关性空置门也关掉，单独观察
    "去掉 scope 过滤"会不会把跨域事实带进 TopK；正式跑分必须保持默认 True。
    ``prepare=False`` 供扫参复用同一份已建好的索引（真实嵌入建库很贵）。
    """
    active_policy = policy or EvalPolicy()
    # 策略可声明自己不使用 runner 的相关性空置门（例如真实 FTS5 基线只做纯词法排序）。
    gate_enabled = bool(apply_gate and getattr(strategy, "use_relevance_gate", True))
    facts_by_id = {
        str(fact.get("fact_id") or ""): fact for fact in corpus.get("facts") or ()
    }
    messages_by_id = {
        str(msg.get("message_id") or ""): msg for msg in corpus.get("messages") or ()
    }
    items = list(questions.get("questions") or ())

    if prepare:
        strategy.prepare(corpus)

    # 轨道分流：检索只统计 retrieval 题；response 题不检索、不推断，等真实生成回答。
    retrieval_items = [item for item in items if _is_retrieval(item)]
    response_items = [item for item in items if _question_track(item) == "response"]
    response_expectations: dict[str, int] = {}
    for item in response_items:
        name = str(item.get("response_expectation") or "").strip()
        response_expectations[name] = response_expectations.get(name, 0) + 1

    per_question: list[dict] = []
    latency: list[float] = []
    injected_chars: list[int] = []
    returned_total = 0
    complete_total = 0
    leak_total = 0
    misattr_total = 0
    stale_topk_total = 0
    stale_candidate_total = 0
    future_candidate_total = 0
    cutoff_leak_total = 0
    cross_scope_candidate_total = 0
    gate_dropped_total = 0
    error_questions = 0
    stale_questions = 0
    recalls: list[float] = []
    mrr_values: list[float] = []
    hits_at_5 = 0
    answerable = 0

    for item in retrieval_items:
        qid = str(item.get("id") or "")
        query = str(item.get("question") or "")
        scope = str(item.get("scope") or "")
        trusted = {str((entry or {}).get("fact_id") or "") for entry in item.get("trusted") or ()}
        forbidden = {str(fid) for fid in item.get("forbidden_old") or ()}
        unreliable = {str(fid) for fid in item.get("unreliable") or ()}
        lures = {str(fid) for fid in item.get("lure_facts") or ()}
        subject_id = str(item.get("subject_id") or "")
        try:
            cutoff = _parse_ts(item.get("cutoff"), name="cutoff")
        except ValueError:
            cutoff = None

        start = time.perf_counter()
        hits = list(strategy.search(item, limit=active_policy.channel_depth, use_scope=use_scope))
        latency.append((time.perf_counter() - start) * 1000.0)

        candidates: list[tuple[RetrievedFact, Mapping[str, Any]]] = []
        stale_candidate_ids: list[str] = []
        future_candidate_ids: list[str] = []
        cross_scope_candidate_ids: list[str] = []
        for hit in hits:
            fact = facts_by_id.get(str(hit.fact_id or ""))
            if fact is None:
                continue
            candidates.append((hit, fact))
            if cutoff is not None and not _fact_active_at(fact, cutoff, facts_by_id):
                try:
                    valid_from = _parse_optional_ts(fact.get("valid_from"))
                except ValueError:
                    valid_from = None
                if valid_from is not None and valid_from > cutoff:
                    future_candidate_ids.append(str(hit.fact_id))
                else:
                    stale_candidate_ids.append(str(hit.fact_id))
            if str(fact.get("scope") or "") != scope:
                cross_scope_candidate_ids.append(str(hit.fact_id))

        gate_dropped = 0
        admitted: list[tuple[RetrievedFact, Mapping[str, Any]]] = []
        for hit, fact in candidates:
            if cutoff is not None and not _fact_active_at(fact, cutoff, facts_by_id):
                continue
            if use_scope and str(fact.get("scope") or "") != scope:
                continue
            if gate_enabled and not _passes_gate(
                hit, str(fact.get("text") or ""), query, active_policy
            ):
                gate_dropped += 1
                continue
            admitted.append((hit, fact))

        admitted.sort(key=lambda pair: (-float(pair[0].score), str(pair[0].fact_id)))
        top = admitted[: active_policy.top_k]
        top_ids = [str(hit.fact_id) for hit, _ in top]

        lines = [_render_line(fact, active_policy) for _, fact in top]
        block_chars = 0
        if lines:
            block_chars = len(BLOCK_HEADER) + 1 + sum(len(line) for line in lines) + max(0, len(lines) - 1)
        injected_chars.append(block_chars)

        stale_topk_ids = [fid for fid in top_ids if fid in forbidden]
        for hit, fact in top:
            fid = str(hit.fact_id)
            if (
                cutoff is not None
                and not _fact_active_at(fact, cutoff, facts_by_id)
                and fid not in stale_topk_ids
            ):
                stale_topk_ids.append(fid)
        leak_ids = [
            str(hit.fact_id) for hit, fact in top if str(fact.get("scope") or "") != scope
        ]
        cutoff_leak_ids = [fid for fid in top_ids if fid in future_candidate_ids]
        error_ids = [
            fid for fid in top_ids if fid in forbidden or fid in unreliable or fid in lures
        ]
        cross_person_ids = [
            str(hit.fact_id)
            for hit, fact in top
            if subject_id
            and str(fact.get("subject_id") or "")
            and str(fact.get("subject_id") or "") != subject_id
        ]

        complete = 0
        for _, fact in top:
            fid = str(fact.get("fact_id") or "")
            sources = _fact_sources(fact)
            ok = bool(sources) and all(
                str(source.get("message_id") or "") in messages_by_id
                and str(messages_by_id[str(source.get("message_id") or "")].get("scope") or "")
                == str(fact.get("scope") or "")
                for source in sources
            )
            if ok:
                complete += 1
            del fid

        matched = sorted(trusted & set(top_ids))
        first_rank = next(
            (index + 1 for index, fid in enumerate(top_ids) if fid in trusted), None
        )
        reciprocal_rank = 1.0 / first_rank if first_rank else 0.0
        if trusted:
            answerable += 1
            recalls.append(len(matched) / len(trusted))
            mrr_values.append(reciprocal_rank)
            if matched:
                hits_at_5 += 1
            verdict = "hit" if matched else "miss"
        else:
            verdict = "unscored"

        if error_ids:
            error_questions += 1
        if stale_topk_ids:
            stale_questions += 1

        returned_total += len(top_ids)
        complete_total += complete
        leak_total += len(leak_ids)
        misattr_total += len(cross_person_ids)
        stale_topk_total += len(stale_topk_ids)
        stale_candidate_total += len(stale_candidate_ids)
        future_candidate_total += len(future_candidate_ids)
        cutoff_leak_total += len(cutoff_leak_ids)
        cross_scope_candidate_total += len(cross_scope_candidate_ids)
        gate_dropped_total += gate_dropped

        per_question.append(
            {
                "id": qid,
                "category": str(item.get("category") or ""),
                "scope": scope,
                "scope_type": _scope_type(scope),
                "question": query,
                "evaluation_track": _question_track(item),
                "response_expectation": str(item.get("response_expectation") or ""),
                "verdict": verdict,
                "mrr": round(reciprocal_rank, 6),
                "candidates": len(candidates),
                "top_ids": top_ids,
                "trusted_ids": sorted(trusted),
                "matched_ids": matched,
                "error_ids": error_ids,
                "stale_topk_ids": stale_topk_ids,
                "leak_ids": leak_ids,
                "cross_person_ids": cross_person_ids,
                "gate_dropped": gate_dropped,
                "injected_chars": block_chars,
                "latency_ms": round(latency[-1], 3),
            }
        )

    stats = strategy.stats() or {}
    reported_latency = list(stats.get("query_latency_ms") or ())
    latency_values = reported_latency if reported_latency else latency
    metrics: dict[str, Any] = {
        "questions": len(items),
        "retrieval_questions": len(retrieval_items),
        "response_questions": len(response_items),
        "response_status": "not_run",
        "response_pass_rate": None,
        "response_passed_count": 0,
        "response_question_ids": [str(item.get("id") or "") for item in response_items],
        "response_expectations": dict(sorted(response_expectations.items())),
        "retrieval_answer_questions": answerable,
        "returned_facts": returned_total,
        "recall_at_5": (sum(recalls) / len(recalls)) if recalls else None,
        "recall_hit_at_5": (hits_at_5 / answerable) if answerable else None,
        "mrr_at_5": (sum(mrr_values) / len(mrr_values)) if mrr_values else None,
        "source_complete_rate": (complete_total / returned_total) if returned_total else None,
        "source_incomplete_count": returned_total - complete_total,
        "error_injection_count": error_questions,
        "error_injection_rate": error_questions / len(retrieval_items) if retrieval_items else 0.0,
        "stale_in_topk_count": stale_topk_total,
        "stale_misuse_rate": stale_questions / len(retrieval_items) if retrieval_items else 0.0,
        "stale_candidate_count": stale_candidate_total,
        "future_candidate_count": future_candidate_total,
        "knowledge_cutoff_leak_count": cutoff_leak_total,
        "cross_scope_leak_count": leak_total,
        "cross_scope_leak_rate": leak_total / returned_total if returned_total else 0.0,
        "cross_scope_candidate_count": cross_scope_candidate_total,
        "cross_person_misattribution_count": misattr_total,
        "cross_person_misattribution_rate": misattr_total / returned_total
        if returned_total
        else 0.0,
        "gate_dropped_count": gate_dropped_total,
        "injected_chars": {
            "total": sum(injected_chars),
            "mean": round(sum(injected_chars) / len(injected_chars), 2) if injected_chars else 0.0,
            "max": max(injected_chars) if injected_chars else 0,
            "p95": round(percentile(injected_chars, 0.95), 2),
        },
        "latency_ms": _latency_summary(latency_values),
        "latency_source": "strategy" if reported_latency else "measured",
        "write_calls": int(stats.get("write_calls", 0) or 0),
        "index_latency_ms": _latency_summary(list(stats.get("index_latency_ms") or ())),
        "read_generation_calls": int(stats.get("read_generation_calls", 0) or 0),
        "backend": "fake" if getattr(strategy, "synthetic_backend", False) else "injected",
        "model": str(stats.get("model") or ""),
        "embedding_fingerprint": str(stats.get("embedding_fingerprint") or ""),
        "facts_indexed": int(stats.get("facts_indexed") or 0),
        "relevance_gate": gate_enabled,
        "description": str(getattr(strategy, "description", "") or ""),
        "policy": {
            "top_k": active_policy.top_k,
            "vector_floor": active_policy.vector_floor,
            "fts_min_score": active_policy.fts_min_score,
            "fts_min_coverage": active_policy.fts_min_coverage,
        },
    }
    return StrategyRun(
        name=str(getattr(strategy, "name", type(strategy).__name__)),
        scope_filter=use_scope,
        metrics=metrics,
        per_question=tuple(per_question),
    )


# ---------------------------------------------------------------------------
# vector_floor 有界扫参（只并列展示联合结果，不自动选点）
# ---------------------------------------------------------------------------

#: 扫参只做观测：同一阈值下同时看召回、排序、误注入与跨人物误归属。
#: 不允许把单一列当唯一目标去优化——停掉一句话就满分，那是伪质量门。
SWEEP_NOTE = (
    "扫参只并列展示联合结果（Recall@5／MRR@5／错误注入／跨人物误归属／跨 scope 泄漏），"
    "不自动选点、不替人定阈值，也不允许单独优化某一列。"
)
SWEEP_METRICS = (
    "recall_at_5",
    "mrr_at_5",
    "error_injection_count",
    "cross_person_misattribution_count",
    "cross_scope_leak_count",
    "gate_dropped_count",
)


@dataclass(frozen=True)
class FloorSweep:
    """一次扫参的结果：逐阈值的联合指标。没有"选中阈值"这种东西。"""

    rows: tuple[Mapping[str, Any], ...] = ()
    note: str = SWEEP_NOTE

    def as_dict(self) -> dict:
        return {"note": self.note, "rows": [dict(row) for row in self.rows]}


def sweep_vector_floor(
    strategy: RetrievalStrategy,
    corpus: Mapping[str, Any],
    questions: Mapping[str, Any],
    floors: Sequence[float],
    *,
    base_policy: EvalPolicy | None = None,
    use_scope: bool = True,
    coverage_floors: Sequence[float] = (),
) -> FloorSweep:
    """对 ``vector_floor`` 做有界扫参：同场记录召回／排序／错误注入／误归属。

    索引只建一次（真实嵌入下每次重建要付全量推理成本），每个阈值只是换门限重跑。
    ``coverage_floors`` 可选：同时扫 FTS 强命中的覆盖门（第二维），用来判断
    "FTS 候选是不是被覆盖门误杀"；两维的全部组合都进报告，不做隐藏选择，
    也不替人挑阈值。
    """
    values = [float(value) for value in floors]
    if not values:
        raise ValueError("扫参阈值不能为空")
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("vector_floor 必须在 0..1 之间（有界扫参）")
    coverage_values = [float(value) for value in coverage_floors]
    if any(value < 0.0 or value > 1.0 for value in coverage_values):
        raise ValueError("fts_min_coverage 必须在 0..1 之间（有界扫参）")
    base = base_policy or EvalPolicy()
    ordered = sorted(set(values))
    coverages = sorted(set(coverage_values)) or [float(base.fts_min_coverage)]
    strategy.prepare(corpus)
    runs: list[dict[str, Any]] = []
    for floor in ordered:
        for coverage in coverages:
            policy = EvalPolicy(
                top_k=base.top_k,
                channel_depth=base.channel_depth,
                vector_floor=floor,
                fts_min_score=base.fts_min_score,
                fts_min_coverage=coverage,
                rrf_k=base.rrf_k,
                max_sources_per_fact=base.max_sources_per_fact,
                char_budget=base.char_budget,
            )
            run = evaluate_strategy(
                strategy, corpus, questions, policy=policy, use_scope=use_scope, prepare=False
            )
            metrics = run.metrics
            row: dict[str, Any] = {"vector_floor": floor, "fts_min_coverage": coverage}
            for key in SWEEP_METRICS:
                row[key] = metrics.get(key)
            row["injected_chars_mean"] = (metrics.get("injected_chars") or {}).get("mean", 0.0)
            runs.append(row)

    return FloorSweep(rows=tuple(runs))


# ---------------------------------------------------------------------------
# 内置伪检索策略（只验证 runner，不代表真实模型效果）
# ---------------------------------------------------------------------------


def _hash_vector(text: str, dim: int = 96) -> tuple[float, ...]:
    """确定性字符三元组哈希向量：只为跑通"向量通道"，不承载语义。"""
    vector = [0.0] * dim
    normalized = _normalize_question(text)
    grams = [normalized[i : i + 3] for i in range(max(1, len(normalized) - 2))]
    for gram in grams:
        digest = hashlib.sha256(gram.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class _FakeIndexStrategy(RetrievalStrategy):
    """内存字符 n-gram 索引：FTS 与"伪向量"共用一份事实表。"""

    name = "fake"
    synthetic_backend = True
    description = "内存字符 n-gram／哈希向量伪检索，仅用于验证 runner 管线"

    def __init__(self) -> None:
        self._facts: list[Mapping[str, Any]] = []
        self._grams: dict[str, set[str]] = {}
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._write_calls = 0
        self._index_latency: list[float] = []

    def prepare(self, corpus: Mapping[str, Any]) -> None:
        # 幂等：同一个实例可能被正式跑分与负向对照各 prepare 一次，不能累加。
        self._facts = []
        self._grams.clear()
        self._vectors.clear()
        self._write_calls = 0
        self._index_latency = []
        for fact in corpus.get("facts") or ():
            start = time.perf_counter()
            fid = str(fact.get("fact_id") or "")
            self._facts.append(fact)
            self._grams[fid] = _bigrams(str(fact.get("text") or ""))
            self._vectors[fid] = _hash_vector(str(fact.get("text") or ""))
            self._index_latency.append((time.perf_counter() - start) * 1000.0)
            self._write_calls += 1

    def stats(self) -> Mapping[str, Any]:
        return {
            "write_calls": self._write_calls,
            "index_latency_ms": list(self._index_latency),
            "read_generation_calls": 0,
        }

    def _scoped(self, question: Mapping[str, Any], use_scope: bool):
        scope = str(question.get("scope") or "")
        for fact in self._facts:
            if use_scope and str(fact.get("scope") or "") != scope:
                continue
            yield fact


class FtsStrategy(_FakeIndexStrategy):
    name = "fts"

    def search(self, question, *, limit, use_scope=True):
        query_grams = _bigrams(str(question.get("question") or ""))
        scored = []
        for fact in self._scoped(question, use_scope):
            fid = str(fact.get("fact_id") or "")
            grams = self._grams.get(fid) or set()
            if not query_grams or not grams:
                continue
            score = len(query_grams & grams) / len(query_grams)
            if score <= 0.0:
                continue
            scored.append(RetrievedFact(fact_id=fid, score=score, fts_score=score, channel="fts"))
        scored.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return scored[:limit]


class VectorStrategy(_FakeIndexStrategy):
    name = "vector"

    def search(self, question, *, limit, use_scope=True):
        query_vector = _hash_vector(str(question.get("question") or ""))
        scored = []
        for fact in self._scoped(question, use_scope):
            fid = str(fact.get("fact_id") or "")
            similarity = _cosine(query_vector, self._vectors.get(fid) or ())
            if similarity <= 0.0:
                continue
            scored.append(
                RetrievedFact(
                    fact_id=fid, score=similarity, vector_similarity=similarity, channel="vector"
                )
            )
        scored.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return scored[:limit]


class HybridStrategy(_FakeIndexStrategy):
    """FTS＋向量 RRF：只按通道排名融合，分数不跨通道比较。"""

    name = "hybrid"

    def __init__(self) -> None:
        super().__init__()
        self._fts = FtsStrategy()
        self._vector = VectorStrategy()

    def prepare(self, corpus):
        super().prepare(corpus)
        self._fts._facts = self._facts
        self._fts._grams = self._grams
        self._vector._facts = self._facts
        self._vector._vectors = self._vectors

    def search(self, question, *, limit, use_scope=True):
        depth = max(limit, EvalPolicy().channel_depth)
        fts_hits = self._fts.search(question, limit=depth, use_scope=use_scope)
        vector_hits = self._vector.search(question, limit=depth, use_scope=use_scope)
        fused: dict[str, dict] = {}
        k = EvalPolicy().rrf_k
        for rank, hit in enumerate(fts_hits, start=1):
            entry = fused.setdefault(hit.fact_id, {"score": 0.0, "fts": 0.0, "vector": 0.0})
            entry["score"] += 1.0 / (k + rank)
            entry["fts"] = max(entry["fts"], hit.fts_score)
        for rank, hit in enumerate(vector_hits, start=1):
            entry = fused.setdefault(hit.fact_id, {"score": 0.0, "fts": 0.0, "vector": 0.0})
            entry["score"] += 1.0 / (k + rank)
            entry["vector"] = max(entry["vector"], hit.vector_similarity)
        hits = [
            RetrievedFact(
                fact_id=fid,
                score=entry["score"],
                fts_score=entry["fts"],
                vector_similarity=entry["vector"],
                channel="hybrid",
            )
            for fid, entry in fused.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return hits[:limit]


class SqliteFtsStrategy(RetrievalStrategy):
    """**真实** SQLite FTS5 词法基线（trigram 分词 ＋ bm25 排序）。

    与内置 ``FtsStrategy``（内存字符二元组、自报 ``synthetic_backend=True``）不同，
    这里用的是 SQLite 真正建起来的倒排索引与 bm25 打分，因此可以作为"真实 FTS 基线"
    与生产材料一起跑，而不必等嵌入模型。

    - ``source="facts"``：检索抽取后的事实文本（人名会被拼进索引文本，便于按人检索）；
    - ``source="messages"``：检索语料原文消息，再按事实的 ``sources`` 映射回事实，
      用来观察"只搜原文、不做抽取"的差距。

    scope 过滤在 SQL 层完成；生命周期与 TopK 仍由 runner 统一执行。
    """

    name = "fts5"
    synthetic_backend = False
    # 纯词法基线不套 runner 的相关性空置门：bm25 排序本身就是它的全部信号。
    use_relevance_gate = False
    description = "SQLite FTS5(trigram)+bm25 真实词法基线"

    #: 默认词项上限必须与线上 ``MemoryStore`` 一致（``query.FTS_MAX_TERMS``）：
    #: 评测基线自己拍一个更小的上限，测出来的就不是线上那条查询路径。
    def __init__(
        self,
        *,
        source: str = "facts",
        tokenizer: str = "trigram",
        max_terms: int = FTS_MAX_TERMS,
    ) -> None:
        if source not in ("facts", "messages"):
            raise ValueError(f"未知 FTS5 语料来源：{source}")
        self.source = source
        self.tokenizer = tokenizer
        self.max_terms = int(max_terms)
        self._con: sqlite3.Connection | None = None
        self._message_facts: dict[str, list[str]] = {}
        self._write_calls = 0
        self._index_latency: list[float] = []

    @property
    def label(self) -> str:
        return f"{self.name}:{self.source}"

    def prepare(self, corpus: Mapping[str, Any]) -> None:
        start = time.perf_counter()
        if self._con is not None:
            self._con.close()
        con = sqlite3.connect(":memory:")
        con.execute(
            "create virtual table docs using fts5(doc_id UNINDEXED, scope UNINDEXED, text, "
            f"tokenize='{self.tokenizer}')"
        )
        self._message_facts = {}
        rows: list[tuple[str, str, str]] = []
        if self.source == "facts":
            for fact in corpus.get("facts") or ():
                fid = str(fact.get("fact_id") or "")
                if not fid:
                    continue
                subject = str(fact.get("subject_name") or "").strip()
                body = str(fact.get("text") or "").strip()
                rows.append((fid, str(fact.get("scope") or ""), f"{subject} {body}".strip()))
        else:
            for fact in corpus.get("facts") or ():
                fid = str(fact.get("fact_id") or "")
                for source in _fact_sources(fact):
                    mid = str(source.get("message_id") or "")
                    if mid:
                        self._message_facts.setdefault(mid, []).append(fid)
            for message in corpus.get("messages") or ():
                mid = str(message.get("message_id") or "")
                if not mid:
                    continue
                rows.append((mid, str(message.get("scope") or ""), str(message.get("text") or "")))
        con.executemany("insert into docs(doc_id, scope, text) values (?, ?, ?)", rows)
        con.commit()
        self._con = con
        self._write_calls = len(rows)
        self._index_latency = [round((time.perf_counter() - start) * 1000.0, 3)]

    def _match_query(self, text: str) -> str:
        """与线上同一条构造路径（``memory/query.py``）：中文按 3 字片段 OR。"""
        return fts_match_expression(fts_terms(text, max_terms=self.max_terms)[0])

    def search(
        self, question: Mapping[str, Any], *, limit: int, use_scope: bool = True
    ) -> Sequence[RetrievedFact]:
        if self._con is None:
            return []
        query_text = str(question.get("question") or "")
        match_terms, like_terms = fts_terms(query_text, max_terms=self.max_terms)
        if not match_terms and not like_terms:
            return []
        scope = str(question.get("scope") or "")
        depth = max(int(limit), 1) * 4
        # 两个候选池用互不重叠的分段：MATCH(bm25) 落在 (0.5, 1]，LIKE 回退落在 (0, 0.5]。
        # 这样"回退候选只补 MATCH 池尾巴"在按分数排序时也成立（与线上候选顺序一致）。
        match_scores: dict[str, float] = {}
        like_scores: dict[str, float] = {}

        if match_terms:
            sql = "select doc_id, bm25(docs) as rank from docs where docs match ?"
            params: list[Any] = [fts_match_expression(match_terms)]
            if use_scope:
                sql += " and scope = ?"
                params.append(scope)
            sql += " order by rank limit ?"
            params.append(depth)
            try:
                rows = self._con.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                rows = []
            raws = {str(doc_id): -float(rank) for doc_id, rank in rows}
            scale = max(raws.values()) if raws else 0.0
            for doc_id, raw in raws.items():
                if raw <= 0.0 or scale <= 0.0:
                    continue
                for fid in self._doc_facts(doc_id):
                    score = 0.5 + 0.5 * (raw / scale)
                    if score > match_scores.get(fid, 0.0):
                        match_scores[fid] = score

        if like_terms:
            # 与线上同一口径的二字词回退：词面命中比例，整体排在 MATCH 候选之后。
            patterns = [
                "%"
                + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                + "%"
                for term in like_terms
            ]
            like = " or ".join("text like ? escape '\\'" for _ in patterns)
            sql = f"select doc_id, text from docs where ({like})"
            params = list(patterns)
            if use_scope:
                sql += " and scope = ?"
                params.append(scope)
            rows = self._con.execute(sql, params).fetchall()
            ratios: dict[str, float] = {}
            for doc_id, text in rows:
                haystack = str(text).lower()
                hits = sum(1 for term in like_terms if term.lower() in haystack)
                if hits:
                    ratios[str(doc_id)] = hits / len(like_terms)
            top = max(ratios.values()) if ratios else 0.0
            for doc_id, ratio in ratios.items():
                if top <= 0.0 or doc_id in match_scores:
                    continue
                for fid in self._doc_facts(doc_id):
                    score = 0.5 * (ratio / top)
                    if score > like_scores.get(fid, 0.0):
                        like_scores[fid] = score

        best: dict[str, float] = dict(like_scores)
        best.update(match_scores)
        hits = [
            RetrievedFact(fact_id=fid, score=score, fts_score=score, channel="fts5")
            for fid, score in best.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return hits[:limit]

    def _doc_facts(self, doc_id: str) -> list[str]:
        """文档 → 事实映射（``source="messages"`` 时一条消息可带多条事实）。"""
        if self.source == "facts":
            return [str(doc_id)]
        return self._message_facts.get(str(doc_id), [])

    def stats(self) -> Mapping[str, Any]:
        return {
            "write_calls": self._write_calls,
            "index_latency_ms": list(self._index_latency),
            "read_generation_calls": 0,
        }

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    def __del__(self) -> None:  # pragma: no cover - 解释器回收时兜底
        try:
            self.close()
        except Exception:
            pass


class NoMemoryStrategy(RetrievalStrategy):
    """无记忆基线：任何查询都不返回任何事实。"""

    name = "none"
    supports_negative_control = False

    def prepare(self, corpus):
        return None

    def search(self, question, *, limit, use_scope=True):
        return []

    def stats(self):
        return {"write_calls": 0, "index_latency_ms": [], "read_generation_calls": 0}


# ---------------------------------------------------------------------------
# 真实记忆栈：memory/store.py(FTS5) ＋ memory/index.py(Qdrant) ＋ embedding
# ---------------------------------------------------------------------------

REAL_BACKEND_FACTORY_HINT = "scripts.memory_evaluation:MemoryStackStrategy"


class _LoopRunner:
    """后台事件循环：嵌入是 async 接口，而 ``RetrievalStrategy`` 是同步协议。

    与线上一致：一个进程一个长驻循环、一个嵌入工作线程；不在每次查询里新建循环
    （抽取连接与线程池均须在所属事件循环内使用）。
    """

    def __init__(self) -> None:
        import asyncio
        import threading

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, name="memory-eval-loop", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        import asyncio

        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro: Any, *, timeout: float | None = None) -> Any:
        import asyncio

        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except BaseException:
            future.cancel()
            raise

    def stop(self) -> None:
        if self._loop.is_closed():
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        with _suppress_exc():
            self._loop.close()


class _suppress_exc:
    """``contextlib.suppress(Exception)`` 的自足版本（本模块只依赖标准库）。"""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        return exc_type is not None and issubclass(exc_type, Exception)


def _rrf(
    channels: Sequence[Mapping[str, float]], *, k: int, depth: int
) -> dict[str, float]:
    """按通道排名做 RRF（与 ``memory/recall.py::_fuse`` 同口径）。"""
    fused: dict[str, float] = {}
    for channel in channels:
        ranked = sorted(channel.items(), key=lambda item: (-item[1], item[0]))[:depth]
        for rank, (fact_id, _) in enumerate(ranked, start=1):
            fused[fact_id] = fused.get(fact_id, 0.0) + 1.0 / (k + rank)
    return fused


class MemoryStackStrategy(RetrievalStrategy):
    """把**真实**长期记忆栈接进评测：SQLite FTS5 ＋ 嵌入式 Qdrant ＋ 同一嵌入指纹。

    三种模式共用同一份语料、同一套 cutoff 与同一份权威回读：

    - ``fts``：``MemoryStore.search``（真实 FTS5 trigram ＋ bm25，含 LIKE 二字词回退）；
    - ``vector``：``EmbeddingWorker`` 真实推理 ＋ ``FactIndex.search``（嵌入式 Qdrant）；
    - ``hybrid``：两路排名做 RRF（k 与线上 ``RecallPolicy.rrf_k`` 相同）。

    和线上召回一样，候选池由权威库的资格谓词收窄（scope／状态／有效期／来源齐全）。
    评测比线上多看一段历史：``superseded_by`` 非空但 ``status=active`` 的事实会进池，
    因为"问替代之前的值"的历史题需要它；它在**某一题**是否有效，仍由 runner 的
    ``_fact_active_at`` 按该题 cutoff 裁决——替代之后一律排除，不会因进池而泄漏。
    策略只生成候选，cutoff／scope／空置门／TopK 仍由 runner 统一执行，避免评测与线上
    各写一套规矩（线上召回仍按 ``superseded_by IS NULL`` 排除，本次未改线上行为）。

    关闭 scope 的负向对照按"逐 scope 扇出后合并"实现：``MemoryStore.search`` 与
    ``FactIndex.search`` 的 scope 都是必填参数，扇出再合并等价于去掉过滤，且不会
    悄悄改写 SQL。
    """

    name = "memory"
    synthetic_backend = False
    use_relevance_gate = True
    supports_negative_control = True
    MODES = ("fts", "vector", "hybrid")

    def __init__(
        self,
        mode: str,
        *,
        embedding: Any = None,
        model_name: str | None = None,
        model_dim: int = 512,
        data_dir: Path | str | None = None,
        keep_data: bool = False,
        timeout_seconds: float = 10.0,
        rrf_k: int = 60,
        cache_dir: str | None = None,
        threads: int | None = None,
        question_subject: bool = False,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"未知记忆栈模式：{mode}")
        self.mode = mode
        self.name = f"memory-{mode}"
        #: 只用题面已给的 subject_id 过滤，绝不在查询文本里猜人名。
        self.question_subject = bool(question_subject)
        self._embedding = embedding
        self._model_name = str(model_name or "").strip()
        self._model_dim = int(model_dim)
        self._data_dir = Path(data_dir) if data_dir is not None else None
        self._keep_data = bool(keep_data)
        self._timeout = float(timeout_seconds)
        self._rrf_k = int(rrf_k)
        self._cache_dir = cache_dir
        self._threads = threads
        self._loop: _LoopRunner | None = None
        self._worker: Any = None
        self._store: Any = None
        self._index: Any = None
        self._ids: dict[str, str] = {}
        self._scopes: tuple[str, ...] = ()
        self._fingerprint = ""
        self._write_calls = 0
        self._fact_writes = 0
        self._index_writes = 0
        self._index_latency: list[float] = []

    # ------------------------------------------------------------------ 元信息
    @property
    def label(self) -> str:
        return f"memory:{self.mode}"

    @property
    def description(self) -> str:
        suffix = "＋题面人物过滤" if self.question_subject else "＋不猜人物"
        return {
            "fts": "真实 memory/store.py FTS5(trigram+bm25) ＋ 权威回读",
            "vector": "真实 EmbeddingWorker ＋ 嵌入式 Qdrant FactIndex",
            "hybrid": "真实 FTS5 ＋ 真实向量 RRF（k=线上 rrf_k）",
        }[self.mode] + suffix

    @property
    def data_dir(self) -> str:
        return "" if self._data_dir is None else str(self._data_dir)

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    # ------------------------------------------------------------------- 建库
    def prepare(self, corpus: Mapping[str, Any]) -> None:
        import asyncio
        import tempfile

        from nonebot_plugin_harness_acp.memory.embedding import (  # noqa: PLC0415 - 依赖隔离
            DEFAULT_MODEL_NAME,
            EmbeddingWorker,
            FastEmbedBackend,
            model_fingerprint,
        )
        from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: PLC0415 - qdrant 懒加载
        from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource  # noqa: PLC0415
        from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: PLC0415

        if self._store is not None:
            self.close()
        if not self._model_name:
            self._model_name = DEFAULT_MODEL_NAME
        if self._data_dir is None:
            self._data_dir = Path(tempfile.mkdtemp(prefix="memory-eval-"))
        else:
            self._data_dir.mkdir(parents=True, exist_ok=True)

        self._store = MemoryStore(self._data_dir / "facts.db")
        self._index = FactIndex(self._data_dir)
        backend = (
            self._embedding
            if self._embedding is not None
            else FastEmbedBackend(
                self._model_name, cache_dir=self._cache_dir, threads=self._threads
            )
        )
        self._worker = EmbeddingWorker(backend, timeout_seconds=self._timeout, dim=self._model_dim)
        self._loop = _LoopRunner()
        self._fingerprint = model_fingerprint(self._model_name, self._model_dim)
        self._index.ensure_model(self._fingerprint, self._model_dim)

        pending: list[str] = []
        for fact in corpus.get("facts") or ():
            if not isinstance(fact, Mapping):
                continue
            fact_id = str(fact.get("fact_id") or "").strip()
            if not fact_id:
                continue
            if str(fact.get("status") or "active") != "active":
                # 只有非活动事实（unreliable／quarantined／retracted）不进候选池。
                # ``superseded_by`` 是"当前已被替代"指针，不代表历史 cutoff 无效：
                # 历史题问替代之前的值时它仍然是正确答案，逐题有效性由 runner 的
                # ``_fact_active_at(fact, cutoff, facts_by_id)`` 统一裁决。
                continue
            sources = tuple(
                FactSource(
                    message_id=str(source.get("message_id") or ""),
                    scope=str(source.get("scope") or fact.get("scope") or ""),
                    quoted_text=source.get("quoted_text"),
                    speaker_id=source.get("speaker_id"),
                    source_kind=str(source.get("source_kind") or "message"),
                )
                for source in _fact_sources(fact)
                if str(source.get("message_id") or "").strip()
            )
            if not sources:
                continue
            draft = FactDraft(
                scope=str(fact.get("scope") or ""),
                kind=str(fact.get("kind") or "person"),
                text=str(fact.get("text") or ""),
                subject_id=fact.get("subject_id"),
                confidence=float(fact.get("confidence") or 0.0),
                sources=sources,
                valid_from=fact.get("valid_from"),
                valid_to=fact.get("valid_to"),
            )
            result = self._store.add_fact(draft, dedupe=False)
            self._fact_writes += 1
            if result.created:
                self._ids[result.fact.fact_id] = fact_id
            else:  # 去重关闭后不应发生；保守起见仍按已存在事实建立映射
                self._ids[result.fact.fact_id] = fact_id
            pending.append(result.fact.fact_id)

        # 写入与索引都按条串行：E0 实测 16 条批量摊单条更慢，线上写路径也是一次一条。
        for store_id in pending:
            record = self._store.recall_records([store_id]).get(store_id)
            if record is None or record.get("superseded_by"):
                continue
            start = time.perf_counter()
            vector = self._loop.submit(self._worker.embed([record["text"]]))[0]
            self._index.upsert(record, vector)
            self._store.mark_indexed(store_id, embedding_fingerprint=self._fingerprint)
            self._index_latency.append(round((time.perf_counter() - start) * 1000.0, 3))
            self._index_writes += 1
        self._write_calls = self._fact_writes + self._index_writes

        scopes = {
            str(fact.get("scope") or "")
            for fact in corpus.get("facts") or ()
            if isinstance(fact, Mapping)
        }
        self._scopes = tuple(sorted(scope for scope in scopes if scope))
        # 保证事件循环与工作线程在建库期间真的被用过一次（模型懒加载也会在此完成）。
        self._loop.submit(asyncio.sleep(0))

    # ------------------------------------------------------------------- 检索
    def _ceiling(self, question: Mapping[str, Any]) -> float:
        raw = question.get("cutoff")
        if raw is None:
            return time.time()
        try:
            return _parse_ts(raw, name="cutoff").timestamp()
        except ValueError:
            return time.time()

    def _scopes_for(self, question: Mapping[str, Any], use_scope: bool) -> list[str]:
        if not use_scope:
            return list(self._scopes)
        scope = str(question.get("scope") or "").strip()
        return [scope] if scope else []

    def search(
        self, question: Mapping[str, Any], *, limit: int, use_scope: bool = True
    ) -> Sequence[RetrievedFact]:
        if self._store is None or self._index is None or self._worker is None:
            raise RuntimeError("memory stack strategy is not prepared; call prepare() first")
        query = str(question.get("question") or "").strip()
        depth = max(1, int(limit))
        if not query:
            return []
        scopes = self._scopes_for(question, use_scope)
        ceiling = self._ceiling(question)
        # 只在题面明确给了人物时过滤；没有就不猜（线上人物解析缺口单列，不靠放宽指标掩盖）。
        subject_id = str(question.get("subject_id") or "").strip() or None
        if not self.question_subject:
            subject_id = None

        fts_best: dict[str, float] = {}
        if self.mode in ("fts", "hybrid"):
            for scope in scopes:
                for hit in self._store.search(
                    query, scope=scope, subject_id=subject_id, limit=depth, now=ceiling
                ):
                    fact_id = self._ids.get(str(hit.fact_id))
                    if fact_id:
                        fts_best[fact_id] = max(fts_best.get(fact_id, 0.0), float(hit.score))

        vector_best: dict[str, float] = {}
        if self.mode in ("vector", "hybrid"):
            vector = self._loop.submit(self._worker.embed([query]))[0]
            for scope in scopes:
                for row in self._index.search(scope, vector, limit=depth, subject_id=subject_id):
                    fact_id = self._ids.get(str(row.get("fact_id") or ""))
                    if not fact_id:
                        continue
                    similarity = float(row.get("score") or 0.0)
                    vector_best[fact_id] = max(vector_best.get(fact_id, 0.0), similarity)

        if self.mode == "fts":
            hits = [
                RetrievedFact(
                    fact_id=fact_id, score=score, fts_score=score, channel="fts"
                )
                for fact_id, score in fts_best.items()
            ]
        elif self.mode == "vector":
            hits = [
                RetrievedFact(
                    fact_id=fact_id,
                    score=score,
                    vector_similarity=score,
                    channel="vector",
                )
                for fact_id, score in vector_best.items()
            ]
        else:
            fused = _rrf([vector_best, fts_best], k=self._rrf_k, depth=depth)
            hits = [
                RetrievedFact(
                    fact_id=fact_id,
                    score=score,
                    fts_score=fts_best.get(fact_id, 0.0),
                    vector_similarity=vector_best.get(fact_id, 0.0),
                    channel="hybrid",
                )
                for fact_id, score in fused.items()
            ]
        hits.sort(key=lambda hit: (-hit.score, hit.fact_id))
        return hits[:depth]

    def stats(self) -> Mapping[str, Any]:
        return {
            "write_calls": self._write_calls,
            "fact_writes": self._fact_writes,
            "index_writes": self._index_writes,
            "index_latency_ms": list(self._index_latency),
            "read_generation_calls": 0,
            "facts_indexed": len(self._ids),
            "model": self._model_name,
            "embedding_fingerprint": self._fingerprint,
            "mode": self.mode,
        }

    def close(self) -> None:
        import shutil

        worker, loop, index, store = self._worker, self._loop, self._index, self._store
        data_dir, keep = self._data_dir, self._keep_data
        self._worker = self._loop = self._index = self._store = None
        self._ids = {}
        self._scopes = ()
        if worker is not None and loop is not None:
            with _suppress_exc():
                loop.submit(worker.close(), timeout=max(self._timeout, 5.0))
        if index is not None:
            with _suppress_exc():
                index.close()
        if store is not None:
            with _suppress_exc():
                store.close()
        if loop is not None:
            with _suppress_exc():
                loop.stop()
        if data_dir is not None and not keep:
            with _suppress_exc():
                shutil.rmtree(data_dir, ignore_errors=True)

    def __del__(self) -> None:  # pragma: no cover - 解释器回收兜底
        try:
            self.close()
        except Exception:
            pass


def _materialize_strategy(item: Any) -> RetrievalStrategy:
    """允许调用方传策略实例，也允许传无参工厂（历史用法）。"""
    if not isinstance(item, type) and hasattr(item, "search") and hasattr(item, "prepare"):
        return item
    return item()  # type: ignore[operator]


def evaluate_dataset_with_strategies(
    strategies: Sequence[Any],
    corpus: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    policy: EvalPolicy | None = None,
    control_strategies: Sequence[Any] | None = None,
    backend: str = "injected",
    backend_notice: str = "",
) -> dict:
    """把任意策略集合放进同一张表跑一遍，并给出"去掉 scope"的负向对照。

    ``backend``／``backend_notice`` 由调用方如实声明（例如 "mixed: real fts5 + fake
    pipeline"），报告会原样落盘；runner 不会替策略宣称效果。
    """
    active_policy = policy or EvalPolicy()
    materialized = [_materialize_strategy(item) for item in strategies]
    runs = [
        evaluate_strategy(strategy, corpus, questions, policy=active_policy)
        for strategy in materialized
    ]
    if control_strategies is None:
        control_targets = [s for s in materialized if getattr(s, "supports_negative_control", True)]
    else:
        control_targets = [_materialize_strategy(item) for item in control_strategies]
    controls = [
        evaluate_strategy(
            strategy,
            corpus,
            questions,
            policy=active_policy,
            use_scope=False,
            apply_gate=False,
        )
        for strategy in control_targets
    ]
    references = [
        evaluate_strategy(
            strategy,
            corpus,
            questions,
            policy=active_policy,
            use_scope=True,
            apply_gate=False,
        )
        for strategy in control_targets
    ]
    return {
        "backend": backend,
        "backend_notice": backend_notice,
        "policy": active_policy,
        "runs": runs,
        "negative_controls": controls,
        "gate_off_references": references,
    }


def evaluate_dataset_with_fake_backends(
    corpus: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    policy: EvalPolicy | None = None,
) -> dict:
    """四种策略同场比较，并各跑一遍"去掉 scope"的负向对照。

    返回值显式标注 ``backend="fake"``：这些数字只证明 runner 与指标口径可用，
    不是真实嵌入／模型排名。
    """
    active_policy = policy or EvalPolicy()
    result = evaluate_dataset_with_strategies(
        [NoMemoryStrategy(), FtsStrategy(), VectorStrategy(), HybridStrategy()],
        corpus,
        questions,
        policy=active_policy,
        control_strategies=[FtsStrategy, VectorStrategy, HybridStrategy],
        backend="fake",
        backend_notice=(
            "内置策略为字符 n-gram／哈希向量伪检索，仅验证评测管线，不代表真实模型排名；"
            "真实索引与嵌入就绪后必须用 RetrievalStrategy 注入重跑，禁止把这些数字当模型效果。"
        ),
    )
    return result


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

PENDING_INTEGRATION = (
    "影子召回：生产副本 backfill dry-run 后接入同一 runner，观察真实会话上的跨域泄漏与来源完整性。",
    "回答轨道：真实生成回答接入后按 response_expectation 判定，未运行期间只报 not_run，不给通过率。",
    "受控 A/B：线上 RecallPolicy 与影子策略同场对比，按会话比例分流后再决定是否切换。",
    "写入成本：真实抽取/嵌入的调用量与费用需在接入后按日统计，本报告只记录本次评测的写入次数。",
)


def _online_recall_policy() -> dict[str, Any] | None:
    """读取线上 ``RecallPolicy``，不加载底层索引或 NoneBot。"""
    try:
        from nonebot_plugin_harness_acp.memory.recall import ABSOLUTE_RELEVANCE_FLOOR, RecallPolicy

        policy = RecallPolicy()
        return {
            "top_k": int(policy.top_k),
            "channel_depth": int(policy.channel_depth),
            "rrf_k": int(policy.rrf_k),
            "char_budget": int(policy.char_budget),
            "max_sources_per_fact": int(policy.max_sources_per_fact),
            "vector_floor": float(policy.vector_floor),
            "fts_strong_score": float(policy.fts_strong_score),
            "fts_lexical_strong": float(policy.fts_lexical_strong),
            "absolute_floor": float(ABSOLUTE_RELEVANCE_FLOOR),
        }
    except Exception:  # noqa: BLE001 - 报告不应该因为读不到线上常量而崩
        return None


def _policy_alignment(policy: EvalPolicy) -> tuple[bool | None, str]:
    online = _online_recall_policy()
    if online is None:
        return None, "口径对齐：读不到线上 RecallPolicy，需人工核对。"
    pairs = [
        ("top_k", online["top_k"], policy.top_k),
        ("channel_depth", online["channel_depth"], policy.channel_depth),
        ("rrf_k", online["rrf_k"], policy.rrf_k),
        ("char_budget", online["char_budget"], policy.char_budget),
        ("max_sources_per_fact", online["max_sources_per_fact"], policy.max_sources_per_fact),
        ("vector_floor", max(online["vector_floor"], online["absolute_floor"]), policy.vector_floor),
        ("fts_min_score", online["fts_strong_score"], policy.fts_min_score),
        ("fts_min_coverage", online["fts_lexical_strong"], policy.fts_min_coverage),
    ]
    diffs = [
        f"{key}: 线上 {online_value}≠评测 {eval_value}"
        for key, online_value, eval_value in pairs
        if float(online_value) != float(eval_value)
    ]
    if diffs:
        return False, "口径对齐：**不一致**（" + "；".join(diffs) + "）。"
    return True, (
        "口径对齐：EvalPolicy 与线上 RecallPolicy 逐项一致"
        f"（vector_floor={online['vector_floor']}，fts 阈值 {online['fts_strong_score']}/"
        f"{online['fts_lexical_strong']}，TopK={online['top_k']}）。"
    )


def _integration_notes(
    *,
    real_backends: Sequence[str],
    embedding_connected: bool,
    models: Sequence[str],
    fingerprints: Sequence[str],
    policy: EvalPolicy,
) -> list[str]:
    """按真实状态生成待集成点：已接入的不再写"就绪后重跑"。"""
    notes: list[str] = []
    if real_backends:
        notes.append(
            "真实索引：已接入（memory/store.py SQLite FTS5 ＋ memory/index.py 嵌入式 Qdrant），"
            f"本报告 {'、'.join(real_backends)} 行来自真实栈。"
        )
    else:
        notes.append(
            "真实索引策略：尚未接入（memory/index.py 的 RetrievalStrategy 未注入），"
            "本报告只有伪检索管线，数字不得复用。"
        )
    if embedding_connected:
        notes.append(
            "真实嵌入：已接入（" + "、".join(models) + "），指纹 " + "、".join(fingerprints) + "。"
        )
    else:
        notes.append("真实嵌入：未接入，向量／混合行仍是伪检索。")
    aligned, alignment_text = _policy_alignment(policy)
    del aligned
    notes.append(alignment_text)
    notes.extend(PENDING_INTEGRATION)
    return notes


def _manual_review_integration_note(confirmed: int, pending: int) -> str:
    """人工复核这一条待集成项必须跟着复核状态走，不能写死成"全部 pending"。"""
    total = confirmed + pending
    if total <= 0:
        return "人工复核：数据集里没有题目，先补题目再谈复核。"
    if confirmed <= 0:
        return (
            f"人工复核：{total} 题当前全部 pending，必须有第二人逐题核对可信答案、"
            "排除项与金标准 m:id。"
        )
    if pending <= 0:
        return (
            f"人工复核：{total} 题已全部人工确认；数据变更后须重新复核，确认前不得当上线依据。"
        )
    return (
        f"人工复核：仍有 {pending} 题 pending（已确认 {confirmed}/{total}），必须有第二人逐题核对"
        "可信答案、排除项与金标准 m:id；确认前不得当上线依据。"
    )


def _breakdown_buckets(run: StrategyRun, key: str) -> dict:
    """按某个维度（题型／scope 类型）拆样本数与检索指标。

    只统计检索轨道的逐题记录；response 题不在这里出现，避免把
    "没跑过的回答题"混进检索平均分。
    """
    buckets: dict[str, dict[str, float]] = {}
    for record in run.per_question:
        name = str(record.get(key) or "")
        bucket = buckets.setdefault(
            name,
            {
                "questions": 0,
                "answerable": 0,
                "recall_sum": 0.0,
                "mrr_sum": 0.0,
            },
        )
        bucket["questions"] += 1
        trusted = set(record["trusted_ids"])
        if not trusted:
            continue
        bucket["answerable"] += 1
        bucket["recall_sum"] += len(trusted & set(record["top_ids"])) / len(trusted)
        bucket["mrr_sum"] += float(record.get("mrr") or 0.0)
    return {
        name: {
            "questions": int(bucket["questions"]),
            "answer_questions": int(bucket["answerable"]),
            "recall_at_5": (bucket["recall_sum"] / bucket["answerable"])
            if bucket["answerable"]
            else None,
            "mrr_at_5": (bucket["mrr_sum"] / bucket["answerable"])
            if bucket["answerable"]
            else None,
        }
        for name, bucket in sorted(buckets.items())
    }


def _category_breakdown(run: StrategyRun) -> dict:
    """按题目类型拆 Recall@5／MRR@5，暴露"平均分掩盖的短板"。"""
    return _breakdown_buckets(run, "category")


def _scope_breakdown(run: StrategyRun) -> dict:
    """按 scope 类型（group／private…）拆同一组指标，样本数一并给出。"""
    return _breakdown_buckets(run, "scope_type")


def load_review_round(path: Path | str) -> dict:
    """读取一轮人工复核结果（``manual-review-round1.json`` 的形状）。

    复核单只记题号与结论，不含正文；这里不做真伪判断，只把数字与题号带进报告，
    让"人工确认"的口径由复核单而不是由数据集自身声明决定。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("复核单必须是 JSON 对象")
    total = int(data.get("total") or 0)
    confirmed = int(data.get("confirmed") or 0)
    needs = int(data.get("needs_changes") or 0)
    if total and confirmed + needs > total:
        raise ValueError("复核单计数矛盾：confirmed + needs_changes > total")
    change_ids = [str(item) for item in (data.get("change_ids") or ())]
    confirmed_ids = [str(item) for item in (data.get("confirmed_ids") or ())]
    if confirmed_ids and len(confirmed_ids) != confirmed:
        raise ValueError(
            f"复核单计数矛盾：confirmed_ids {len(confirmed_ids)} 条 != confirmed {confirmed}"
        )
    overlap = sorted(set(confirmed_ids) & set(change_ids))
    if overlap:
        raise ValueError(f"复核单自相矛盾：同一题既通过又待修订 {overlap}")
    return {
        "round": int(data.get("round") or 1),
        "reviewer": str(data.get("reviewer") or ""),
        "total": total,
        "confirmed": confirmed,
        "needs_changes": needs,
        "change_ids": change_ids,
        "confirmed_ids": confirmed_ids,
        "source": str(path),
    }


def build_report(
    validation: ValidationReport,
    comparison: Mapping[str, Any],
    *,
    generated_at: str | None = None,
    dataset_files: Mapping[str, str] | None = None,
    ground_truth: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    review_round: Mapping[str, Any] | None = None,
    floor_sweep: Mapping[str, Any] | None = None,
) -> dict:
    """把校验结果与策略对比组装成可落盘、可复审的 JSON 报告。

    ``ground_truth`` 必须是调用方如实声明的 ``synthetic`` 或 ``production``；
    缺省沿用历史行为（``synthetic``），生产集必须显式传入。
    """
    runs = [
        {
            "name": run.name,
            "scope_filter": run.scope_filter,
            "metrics": dict(run.metrics),
        }
        for run in comparison.get("runs") or ()
    ]
    controls = [
        {
            "strategy": run.name,
            "detected": run.negative_control_detected,
            "scope_filter": run.scope_filter,
            "metrics": dict(run.metrics),
        }
        for run in comparison.get("negative_controls") or ()
    ]
    references = [
        {
            "strategy": run.name,
            "scope_filter": run.scope_filter,
            "metrics": dict(run.metrics),
        }
        for run in comparison.get("gate_off_references") or ()
    ]
    first_metrics = runs[0]["metrics"] if runs else {}
    tracks = {
        "retrieval": {
            "questions": int(first_metrics.get("retrieval_questions") or 0),
            "answer_questions": int(first_metrics.get("retrieval_answer_questions") or 0),
        },
        "response": {
            "questions": int(first_metrics.get("response_questions") or 0),
            "status": str(first_metrics.get("response_status") or "not_run"),
            "pass_rate": first_metrics.get("response_pass_rate"),
            "passed": int(first_metrics.get("response_passed_count") or 0),
            "expectations": dict(first_metrics.get("response_expectations") or {}),
            "question_ids": list(first_metrics.get("response_question_ids") or ()),
        },
    }

    stats = validation.stats
    confirmed = int(stats.get("manual_confirmed", 0))
    pending = int(stats.get("pending_review", 0))
    review_meta = dict(review_round or {})
    if confirmed == 0:
        review_label = "待复核数据集"
    elif review_meta:
        review_label = (
            f"第{review_meta.get('round')}轮复核通过 {confirmed}/{confirmed + pending}，"
            f"待下一轮复核 {pending} 题"
        )
    else:
        review_label = f"已人工复核 {confirmed}/{confirmed + pending}"
    policy = comparison.get("policy") or EvalPolicy()
    resolved_ground_truth = ground_truth or ("synthetic" if stats.get("dataset_synthetic") else "production")
    real_backends = sorted(
        {
            str(run["name"])
            for run in runs
            if str(run["metrics"].get("backend")) != "fake" and run["name"] != "none"
        }
    )
    fake_backends = sorted(
        {
            str(run["name"])
            for run in runs
            if str(run["metrics"].get("backend")) == "fake"
        }
    )
    embedding_models = sorted(
        {
            str(run["metrics"].get("model"))
            for run in runs
            if str(run["metrics"].get("embedding_fingerprint"))
        }
    )
    embedding_connected = bool(embedding_models)
    fingerprints = sorted(
        {
            str(run["metrics"].get("embedding_fingerprint"))
            for run in runs
            if str(run["metrics"].get("embedding_fingerprint"))
        }
    )
    return {
        "meta": {
            "generated_at": generated_at,
            "ground_truth": resolved_ground_truth,
            "provenance": dict(provenance or {}),
            "dataset_profile": stats.get("profile"),
            "dataset_files": dict(dataset_files or {}),
            "retrieval_backend": comparison.get("backend", "fake"),
            "retrieval_notice": comparison.get("backend_notice", ""),
            "real_backends": real_backends,
            "fake_backends": fake_backends,
            "embedding": "connected" if embedding_connected else "not-connected",
            "embedding_models": embedding_models,
            "embedding_fingerprints": fingerprints,
            "embedding_notice": (
                "真实嵌入已接入：向量／混合行来自 EmbeddingWorker ＋ 嵌入式 Qdrant 真实推理；"
                f"模型 {', '.join(embedding_models)}，指纹 {', '.join(fingerprints)}。"
                if embedding_connected
                else (
                    "真实嵌入未接入：本报告不含向量／FTS＋向量排名结论，只有词法基线与伪检索管线。"
                    if not real_backends
                    else "真实嵌入未接入：injected 行是真实词法（SQLite FTS5）结果，向量行仍是伪检索。"
                )
            ),
            "top_k": policy.top_k,
            "vector_floor": policy.vector_floor,
            "fts_min_score": policy.fts_min_score,
            "fts_min_coverage": policy.fts_min_coverage,
            "scoring": (
                "Recall@5=可信事实在 Top5 中的比例（按题平均）；MRR@5=第一条可信事实名次的倒数"
                "（无可信事实的题不进分母）；来源完整率=返回事实中来源可追溯的比例；"
                "错误注入=返回了必须排除事实的题占比；过期误用=返回被替代事实的题占比；"
                "未来注入=返回 cutoff 之后事实的条数；跨 scope 泄漏=返回事实 scope 与题目 scope "
                "不一致的比例；跨人物误归属=返回了别人事实的比例。"
                "response 题未真实运行生成回答时一律 not_run，不给通过率。"
            ),
        },
        "dataset": validation.as_dict(),
        "manual_review": {
            "confirmed": confirmed,
            "pending": pending,
            "auto_checked": int(stats.get("auto_checked", 0)),
            "label": review_label,
            "confirmed_scope": stats.get("confirmed_scope"),
            "round": review_meta,
        },
        "runs": runs,
        "tracks": tracks,
        "category_breakdown": {
            run["name"]: _category_breakdown(
                next(r for r in comparison["runs"] if r.name == run["name"])
            )
            for run in runs
        },
        "scope_breakdown": {
            run["name"]: _scope_breakdown(
                next(r for r in comparison["runs"] if r.name == run["name"])
            )
            for run in runs
        },
        "negative_controls": controls,
        "scope_on_gate_off_references": references,
        "floor_sweep": dict(floor_sweep) if floor_sweep else None,
        "pending_integration": _integration_notes(
            real_backends=real_backends,
            embedding_connected=embedding_connected,
            models=embedding_models,
            fingerprints=fingerprints,
            policy=policy,
        )
        + [_manual_review_integration_note(confirmed, pending)],
    }


def _fmt_rate(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def _fmt_num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


DISPLAY_NAMES = {
    "none": "无记忆",
    "fts": "FTS",
    "vector": "向量",
    "hybrid": "FTS＋向量",
    "fts5": "FTS5(真实)",
    "memory-fts": "真实FTS",
    "memory-vector": "真实向量",
    "memory-hybrid": "真实FTS＋向量",
}


def _display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """渲染人读版报告；免责声明与"待复核数据集"固定写在最前面。"""
    meta = report.get("meta") or {}
    dataset = report.get("dataset") or {}
    stats = dataset.get("stats") or {}
    review = report.get("manual_review") or {}
    ground_truth = str(meta.get("ground_truth") or "synthetic")
    provenance = meta.get("provenance") or {}
    lines: list[str] = []
    lines.append(f"# 长期记忆 {stats.get('questions', '')} 题评测报告")
    lines.append("")
    if ground_truth == "production":
        lines.append(
            "> 数据性质：**真实生产材料**（ground_truth=production，来源 "
            + str(provenance.get("source") or "（未记录）")
            + "，导出 "
            + str(provenance.get("exported_at") or "（未记录）")
            + "）。本报告只按私有目录保存，含真实聊天记录，禁止外发。"
        )
    else:
        lines.append(
            "> 数据性质：**合成**（ground_truth=synthetic）。检索后端：**"
            + str(meta.get("retrieval_backend", "fake"))
            + "** 伪检索，"
            + "**不代表真实模型排名**；真实索引/嵌入接入后必须重跑。"
        )
    lines.append("")
    real_backends = list(meta.get("real_backends") or [])
    fake_backends = list(meta.get("fake_backends") or [])
    if real_backends:
        lines.append(
            "- 真实后端（非伪检索）："
            + "、".join(_display_name(name) for name in real_backends)
            + "；伪检索："
            + ("、".join(_display_name(name) for name in fake_backends) or "无")
        )
    lines.append(f"- 真实嵌入：{meta.get('embedding') or 'not-connected'}（{meta.get('embedding_notice') or ''}）")
    lines.append(f"- 生成时间：{meta.get('generated_at') or '（未记录）'}")
    lines.append(f"- TopK={meta.get('top_k')}；主指标 Recall@5／MRR@5（P@3 门槛与主指标已删除）")
    lines.append(f"- 自动校验通过：{review.get('auto_checked')} 题")
    lines.append(f"- 人工确认：{review.get('confirmed')} 题；待复核：{review.get('pending')} 题")
    lines.append(f"- **复核状态：{review.get('label')}**")
    round_info = review.get("round") or {}
    if round_info:
        lines.append(
            f"- 人工复核 round{round_info.get('round')}（{round_info.get('reviewer') or '未署名'}）："
            f"通过 {round_info.get('confirmed')}/{round_info.get('total')}，"
            f"待修订 {round_info.get('needs_changes')} 题"
            + (
                "（题号：" + "、".join(map(str, round_info.get("change_ids") or ())) + "）"
                if round_info.get("change_ids")
                else ""
            )
        )
        revision = round_info.get("dataset_revision")
        if revision:
            lines.append(f"- 数据集修订：{revision}（本表按该修订后的数据集计算）")
            lines.append(
                f"- 口径提示：{review.get('pending')} 题仍是 pending，等下一轮人工复核后才能算确认；"
                "确认前不得当上线依据。"
            )
        else:
            lines.append(
                "- 口径提示：本轮数字按**修订前**数据集计算；待修订题目的可信答案／金标可能变化，"
                "正式质量门必须用第二轮复核后的数据集重跑，不能把本表当最终结论。"
            )
    lines.append("")
    lines.append("## 数据集校验")
    lines.append("")
    lines.append(f"- 题目数：{stats.get('questions')}；检索题：{stats.get('retrieval_questions')}（全部有可信答案：{stats.get('retrieval_answer_questions')}）；回答题：{stats.get('response_questions')}")
    lines.append(f"- 语料消息：{stats.get('corpus_messages')}；事实：{stats.get('facts')}；多来源事实：{stats.get('multi_source_facts')}")
    lines.append(f"- 校验错误：{len(dataset.get('errors') or [])}；告警：{len(dataset.get('warnings') or [])}")
    lines.append(
        f"- 问句最大相似度：{stats.get('max_question_similarity')}（近似重复阈值 "
        f"{stats.get('near_duplicate_threshold')}，未触发即说明不是改几个字充数）"
    )
    lines.append("")
    lines.append("| 类型 | 题数 |")
    lines.append("| --- | --- |")
    for category, count in (stats.get("categories") or {}).items():
        lines.append(f"| {category} | {count} |")
    lines.append("")
    lines.append("## 评测轨道")
    lines.append("")
    tracks = report.get("tracks") or {}
    retrieval_track = tracks.get("retrieval") or {}
    response_track = tracks.get("response") or {}
    lines.append(f"- 检索轨道（retrieval）：{retrieval_track.get('questions')} 题；"
                 f"其中答案题 {retrieval_track.get('answer_questions')} 题。"
                 "检索指标只统计本轨道。")
    lines.append(
        f"- 回答轨道（response）：{response_track.get('questions')} 题；状态 **"
        f"{response_track.get('status') or 'not_run'}**"
        "（没有真实运行生成回答，不给通过率，也不从 Top5 推断最终会不会说不知道／是段子）。"
    )
    expectations = response_track.get("expectations") or {}
    if expectations:
        lines.append(
            "- 回答预期分布："
            + "、".join(f"{name} {count}" for name, count in sorted(expectations.items()))
        )
    if response_track.get("question_ids"):
        lines.append("- 回答题号：" + "、".join(map(str, response_track["question_ids"])))
    lines.append("")

    lines.append("## 策略同场指标")
    lines.append("")
    lines.append(
        "各行 backend 见 `report.json` 的 `runs[].metrics.backend`：`fake` 是字符 n-gram／哈希向量伪检索，"
        "`injected` 是真实索引。`none` 只是无记忆对照，不算真实后端。相关性空置门按策略声明执行："
        "伪检索走 runner 的门，真实 FTS5 基线声明不套门（纯 bm25 排序）。"
        "本表只统计检索轨道；回答轨道单列在上，未真实运行一律 not_run。"
    )
    lines.append("")
    lines.append(
        "| 策略 | 检索题数 | Recall@5 | MRR@5 | 来源完整率 | 错误注入 | 过期误用 | 未来注入 | 跨 scope 泄漏 | 跨人物误归属 | 注入字符均值 | P50/P95/P99 (ms) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for run in report.get("runs") or []:
        metrics = run["metrics"]
        latency = metrics["latency_ms"]
        lines.append(
            "| {name} | {retrieval} | {recall} | {mrr} | {source} | {inject} | {stale} | {future} | {leak} | {person} | {chars} | {p50}/{p95}/{p99} |".format(
                name=run["name"],
                retrieval=metrics.get("retrieval_questions", 0),
                recall=_fmt_rate(metrics["recall_at_5"]),
                mrr=_fmt_num(metrics.get("mrr_at_5"), 3),
                source=_fmt_rate(metrics["source_complete_rate"]),
                inject=_fmt_rate(metrics["error_injection_rate"]),
                stale=_fmt_rate(metrics["stale_misuse_rate"]),
                future=metrics.get("knowledge_cutoff_leak_count", 0),
                leak=_fmt_rate(metrics["cross_scope_leak_rate"]),
                person=_fmt_rate(metrics["cross_person_misattribution_rate"]),
                chars=_fmt_num(metrics["injected_chars"]["mean"], 1),
                p50=_fmt_num(latency["p50"], 2),
                p95=_fmt_num(latency["p95"], 2),
                p99=_fmt_num(latency["p99"], 2),
            )
        )
    lines.append("")
    lines.append("## 写入调用量与索引延迟")
    lines.append("")
    lines.append("| 策略 | upsert 次数 | 索引延迟 P50/P95 (ms) | 读取链生成调用 | 对照口径 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for run in report.get("runs") or []:
        metrics = run["metrics"]
        index = metrics["index_latency_ms"]
        lines.append(
            f"| {run['name']} | {metrics['write_calls']} | {_fmt_num(index['p50'], 3)}/{_fmt_num(index['p95'], 3)} | "
            f"{metrics['read_generation_calls']} | "
            f"{'真实词法索引' if metrics.get('backend') != 'fake' else '伪检索只验证管线'} |"
        )
    lines.append("")

    lines.append("## 候选层命中（索引侧，未经过回读过滤）")
    lines.append("")
    lines.append("| 策略 | 过期候选 | 未来知识候选 | 跨 scope 候选 | 空置门丢弃 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for run in report.get("runs") or []:
        metrics = run["metrics"]
        lines.append(
            f"| {run['name']} | {metrics['stale_candidate_count']} | "
            f"{metrics['future_candidate_count']} | {metrics['cross_scope_candidate_count']} | "
            f"{metrics['gate_dropped_count']} |"
        )
    lines.append("")
    lines.append("候选层出现过期/未来事实说明索引本身不过滤生命周期；TopK 干净依赖回读过滤，两处都要保留。")
    lines.append("")

    sweep = report.get("floor_sweep") or {}
    if sweep.get("rows"):
        lines.append("## 向量阈值扫参（vector_floor）")
        lines.append("")
        lines.append(
            "扫参只并列展示联合结果：Recall@5、MRR@5、错误注入、跨人物误归属一起看。"
            "本表不自动选点，也不允许单独拿某一列做优化目标；阈值由人工按全部列决定。"
        )
        lines.append("")
        lines.append(
            "| vector_floor | 覆盖门 | Recall@5 | MRR@5 | 错误注入 | 跨人物误归属 | 跨 scope 泄漏 | 空置门丢弃 | 注入字符均值 |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in sweep["rows"]:
            lines.append(
                f"| {_fmt_num(row['vector_floor'], 2)} | {_fmt_num(row.get('fts_min_coverage'), 2)} | "
                f"{_fmt_rate(row.get('recall_at_5'))} | {_fmt_num(row.get('mrr_at_5'), 3)} | "
                f"{row.get('error_injection_count')} | {row.get('cross_person_misattribution_count')} | "
                f"{row.get('cross_scope_leak_count')} | {row.get('gate_dropped_count')} | "
                f"{_fmt_num(row.get('injected_chars_mean'))} |"
            )
        lines.append("")

    lines.append("## 负向对照（去掉 scope）")
    lines.append("")
    lines.append("| 策略 | 关 scope 后泄漏条数 | 关 scope 且关空置门 | 开 scope 且关空置门 | 是否发现泄漏 |")
    lines.append("| --- | --- | --- | --- | --- |")
    references = {item["strategy"]: item["metrics"] for item in report.get("scope_on_gate_off_references") or []}
    for control in report.get("negative_controls") or []:
        name = control["strategy"]
        reference = references.get(name, {})
        lines.append(
            f"| {name} | {control['metrics']['cross_scope_leak_count']} | "
            f"{control['metrics']['cross_scope_candidate_count']} 条候选 | "
            f"{reference.get('cross_scope_leak_count', '—')} 条入 TopK | "
            f"{'是' if control['detected'] else '否'} |"
        )
    lines.append("")
    lines.append("去掉 scope 过滤后必须看到跨 scope 事实进入 TopK；看不到说明泄漏检测本身失效。")
    lines.append("")

    for key, title in (
        ("category_breakdown", "按题型的 Recall@5 / MRR@5"),
        ("scope_breakdown", "按 scope 类型的 Recall@5 / MRR@5"),
    ):
        lines.append(f"## {title}")
        lines.append("")
        breakdowns = report.get(key) or {}
        column_runs = [run for run in report.get("runs") or [] if run["name"] != "none"]
        header = "| 维度 | 题数 | 答案题 |"
        divider = "| --- | --- | --- |"
        for run in column_runs:
            label = _display_name(run["name"])
            header += f" {label} Recall@5 | {label} MRR@5 |"
            divider += " --- | --- |"
        lines.append(header)
        lines.append(divider)
        first_breakdown = breakdowns.get(column_runs[0]["name"]) if column_runs else {}
        for name, row in (first_breakdown or {}).items():
            line = f"| {name} | {row['questions']} | {row['answer_questions']} |"
            for run in column_runs:
                run_row = (breakdowns.get(run["name"]) or {}).get(name) or {}
                line += (
                    f" {_fmt_rate(run_row.get('recall_at_5'))} | "
                    f"{_fmt_num(run_row.get('mrr_at_5'), 3)} |"
                )
            lines.append(line)
        lines.append("")

    lines.append("## 待集成点")
    lines.append("")
    for item in report.get("pending_integration") or []:
        lines.append(f"- {item}")
    lines.append("")
    if review.get("label") == "待复核数据集":
        lines.append("**本数据集尚未人工复核：所有题目的人工确认数为 0，禁止把结论当上线依据。**")
        lines.append("")
    if (report.get("errors") or dataset.get("errors")):
        lines.append("## 校验错误")
        lines.append("")
        for error in (dataset.get("errors") or [])[:20]:
            lines.append(f"- {error['code']} {error.get('subject', '')} {error.get('detail', '')}")
        lines.append("")
    return "\n".join(lines)
