"""原子事实契约与抽取流水线（C 段）。

只碰 SQLite 权威库与注入的抽取器；不打开 Qdrant、不加载嵌入模型，也不调用
任何真实生成模型。
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.extract import (  # noqa: E402
    ExtractUnavailable,
    ExtractionContext,
    ExtractionError,
    ExtractionPipeline,
    parse_extraction,
)
from nonebot_plugin_harness_acp.memory.models import (  # noqa: E402
    FactSource,
    FactStatus,
    SummaryStatus,
)
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

SCOPE = "qqtpc:group:1001"
OTHER_SCOPE = "qqtpc:group:2002"
SESSION = "acp-sess-1"
SUMMARY_TEXT = (
    "阿明说他喜欢冰美式，每天一杯。 [m:101]\n"
    "小圆决定周五去杭州出差，住两晚。 [m:102]\n"
)


def src(message_id: str, scope: str = SCOPE) -> FactSource:
    return FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0)


def context(**overrides):
    base = {
        "scope": SCOPE,
        "summary_text": SUMMARY_TEXT,
        "sources": {"m:101": src("m:101"), "m:102": src("m:102")},
        "subjects": frozenset({"u:7", "u:8"}),
    }
    base.update(overrides)
    return ExtractionContext(**base)


def fact(**overrides):
    payload = {
        "text": "阿明喜欢冰美式",
        "kind": "person",
        "subject_id": "u:7",
        "confidence": 0.9,
        "sources": ["m:101"],
        "valid_from": "2026-11-20",
        "relation": {"type": "add"},
    }
    payload.update(overrides)
    return payload


class ParseContractTests(unittest.TestCase):
    def test_valid_payload_becomes_typed_drafts(self) -> None:
        plan = parse_extraction({"facts": [fact()]}, context=context())
        self.assertEqual(plan.rejected, ())
        self.assertEqual(len(plan.facts), 1)
        draft = plan.facts[0].draft
        self.assertEqual(draft.scope, SCOPE)
        self.assertEqual(draft.text, "阿明喜欢冰美式")
        self.assertEqual(draft.kind.value, "person")
        self.assertEqual(draft.subject_id, "u:7")
        self.assertAlmostEqual(draft.confidence, 0.9)
        self.assertEqual([s.message_id for s in draft.sources], ["m:101"])
        self.assertEqual(draft.sources[0].scope, SCOPE)
        self.assertEqual(plan.facts[0].relation, "add")
        self.assertIsNone(plan.facts[0].quarantine_reason)
        self.assertIsNotNone(draft.valid_from)

    def test_json_string_payload_is_accepted_and_bad_json_is_an_error(self) -> None:
        plan = parse_extraction(json.dumps({"facts": [fact()]}), context=context())
        self.assertEqual(len(plan.facts), 1)
        with self.assertRaises(ExtractionError) as ctx:
            parse_extraction("not json", context=context())
        self.assertEqual(ctx.exception.code, "invalid_json")

    def test_enum_confidence_time_and_text_are_validated(self) -> None:
        """字段枚举/置信度/时间非法：整条拒绝，不生成草案。"""
        payload = {
            "facts": [
                fact(kind="rumour"),
                fact(confidence=1.4),
                fact(confidence="high"),
                fact(text="   "),
                fact(valid_from="上周三"),
                fact(relation={"type": "overwrite", "target_fact_id": "f-1"}),
                fact(subject_id="阿明"),
            ]
        }
        plan = parse_extraction(payload, context=context())
        self.assertEqual(plan.facts, ())
        self.assertEqual(
            [item.code for item in plan.rejected],
            [
                "invalid_kind",
                "invalid_confidence",
                "invalid_confidence",
                "empty_text",
                "invalid_time",
                "invalid_relation",
                "invalid_subject",
            ],
        )

    def test_low_confidence_is_rejected_by_policy(self) -> None:
        plan = parse_extraction(
            {"facts": [fact(confidence=0.2)]}, context=context(), min_confidence=0.5
        )
        self.assertEqual(plan.facts, ())
        self.assertEqual(plan.rejected[0].code, "low_confidence")


class SourceValidationTests(unittest.TestCase):
    def test_unknown_message_reference_is_quarantined(self) -> None:
        plan = parse_extraction({"facts": [fact(sources=["m:404"])]}, context=context())
        self.assertEqual(len(plan.facts), 1)
        item = plan.facts[0]
        self.assertEqual(item.quarantine_reason, "unknown_source")
        # 引用被原样保留为证据，但 scope 对不上，权威库必然隔离而不是静默放行。
        self.assertEqual(item.draft.sources[0].message_id, "m:404")
        self.assertNotEqual(item.draft.sources[0].scope, SCOPE)

    def test_cross_scope_reference_is_quarantined(self) -> None:
        ctx = context(sources={"m:101": src("m:101"), "m:102": src("m:102", OTHER_SCOPE)})
        plan = parse_extraction({"facts": [fact(sources=["m:102"])]}, context=ctx)
        self.assertEqual(plan.facts[0].quarantine_reason, "cross_scope_source")
        self.assertEqual(plan.facts[0].draft.sources[0].scope, OTHER_SCOPE)

    def test_missing_sources_are_quarantined_not_dropped(self) -> None:
        plan = parse_extraction({"facts": [fact(sources=[])]}, context=context())
        self.assertEqual(plan.facts[0].quarantine_reason, "no_sources")
        self.assertEqual(plan.facts[0].draft.sources, ())

    def test_quote_that_is_not_in_the_summary_quarantines_the_fact(self) -> None:
        plan = parse_extraction(
            {"facts": [fact(quotes={"m:101": "我每天喝三杯浓缩"})]}, context=context()
        )
        self.assertEqual(plan.facts[0].quarantine_reason, "quote_mismatch")
        self.assertEqual(plan.facts[0].draft.sources, ())

    def test_verified_quote_is_kept_as_source_evidence(self) -> None:
        """通过校验的引用原文要挂到来源上，缓冲过期后仍可追溯。"""
        plan = parse_extraction(
            {"facts": [fact(quotes={"m:101": "喜欢冰美式"})]}, context=context()
        )
        self.assertIsNone(plan.facts[0].quarantine_reason)
        self.assertEqual(plan.facts[0].draft.sources[0].quoted_text, "喜欢冰美式")

    def test_overlong_fact_text_is_rejected(self) -> None:
        plan = parse_extraction({"facts": [fact(text="很" * 400)]}, context=context())
        self.assertEqual(plan.facts, ())
        self.assertEqual(plan.rejected[0].code, "text_too_long")

    def test_unattributable_subject_is_quarantined(self) -> None:
        ctx = context(subjects=frozenset({"u:8"}))
        plan = parse_extraction({"facts": [fact()]}, context=ctx)
        self.assertEqual(plan.facts[0].quarantine_reason, "unknown_subject")

    def test_group_level_fact_without_subject_is_allowed(self) -> None:
        plan = parse_extraction(
            {"facts": [fact(subject_id=None, text="群决定周五团建", kind="group_event")]},
            context=context(),
        )
        self.assertIsNone(plan.facts[0].quarantine_reason)
        self.assertIsNone(plan.facts[0].draft.subject_id)


class FakeExtractor:
    def __init__(self, payload) -> None:
        self.payload = payload
        self.calls: list[tuple[str, str]] = []
        self.fail_with: BaseException | None = None

    async def extract(self, *, summary: str, scope: str):
        self.calls.append((summary, scope))
        if self.fail_with is not None:
            raise self.fail_with
        return self.payload


class PipelineCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def summary(self, content: str = SUMMARY_TEXT):
        result = self.store.record_summary(
            SESSION, 7, logical_scope=SCOPE, content=content,
        )
        return result.summary

    def pipeline(self, payload, **kwargs) -> tuple[ExtractionPipeline, FakeExtractor]:
        extractor = FakeExtractor(payload)
        return (
            ExtractionPipeline(self.store, extractor, clock=lambda: 1_000.0, **kwargs),
            extractor,
        )


class PipelineWriteTests(PipelineCase):
    def test_summary_is_filtered_extracted_and_marked_done(self) -> None:
        """真实流水线：过滤后的文本交给抽取器，事实入库，摘要标 done。"""
        summary = self.summary(
            "<系统通知区域起始>\n后台任务完成\n<系统通知区域结束>\n" + SUMMARY_TEXT
        )
        pipeline, extractor = self.pipeline({"facts": [fact()]})
        report = asyncio.run(pipeline.process(summary))

        self.assertEqual(report.created, 1)
        self.assertEqual(report.quarantined, ())
        self.assertNotIn("后台任务完成", extractor.calls[0][0])
        self.assertIn("阿明说他喜欢冰美式", extractor.calls[0][0])
        self.assertEqual(self.store.get_summary(SESSION, 7).extract_status, SummaryStatus.DONE)
        facts = self.store.list_jobs(kind=None)
        self.assertIsNotNone(facts)

    def test_exact_duplicate_merges_sources_instead_of_duplicating(self) -> None:
        """规范化后完全相同的正文只留一条事实，来源合并。"""
        summary = self.summary()
        pipeline, _ = self.pipeline(
            {"facts": [fact(sources=["m:101"]), fact(sources=["m:102"])]}
        )
        report = asyncio.run(pipeline.process(summary))
        self.assertEqual(report.created, 1)
        self.assertEqual(report.duplicates, 1)
        active = [f for f in self._facts() if f.status is FactStatus.ACTIVE and not f.superseded_by]
        self.assertEqual(len(active), 1)
        self.assertEqual(
            {source.message_id for source in self.store.sources_for(active[0].fact_id)},
            {"m:101", "m:102"},
        )

    def test_explicit_supersede_revises_and_retires_the_old_fact(self) -> None:
        """明确替代：生成新 revision，旧事实立刻退出召回。"""
        summary = self.summary()
        seed, _ = self.pipeline(
            {"facts": [fact(text="阿明喜欢美式", sources=["m:101"])]}
        )
        asyncio.run(seed.process(summary))
        old = [f for f in self._facts() if f.status is FactStatus.ACTIVE][0]

        pipeline, _ = self.pipeline(
            {
                "facts": [
                    fact(
                        text="阿明改喝拿铁了",
                        sources=["m:102"],
                        relation={"type": "supersede", "target_fact_id": old.fact_id},
                    )
                ]
            }
        )
        report = asyncio.run(pipeline.process(summary))
        self.assertEqual(report.superseded, 1)
        updated_old = self.store.get_fact(old.fact_id)
        self.assertEqual(updated_old.superseded_by is not None, True)
        new = self.store.get_fact(updated_old.superseded_by)
        self.assertEqual(new.revision, old.revision + 1)
        self.assertEqual(
            [f for f in self._facts() if f.status is FactStatus.ACTIVE and not f.superseded_by],
            [new],
        )

    def test_ambiguous_supersede_keeps_an_independent_fact(self) -> None:
        """目标跨人物/不存在：语义相似不算替代，保留独立事实并报告候选。"""
        summary = self.summary()
        seed, _ = self.pipeline({"facts": [fact(text="阿明喜欢美式", sources=["m:101"])]})
        asyncio.run(seed.process(summary))
        old = [f for f in self._facts() if f.status is FactStatus.ACTIVE][0]

        pipeline, _ = self.pipeline(
            {
                "facts": [
                    fact(
                        text="小圆喜欢拿铁",
                        subject_id="u:8",
                        sources=["m:102"],
                        relation={"type": "supersede", "target_fact_id": old.fact_id},
                    ),
                    fact(
                        text="阿明喜欢澳白",
                        sources=["m:102"],
                        relation={"type": "supersede", "target_fact_id": "no-such-fact"},
                    ),
                ]
            }
        )
        report = asyncio.run(pipeline.process(summary))
        self.assertEqual(report.superseded, 0)
        self.assertEqual(report.created, 2)
        self.assertIn(old.fact_id, report.conflict_candidates)
        self.assertIn("no-such-fact", report.conflict_candidates)
        self.assertIsNone(self.store.get_fact(old.fact_id).superseded_by)
        active = [
            f for f in self._facts() if f.status is FactStatus.ACTIVE and not f.superseded_by
        ]
        self.assertEqual(len(active), 3)

    def _facts(self):
        return self.store.iter_facts(status=None)

    def _all_fact_ids(self):
        return [fact.fact_id for fact in self._facts()]


class PipelineFailureTests(PipelineCase):
    def test_extractor_failure_marks_summary_failed_and_raises(self) -> None:
        """抽取失败：摘要标记 failed（带次数与错误码），异常上抛给任务重试。"""
        summary = self.summary()
        pipeline, extractor = self.pipeline({"facts": []})
        extractor.fail_with = RuntimeError("model exploded")
        with self.assertRaises(ExtractionError):
            asyncio.run(pipeline.process(summary))
        row = self.store.get_summary(SESSION, 7)
        self.assertEqual(row.extract_status, SummaryStatus.FAILED)
        self.assertEqual(row.attempts, 1)
        self.assertEqual(row.last_error_code, "extractor_error:RuntimeError")

    def test_model_not_ready_is_a_distinct_retryable_code(self) -> None:
        """模型未就绪：不是把摘要判死，而是保留 extractor_unavailable 供重试。"""
        summary = self.summary()
        pipeline, extractor = self.pipeline({"facts": []})
        extractor.fail_with = ExtractUnavailable()
        with self.assertRaises(ExtractUnavailable):
            asyncio.run(pipeline.process(summary))
        row = self.store.get_summary(SESSION, 7)
        self.assertEqual(row.extract_status, SummaryStatus.FAILED)
        self.assertEqual(row.last_error_code, "extractor_unavailable")

    def test_quarantined_fact_is_stored_but_not_active(self) -> None:
        """来源不完整：事实落库为 quarantined，报告保留精确原因。"""
        summary = self.summary()
        pipeline, _ = self.pipeline({"facts": [fact(sources=["m:404"])]})
        report = asyncio.run(pipeline.process(summary))
        self.assertEqual(report.quarantined[0].reason, "unknown_source")
        fact_id = report.quarantined[0].fact_id
        stored = self.store.get_fact(fact_id)
        self.assertEqual(stored.status, FactStatus.QUARANTINED)
        self.assertEqual(stored.status_reason, "source_scope_mismatch")


if __name__ == "__main__":
    unittest.main()
