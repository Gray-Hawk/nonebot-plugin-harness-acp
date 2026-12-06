"""权威库 → 召回层的装配契约（先 RED 后 GREEN）。

store.search 只回 FTS 命中的事实ID；召回需要带全部来源的扁平结构。
这条装配必须由 B 提供并在真实 SQLite 上验证，否则 C 只能各自猜字段。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.memory.recall import RecallPolicy, recall
from nonebot_plugin_harness_acp.memory import (
    FactDraft,
    FactKind,
    FactSource,
    MemoryStore,
)

SCOPE = "qqtpc:group:1001"


def source(message_id: str, *, scope: str = SCOPE, ts: float = 1_700_000_000.0) -> FactSource:
    return FactSource(
        message_id=message_id,
        session_id="sess-bridge",
        scope=scope,
        source_ts=ts,
        quoted_text="原话",
        speaker_id="u:7",
    )


def draft(text: str, *, scope: str = SCOPE, sources=None) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=FactKind.PERSON,
        text=text,
        subject_id="u:7",
        confidence=0.8,
        sources=(source("m:1"),) if sources is None else sources,
    )


class StoreRecallBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "long_term" / "facts.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_recall_records_carry_sources_and_status(self) -> None:
        added = self.store.add_fact(
            draft("主人对花生过敏", sources=(source("m:1"), source("m:2")))
        )
        fact = added.fact
        indexed = self.store.mark_indexed(fact.fact_id, embedding_fingerprint="fp-1")

        records = self.store.recall_records([fact.fact_id])
        self.assertIn(fact.fact_id, records)
        payload = records[fact.fact_id]
        self.assertEqual(payload["fact_id"], fact.fact_id)
        self.assertEqual(payload["scope"], SCOPE)
        self.assertEqual(payload["status"], "active")
        self.assertEqual(payload["indexed_at"], indexed.indexed_at)
        self.assertIsNotNone(payload["indexed_at"])
        self.assertEqual([item["message_id"] for item in payload["sources"]], ["m:1", "m:2"])
        self.assertEqual(payload["sources"][0]["scope"], SCOPE)

        self.assertEqual(self.store.recall_records(["missing-fact"]), {})

    def test_store_hits_reach_recall_block(self) -> None:
        fact = self.store.add_fact(draft("主人对花生过敏")).fact
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint="fp-1")
        hits = self.store.search("花生", scope=SCOPE, limit=5)
        self.assertEqual([hit.fact_id for hit in hits], [fact.fact_id])

        records = self.store.recall_records(hit.fact_id for hit in hits)
        result = recall(
            "花生 过敏",
            scope=SCOPE,
            facts=records,
            vector_hits=[{"fact_id": fact.fact_id, "similarity": 0.9}],
            fts_hits=[{"fact_id": fact.fact_id, "score": 0.8}],
            policy=RecallPolicy(top_k=3, char_budget=800),
        )
        self.assertEqual(result.reason, "ok")
        self.assertEqual([item.fact_id for item in result.facts], [fact.fact_id])
        self.assertIn("花生过敏", result.block)
        self.assertIn("m:1", result.block)

    def test_retracted_fact_is_dropped_when_recall_sees_it(self) -> None:
        fact = self.store.add_fact(draft("主人想学吉他")).fact
        self.store.mark_indexed(fact.fact_id)
        retracted = self.store.retract_fact(fact.fact_id, reason="本人否认")

        records = self.store.recall_records([fact.fact_id])
        self.assertEqual(records[fact.fact_id]["status"], "retracted")
        result = recall(
            "吉他",
            scope=SCOPE,
            facts=records,
            vector_hits=[{"fact_id": fact.fact_id, "similarity": 0.95}],
            policy=RecallPolicy(top_k=3, char_budget=800),
        )
        self.assertEqual(result.facts, ())
        self.assertEqual(result.block, "")
        self.assertEqual(retracted.status.value, "retracted")


class HitContractTests(unittest.TestCase):
    """真实 SQLite 的命中必须带着真实相关性进入召回（复审第 1 轮 #1）。

    命中的统一契约：两路都用 ``score`` 表示本查询内的相关性；向量通道是
    cosine（1.0 完全相同），FTS 通道是归一化 bm25（1.0 本查询最佳）。
    任何一路都不允许“有 ID 没分数”或“分数在别的字段名里”。
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "long_term" / "facts.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def indexed(self, text: str, *, subject_id: str = "u:7", message_id: str = "m:1"):
        source = FactSource(message_id=message_id, scope=SCOPE, source_ts=1_700_000_000.0)
        result = self.store.add_fact(
            FactDraft(
                scope=SCOPE,
                kind=FactKind.PERSON,
                text=text,
                subject_id=subject_id,
                confidence=0.8,
                sources=(source,),
            )
        )
        self.store.mark_indexed(result.fact.fact_id, embedding_fingerprint="fp-1")
        return result.fact

    def test_fts_hits_carry_relevance_and_reach_the_block(self) -> None:
        fact = self.indexed("主人对花生过敏，聚餐要避开花生")

        hits = self.store.search("花生过敏", scope=SCOPE, limit=5)
        self.assertEqual([hit.fact_id for hit in hits], [fact.fact_id])
        self.assertGreater(hits[0].score, 0.0, "FTS 命中必须带真实相关性分数")
        self.assertLessEqual(hits[0].score, 1.0)

        records = self.store.recall_records(hit.fact_id for hit in hits)
        result = recall("花生过敏", scope=SCOPE, facts=records, fts_hits=hits)
        self.assertEqual(result.reason, "ok")
        self.assertEqual([item.fact_id for item in result.facts], [fact.fact_id])
        self.assertIn("花生过敏", result.block)

    def test_fts_ranks_by_relevance_not_insert_order(self) -> None:
        weak = self.indexed(
            "昨天群里聊了很多杂事，最后顺带提了一下下雨天", message_id="m:11"
        )
        strong = self.indexed(
            "下雨天下雨天，主人最讨厌下雨天通勤", message_id="m:12"
        )

        hits = self.store.search("下雨天", scope=SCOPE, limit=5)
        self.assertEqual(
            [hit.fact_id for hit in hits],
            [strong.fact_id, weak.fact_id],
            "FTS 排序必须按真实相关性，不能按写入顺序",
        )
        self.assertAlmostEqual(hits[0].score, 1.0, places=6)
        self.assertLess(hits[1].score, hits[0].score)

    def test_no_answer_query_yields_no_hits_and_empty_recall(self) -> None:
        self.indexed("主人对花生过敏，聚餐要避开花生")
        self.assertEqual(self.store.search("基金 定投 收益率", scope=SCOPE), [])
        result = recall("基金 定投 收益率", scope=SCOPE, facts={})
        self.assertEqual(result.reason, "no_candidates")
        self.assertEqual(result.block, "")

    def test_subject_filter_applies_to_search_and_recall(self) -> None:
        mine = self.indexed("主人对花生过敏", subject_id="u:7", message_id="m:21")
        other = self.indexed("群主对花生过敏", subject_id="u:8", message_id="m:22")

        both = self.store.search("花生过敏", scope=SCOPE, limit=5)
        self.assertEqual({hit.fact_id for hit in both}, {mine.fact_id, other.fact_id})

        only_mine = self.store.search("花生过敏", scope=SCOPE, subject_id="u:7")
        self.assertEqual([hit.fact_id for hit in only_mine], [mine.fact_id])

        records = self.store.recall_records([mine.fact_id, other.fact_id])
        result = recall(
            "花生过敏",
            scope=SCOPE,
            facts=records,
            fts_hits=both,
            subject_id="u:7",
        )
        self.assertEqual([item.fact_id for item in result.facts], [mine.fact_id])
        self.assertIn(
            (other.fact_id, "subject_mismatch"),
            {(item.fact_id, item.reason) for item in result.dropped},
        )


if __name__ == "__main__":
    unittest.main()
