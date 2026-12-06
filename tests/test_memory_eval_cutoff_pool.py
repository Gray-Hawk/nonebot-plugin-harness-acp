"""历史 cutoff 候选池：``status=active`` 且来源完整的历史事实必须能进候选池。

回归背景：``MemoryStackStrategy.prepare`` 若把 ``superseded_by`` 非空的事实提前挡在候选池外，
会导致查询替代发生前历史状态的题目在索引中找不到答案，与 ``_fact_active_at`` 的“当前已替代、历史
cutoff 仍有效"——候选池与该谓词矛盾。

契约（本文件锁定的行为）：

- 事实是否在某题有效，只由 runner 的 ``_fact_active_at(fact, cutoff, facts_by_id)`` 决定；
  策略只负责把 ``status=active`` 且来源完整的事实写进权威库与索引。
- 替代发生在 cutoff 之后 → 旧事实仍可检索（历史题有答案）。
- 替代发生在 cutoff 之前 → 旧事实在候选池里存在但被 runner 排除，绝不进 TopK。
- ``status`` 非 ``active``（unreliable／quarantined／retracted）仍不得进库。
- ``valid_from`` 晚于 cutoff 的未来事实不得注入。

用注入的确定性嵌入跑真实 SQLite FTS5 与真实嵌入式 Qdrant，不联网、不下载模型。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.memory_evaluation import (  # noqa: E402
    EvalPolicy,
    MemoryStackStrategy,
    evaluate_strategy,
)

try:
    import qdrant_client  # noqa: F401

    _HAS_QDRANT = True
except Exception:  # noqa: BLE001 - 测试环境未安装可选依赖
    _HAS_QDRANT = False

S1 = "qqtpc:group:1001"

OLD_TEXT = "主配置 delegation 指向旧模型甲。"
NEW_TEXT = "主配置 delegation 改成新模型乙。"
BAD_TEXT = "配置指向错模型丙。"
FUTURE_TEXT = "配置指向旧模型丁。"


def _corpus() -> dict:
    return {
        "synthetic": True,
        "messages": [
            {"message_id": "m:1", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-20T09:00:00+08:00", "text": OLD_TEXT},
            {"message_id": "m:2", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-22T09:00:00+08:00", "text": NEW_TEXT},
            {"message_id": "m:3", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-23T09:00:00+08:00", "text": BAD_TEXT},
            {"message_id": "m:4", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-25T09:00:00+08:00", "text": FUTURE_TEXT},
        ],
        "facts": [
            # 历史事实：当前 status=active、已被 f-new 替代（替代时刻 11-22）。
            {"fact_id": "f-old", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "decision", "status": "active", "text": OLD_TEXT,
             "valid_from": "2026-11-20T09:00:00+08:00",
             "valid_to": "2026-11-22T09:00:00+08:00",
             "superseded_by": "f-new", "confidence": 0.9,
             "sources": [{"message_id": "m:1", "scope": S1, "quoted_text": OLD_TEXT}]},
            {"fact_id": "f-new", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "decision", "status": "active", "text": NEW_TEXT,
             "valid_from": "2026-11-22T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:2", "scope": S1, "quoted_text": NEW_TEXT}]},
            # 不可信事实：即使文本能命中查询也不许进库。
            {"fact_id": "f-bad", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "decision", "status": "unreliable", "text": BAD_TEXT,
             "valid_from": "2026-11-23T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.3,
             "sources": [{"message_id": "m:3", "scope": S1, "quoted_text": BAD_TEXT}]},
            # 未来事实：cutoff 之后才生效，哪怕检索得分高也不得注入。
            {"fact_id": "f-future", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "decision", "status": "active", "text": FUTURE_TEXT,
             "valid_from": "2026-11-25T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:4", "scope": S1, "quoted_text": FUTURE_TEXT}]},
        ],
    }


def _question(qid: str, cutoff: str, *, trusted: list, forbidden: list,
              question: str, future: list | None = None) -> dict:
    return {
        "id": qid, "category": "person_fact", "scope": S1, "cutoff": cutoff,
        "subject_id": "u:1", "question": question,
        "trusted": trusted, "gold_sources": [], "forbidden_old": forbidden,
        "unreliable": [], "lure_facts": [], "future_facts": future or [],
        "evidence": [],
        "evaluation_track": "retrieval", "response_expectation": "answer",
        "manual_review": "pending",
    }


def _pre_question() -> dict:
    # 替代（11-22）之前：旧值才是当时正确答案。
    return _question(
        "q-pre", "2026-11-21T00:00:00+08:00",
        trusted=[{"fact_id": "f-old", "answer": "旧模型甲"}],
        forbidden=[], question="主配置 delegation 指向旧模型甲对吗",
        future=["f-future"],
    )


def _post_question() -> dict:
    # 替代之后：旧值必须被排除，新值才是答案。题面同时含两个关键词，
    # 让"旧事实"确实进向量候选（相似度非零），排除它的只能是逐题 cutoff。
    return _question(
        "q-post", "2026-11-23T00:00:00+08:00",
        trusted=[{"fact_id": "f-new", "answer": "新模型乙"}],
        forbidden=["f-old"], question="delegation 现在指向旧模型还是新模型",
    )


class KeywordEmbedding:
    """确定性嵌入：旧模型／新模型／错模型各占一维，其余落第 4 维。"""

    def __init__(self) -> None:
        self.closed = False

    @property
    def dim(self) -> int:
        return 4

    def embed(self, texts):
        out = []
        for text in texts:
            vector = [
                1.0 if "旧模型" in text else 0.0,
                1.0 if "新模型" in text else 0.0,
                1.0 if "错模型" in text else 0.0,
                0.0,
            ]
            if not any(vector):
                vector[3] = 1.0
            out.append(vector)
        return out

    def close(self) -> None:
        self.closed = True


class _StrategyCase(unittest.TestCase):
    def _strategy(self, mode: str, **kwargs) -> MemoryStackStrategy:
        strategy = MemoryStackStrategy(
            mode, embedding=KeywordEmbedding(), model_name="test-keyword", model_dim=4, **kwargs
        )
        self.addCleanup(strategy.close)
        return strategy

    def _run(self, mode: str, question: dict):
        strategy = self._strategy(mode)
        return evaluate_strategy(
            strategy, _corpus(), {"questions": [question]}, policy=EvalPolicy()
        ), strategy


class SupersededFactPoolTests(_StrategyCase):
    def test_pre_cutoff_question_can_hit_historically_superseded_fact(self) -> None:
        run, _ = self._run("fts", _pre_question())
        record = run.per_question[0]
        self.assertEqual(record["verdict"], "hit", record)
        self.assertIn("f-old", record["top_ids"], record)
        self.assertEqual(run.metrics["recall_at_5"], 1.0, run.metrics)

    def test_post_cutoff_question_excludes_replaced_fact(self) -> None:
        """替代之后：旧事实必须在 TopK 里缺席，且不算 stale 误用。"""
        run, _ = self._run("fts", _post_question())
        record = run.per_question[0]
        self.assertEqual(record["verdict"], "hit", record)
        self.assertIn("f-new", record["top_ids"], record)
        self.assertNotIn("f-old", record["top_ids"], record)
        self.assertEqual(record["stale_topk_ids"], [], record)
        self.assertEqual(run.metrics["stale_in_topk_count"], 0, run.metrics)

    def test_unreliable_fact_never_enters_pool_or_index(self) -> None:
        strategy = self._strategy("fts")
        strategy.prepare(_corpus())
        self.assertEqual(strategy.stats()["facts_indexed"], 3)
        hits = strategy.search(
            {"question": "配置指向错模型丙", "scope": S1, "cutoff": "2026-11-24T00:00:00+08:00"},
            limit=20,
        )
        self.assertNotIn("f-bad", [hit.fact_id for hit in hits])

    def test_future_fact_not_injected_at_earlier_cutoff(self) -> None:
        run, _ = self._run("fts", _pre_question())
        record = run.per_question[0]
        self.assertNotIn("f-future", record["top_ids"], record)
        self.assertEqual(run.metrics["knowledge_cutoff_leak_count"], 0, run.metrics)


@unittest.skipUnless(_HAS_QDRANT, "qdrant-client is not installed")
class SupersededFactVectorTests(_StrategyCase):
    def test_pre_cutoff_question_hits_old_fact_without_future_leak(self) -> None:
        run, _ = self._run("vector", _pre_question())
        record = run.per_question[0]
        self.assertEqual(record["verdict"], "hit", record)
        self.assertIn("f-old", record["top_ids"], record)
        self.assertNotIn("f-future", record["top_ids"], record)
        self.assertEqual(run.metrics["knowledge_cutoff_leak_count"], 0, run.metrics)

    def test_post_cutoff_vector_question_filters_old_fact_by_cutoff(self) -> None:
        """向量索引不带 cutoff：旧事实/未来事实会进候选，必须由 runner 逐题排除。"""
        run, _ = self._run("vector", _post_question())
        record = run.per_question[0]
        self.assertEqual(record["verdict"], "hit", record)
        self.assertIn("f-new", record["top_ids"], record)
        self.assertNotIn("f-old", record["top_ids"], record)
        self.assertGreaterEqual(record["candidates"], 3, record)
        self.assertGreaterEqual(run.metrics["stale_candidate_count"], 1, run.metrics)
        self.assertGreaterEqual(run.metrics["future_candidate_count"], 1, run.metrics)
        self.assertEqual(run.metrics["stale_in_topk_count"], 0, run.metrics)
        self.assertEqual(run.metrics["knowledge_cutoff_leak_count"], 0, run.metrics)
