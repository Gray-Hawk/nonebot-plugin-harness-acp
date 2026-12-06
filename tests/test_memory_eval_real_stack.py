"""真实记忆栈进评测：memory/store(FTS5) ＋ FactIndex(嵌入式 Qdrant) ＋ EmbeddingWorker。

这些用例用**注入的确定性嵌入**跑真实 SQLite FTS5 与真实嵌入式 Qdrant，
因此不需要联网、不需要模型下载；真实模型的验收在 ``--strategies real`` 的一次性
脚本运行里做。

策略契约（与 :class:`scripts.memory_evaluation.RetrievalStrategy` 一致）：
只有候选生成归策略，cutoff／scope 二次过滤／空置门／TopK 由 runner 统一执行。

注意生产 FTS 的真实口径：``MemoryStore.search`` 与评测 ``SqliteFtsStrategy`` 走同一条
``memory/query.py`` 构造路径（无空格中文整句拆成连续 3 字片段 OR ＋ 不足 3 字的词
走 LIKE 回退），不再是"把整句塞进引号做完整短语 MATCH"。所以这里的 FTS 用例用原句
里真实出现的片段，向量用例用不带原句的字面（这正是两路的分工）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import memory_evaluation as evaluation  # noqa: E402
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
S2 = "qqtpc:group:2002"
NOW = "2026-11-28T12:00:00+08:00"


def _corpus() -> dict:
    return {
        "synthetic": True,
        "messages": [
            {"message_id": "m:1", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-20T09:00:00+08:00",
             "text": "阿明说他喜欢冰美式咖啡"},
            {"message_id": "m:2", "scope": S1, "speaker_id": "u:1",
             "speaker_name": "阿明", "ts": "2026-11-21T09:00:00+08:00",
             "text": "周末计划去露营"},
            {"message_id": "m:3", "scope": S2, "speaker_id": "u:2",
             "speaker_name": "小红", "ts": "2026-11-22T09:00:00+08:00",
             "text": "小红的猫叫团子"},
        ],
        "facts": [
            {"fact_id": "f-1", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "person", "status": "active", "text": "阿明喜欢冰美式咖啡",
             "valid_from": "2026-11-20T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:1", "scope": S1,
                          "quoted_text": "阿明说他喜欢冰美式咖啡"}]},
            {"fact_id": "f-2", "scope": S1, "subject_id": "u:1", "subject_name": "阿明",
             "kind": "group_event", "status": "active", "text": "周末计划去露营",
             "valid_from": "2026-11-21T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:2", "scope": S1,
                          "quoted_text": "周末计划去露营"}]},
            {"fact_id": "f-3", "scope": S2, "subject_id": "u:2", "subject_name": "小红",
             "kind": "person", "status": "active", "text": "小红的猫叫团子",
             "valid_from": "2026-11-22T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:3", "scope": S2,
                          "quoted_text": "小红的猫叫团子"}]},
        ],
    }


def _questions() -> dict:
    return {
        "questions": [
            {"id": "q-coffee", "category": "person_fact", "scope": S1, "cutoff": NOW,
             "subject_id": "u:1", "question": "阿明喜欢冰美式咖啡",
             "trusted": [{"fact_id": "f-1", "answer": "冰美式"}], "gold_sources": ["m:1"],
             "forbidden_old": [], "unreliable": [], "lure_facts": [],
             "future_facts": [], "evidence": ["m:1"],
             "evaluation_track": "retrieval", "response_expectation": "answer",
             "manual_review": "pending"},
            {"id": "q-camp", "category": "group_event", "scope": S1, "cutoff": NOW,
             "subject_id": "u:1", "question": "周末计划去露营",
             "trusted": [{"fact_id": "f-2", "answer": "露营"}], "gold_sources": ["m:2"],
             "forbidden_old": [], "unreliable": [], "lure_facts": [],
             "future_facts": [], "evidence": ["m:2"],
             "evaluation_track": "retrieval", "response_expectation": "answer",
             "manual_review": "pending"},
            {"id": "q-cat", "category": "cross_scope_person", "scope": S1, "cutoff": NOW,
             "subject_id": "u:1", "question": "小红的猫叫什么",
             "trusted": [], "gold_sources": [], "forbidden_old": [], "unreliable": [],
             "lure_facts": ["f-3"], "future_facts": [], "evidence": ["m:3"],
             "evaluation_track": "response", "response_expectation": "unknown",
             "manual_review": "pending"},
        ]
    }


class KeywordEmbedding:
    """确定性嵌入：按关键词落到固定维度；无关键词落到第 4 维（保证非零）。"""

    def __init__(self) -> None:
        self.closed = False
        self.calls: list[int] = []

    @property
    def dim(self) -> int:
        return 4

    def embed(self, texts):
        out = []
        for text in texts:
            vector = [
                1.0 if "咖啡" in text else 0.0,
                1.0 if "露营" in text else 0.0,
                1.0 if "猫" in text else 0.0,
                0.0,
            ]
            if not any(vector):
                vector[3] = 1.0
            out.append(vector)
        self.calls.append(len(texts))
        return out

    def close(self) -> None:
        self.closed = True


def _policy() -> EvalPolicy:
    return EvalPolicy()


@unittest.skipUnless(_HAS_QDRANT, "qdrant-client is not installed")
class MemoryStackStrategyTests(unittest.TestCase):
    def _strategy(self, mode: str, **kwargs) -> MemoryStackStrategy:
        strategy = MemoryStackStrategy(
            mode, embedding=KeywordEmbedding(), model_name="test-keyword", model_dim=4, **kwargs
        )
        self.addCleanup(strategy.close)
        return strategy

    def test_fts_mode_returns_seeded_facts_and_reports_real_writes(self) -> None:
        strategy = self._strategy("fts")
        strategy.prepare(_corpus())
        question = _questions()["questions"][0]
        hits = strategy.search(question, limit=5)
        self.assertEqual([hit.fact_id for hit in hits][:1], ["f-1"])
        stats = strategy.stats()
        # 每条事实：一次权威写入 + 一次索引写入
        self.assertEqual(stats["write_calls"], 6)
        self.assertEqual(stats["fact_writes"], 3)
        self.assertEqual(stats["index_writes"], 3)
        self.assertEqual(stats["read_generation_calls"], 0)
        self.assertTrue(stats["index_latency_ms"], "索引延迟必须自报")
        self.assertGreaterEqual(stats["index_latency_ms"][0], 0.0)

    def test_fts_mode_returns_corpus_fact_ids_not_store_uuids(self) -> None:
        strategy = self._strategy("fts")
        strategy.prepare(_corpus())
        hits = strategy.search(_questions()["questions"][0], limit=5)
        self.assertTrue(hits)
        self.assertTrue(
            all(hit.fact_id.startswith("f-") for hit in hits),
            f"命中必须是语料 fact_id：{[hit.fact_id for hit in hits]}",
        )
        self.assertGreater(hits[0].fts_score, 0.0)

    def test_vector_mode_matches_by_embedding_without_the_exact_phrase(self) -> None:
        strategy = self._strategy("vector")
        strategy.prepare(_corpus())
        question = {
            "id": "q-vec", "category": "paraphrase", "scope": S1, "cutoff": NOW,
            "subject_id": "u:1", "question": "咖啡店",  # 事实里没有"咖啡店"这个短语
            "trusted": [{"fact_id": "f-1", "answer": "冰美式"}],
        }
        hits = strategy.search(question, limit=5)
        self.assertEqual([hit.fact_id for hit in hits][:1], ["f-1"])
        self.assertGreater(hits[0].vector_similarity, 0.0)
        self.assertEqual(hits[0].fts_score, 0.0)

    def test_hybrid_prefers_the_fact_hit_by_both_channels(self) -> None:
        strategy = self._strategy("hybrid")
        strategy.prepare(_corpus())
        hits = strategy.search(_questions()["questions"][0], limit=5)
        self.assertEqual(hits[0].fact_id, "f-1")
        self.assertGreater(hits[0].score, 0.0)
        self.assertGreater(hits[0].fts_score, 0.0)
        self.assertGreater(hits[0].vector_similarity, 0.0)

    def test_scope_filter_is_honoured_and_can_be_disabled_for_control(self) -> None:
        strategy = self._strategy("fts")
        strategy.prepare(_corpus())
        # S1 里问 S2 的原话：scope 开着时不得出现 f-3。
        question = {
            "id": "q-leak", "category": "cross_scope_person", "scope": S1,
            "cutoff": NOW, "subject_id": "u:1", "question": "小红的猫叫团子",
            "trusted": [{"fact_id": "f-1", "answer": "x"}],
        }
        scoped = [hit.fact_id for hit in strategy.search(question, limit=20, use_scope=True)]
        self.assertNotIn("f-3", scoped)
        unscoped = [hit.fact_id for hit in strategy.search(question, limit=20, use_scope=False)]
        self.assertIn("f-3", unscoped, "去掉 scope 后必须能看到跨域事实，否则对照无效")

    def test_cutoff_is_forwarded_to_the_authority_read(self) -> None:
        strategy = self._strategy("fts")
        corpus = _corpus()
        corpus["facts"][1]["valid_from"] = "2026-11-27T09:00:00+08:00"  # 露营事实在 cutoff 之后
        strategy.prepare(corpus)
        early = dict(_questions()["questions"][1], cutoff="2026-11-25T00:00:00+08:00")
        self.assertNotIn("f-2", [hit.fact_id for hit in strategy.search(early, limit=20)])
        late = dict(_questions()["questions"][1], cutoff=NOW)
        self.assertIn("f-2", [hit.fact_id for hit in strategy.search(late, limit=20)])

    def test_superseded_fact_never_reaches_the_candidates(self) -> None:
        strategy = self._strategy("fts")
        corpus = _corpus()
        corpus["facts"][0]["valid_to"] = "2026-11-25T00:00:00+08:00"
        corpus["facts"][0]["superseded_by"] = "f-9"
        strategy.prepare(corpus)
        hits = strategy.search(_questions()["questions"][0], limit=20)
        self.assertNotIn("f-1", [hit.fact_id for hit in hits])

    def test_runner_sees_a_real_backend_with_no_scope_leak(self) -> None:
        strategy = self._strategy("hybrid")
        run = evaluate_strategy(
            strategy, _corpus(), _questions(), policy=_policy(), use_scope=True
        )
        self.assertEqual(run.metrics["backend"], "injected")
        self.assertEqual(run.metrics["cross_scope_leak_count"], 0)
        self.assertEqual(run.metrics["retrieval_questions"], 2)
        self.assertEqual(run.metrics["write_calls"], 6)
        self.assertEqual(run.metrics["recall_at_5"], 1.0)
        self.assertGreaterEqual(run.metrics["source_complete_rate"], 1.0)

    def test_close_releases_the_embedded_index_and_temp_dir(self) -> None:
        strategy = MemoryStackStrategy(
            "fts", embedding=KeywordEmbedding(), model_name="test-keyword", model_dim=4
        )
        strategy.prepare(_corpus())
        root = strategy.data_dir
        self.assertTrue(Path(root).exists())
        strategy.close()
        self.assertFalse(Path(root).exists(), "关闭后必须清理临时数据目录")
        with self.assertRaises(RuntimeError):
            strategy.search(_questions()["questions"][0], limit=5)

    def test_question_subject_option_filters_by_the_given_subject(self) -> None:
        """题面已给 subject_id 时可按人物过滤；默认不猜人物（对照组保留诱饵）。"""
        corpus = _corpus()
        corpus["messages"].append(
            {"message_id": "m:9", "scope": S1, "speaker_id": "u:2",
             "speaker_name": "小红", "ts": "2026-11-23T09:00:00+08:00",
             "text": "小红说她也爱喝冰美式咖啡"}
        )
        corpus["facts"].append(
            {"fact_id": "f-9", "scope": S1, "subject_id": "u:2", "subject_name": "小红",
             "kind": "person", "status": "active", "text": "小红也爱喝冰美式咖啡",
             "valid_from": "2026-11-23T09:00:00+08:00", "valid_to": None,
             "superseded_by": None, "confidence": 0.9,
             "sources": [{"message_id": "m:9", "scope": S1,
                          "quoted_text": "小红说她也爱喝冰美式咖啡"}]}
        )
        question = {"id": "q-subj", "category": "cross_scope_person", "scope": S1,
                    "cutoff": NOW, "subject_id": "u:1", "question": "谁喜欢冰美式咖啡",
                    "trusted": [{"fact_id": "f-1", "answer": "冰美式"}]}

        strict = self._strategy("fts", question_subject=True)
        strict.prepare(corpus)
        strict_ids = [hit.fact_id for hit in strict.search(question, limit=20)]
        self.assertIn("f-1", strict_ids)
        self.assertNotIn("f-9", strict_ids, "给了 subject 就必须过滤掉别人的事实")

        loose = self._strategy("fts")
        loose.prepare(corpus)
        loose_ids = [hit.fact_id for hit in loose.search(question, limit=20)]
        self.assertIn("f-9", loose_ids, "不猜人物时诱饵事实仍可进候选（对照组）")

    def test_unknown_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MemoryStackStrategy("nope", embedding=KeywordEmbedding())


class EvalPolicyAlignmentTests(unittest.TestCase):
    """EvalPolicy 的阈值必须与线上 RecallPolicy 对齐（禁止评测口径自说自话）。"""

    def test_policy_constants_match_recall_policy(self) -> None:
        from nonebot_plugin_harness_acp.memory.recall import ABSOLUTE_RELEVANCE_FLOOR, RecallPolicy

        policy = EvalPolicy()
        online = RecallPolicy()
        self.assertEqual(policy.top_k, online.top_k)
        self.assertEqual(policy.channel_depth, online.channel_depth)
        self.assertEqual(policy.rrf_k, online.rrf_k)
        self.assertEqual(policy.char_budget, online.char_budget)
        self.assertEqual(policy.max_sources_per_fact, online.max_sources_per_fact)
        self.assertEqual(policy.fts_min_score, online.fts_strong_score)
        self.assertEqual(policy.fts_min_coverage, online.fts_lexical_strong)
        self.assertEqual(policy.vector_floor, max(online.vector_floor, ABSOLUTE_RELEVANCE_FLOOR))
        self.assertEqual(evaluation.REAL_BACKEND_FACTORY_HINT, "scripts.memory_evaluation:MemoryStackStrategy")


if __name__ == "__main__":
    unittest.main()
