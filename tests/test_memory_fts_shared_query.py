"""线上 FTS 与评测 FTS 的查询构造必须一致（长期记忆 F #1）。

两个实现都调 ``memory/query.py``：这里用同一批事实分别建 ``MemoryStore``（线上）
与 ``SqliteFtsStrategy``（评测基线），逐句比对命中顺序；顺序一致才算"同一口径"。

回归背景：线上曾把无空格中文整句放进引号做完整短语 MATCH（真实数据 R@5=3.3%），
评测侧却用 3 字片段 OR（同数据约 85%）。两组用例锁住修复后的行为。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.memory import (
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    MemoryStore,
)
from scripts.memory_evaluation import SqliteFtsStrategy
from nonebot_plugin_harness_acp.memory.query import (
    FTS_MAX_TERMS,
    fts_match_expression,
    fts_terms,
)

SCOPE = "qqtpc:group:1001"

FACTS: tuple[tuple[str, str], ...] = (
    ("E15", "山茶花那边的 MC 服务端是 1.21.1；工程复用现有 NeoForge 工具链。"),
    ("P01", "萝布说他在限速一百的机场高速上一般开 80。"),
    ("G01", "今天群里讨论了新番更新，凌晨三点还在改代码。"),
    ("P02", "阿明喜欢喝冰美式咖啡，加双份浓缩。"),
    ("G02", "MC 模组更新了，Discord 频道里贴了公告。"),
)


def _source(scope: str = SCOPE) -> FactSource:
    return FactSource(
        message_id="m:1",
        session_id="sess-1",
        scope=scope,
        source_ts=1_700_000_000.0,
        quoted_text="原话片段",
        speaker_id="u:7",
    )


def _draft(text: str, scope: str = SCOPE) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=FactKind.PERSON,
        text=text,
        subject_id="u:7",
        confidence=0.8,
        sources=(_source(scope),),
    )


def _corpus() -> dict[str, Any]:
    return {
        "facts": [
            {
                "fact_id": fact_id,
                "scope": SCOPE,
                "subject_id": "u:7",
                "subject_name": "阿明",
                "kind": "person",
                "status": "active",
                "text": text,
                "sources": [{"message_id": "m:1", "scope": SCOPE, "quoted_text": "原话片段"}],
            }
            for fact_id, text in FACTS
        ]
    }


class StoreWholeSentenceTests(unittest.TestCase):
    """不含空格的中文整句必须能找到事实（修复前是完整短语 MATCH，实际查不到）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "long_term" / "facts.db")
        self.ids: dict[str, str] = {}
        for fact_id, text in FACTS:
            result = self.store.add_fact(_draft(text))
            self.assertEqual(result.fact.status, FactStatus.ACTIVE, result.fact.status_reason)
            self.store.mark_indexed(result.fact.fact_id)
            self.ids[fact_id] = result.fact.fact_id

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _top_texts(self, query: str, limit: int = 5) -> list[str]:
        by_store_id = {store_id: fact_id for fact_id, store_id in self.ids.items()}
        texts = dict(FACTS)
        return [texts[by_store_id[hit.fact_id]] for hit in self.store.search(query, scope=SCOPE, limit=limit)]

    def test_whole_sentence_chinese_without_the_exact_phrase_is_found(self) -> None:
        # 整句一个词（无空格、无二字词）：修复前会被当成完整短语 MATCH，查不到任何东西。
        hits = self._top_texts("山茶花用的服务端版本是什么？")
        self.assertTrue(hits, "整句中文查询必须有候选")
        self.assertIn("1.21.1", hits[0], f"正确答案必须排第一：{hits}")

    def test_model_number_with_punctuation_is_found(self) -> None:
        hits = self._top_texts("服务端是 1.21.1 吗")
        self.assertIn("1.21.1", hits[0], f"型号必须可查：{hits}")

    def test_two_char_token_mixes_with_long_terms(self) -> None:
        hits = self._top_texts("MC 服务端版本")
        self.assertIn("1.21.1", hits[0], f"二字词与长词混排时正确答案仍要排第一：{hits}")
        # 只含 "MC" 的事实可以进候选，但必须排在真正谈服务端版本的事实之后
        self.assertIn("MC 模组", " ".join(hits[1:]), f"二字词回退仍要保留：{hits}")

    def test_two_char_only_query_still_uses_the_like_fallback(self) -> None:
        hits = self._top_texts("焦虑")
        self.assertEqual(hits, [])
        hits = self._top_texts("限速")
        self.assertIn("限速一百", hits[0] if hits else "", f"二字词必须走 LIKE 回退：{hits}")

    def test_unrelated_query_returns_nothing(self) -> None:
        self.assertEqual(self._top_texts("区块链 共识算法"), [])

    def test_scores_are_normalised_and_descending(self) -> None:
        hits = self.store.search("服务端", scope=SCOPE, limit=5)
        self.assertTrue(hits)
        scores = [hit.score for hit in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLessEqual(max(scores), 1.0)
        self.assertGreater(min(scores), 0.0)


class StoreStrategyParityTests(unittest.TestCase):
    """同一批事实、同一串查询：线上（MemoryStore）与评测（SqliteFtsStrategy）顺序一致。"""

    QUERIES = (
        "山茶花用的服务端版本是什么？",
        "服务端是 1.21.1 吗",
        "MC 服务端版本",
        "今天群里讨论了新番更新",
        "限速多少",
        "区块链 共识算法",
    )

    #: 长问句：30 个 match 词项＋2 个二字词回退（82 题里 36 道问句超过 12 个词项）。
    #: 评测侧曾默认 12 词项上限、线上用 32，于是同一份数据上两边排的候选不同。
    LONG_QUERY = (
        "山茶花那边的 Minecraft 服务端版本到底是 1.21.1 还是别的什么 "
        "我记得工程会复用现有 NeoForge 工具链 对吧 之前还说过 TACZ 兼容"
    )

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "long_term" / "facts.db")
        self.ids: dict[str, str] = {}
        for fact_id, text in FACTS:
            result = self.store.add_fact(_draft(text))
            self.store.mark_indexed(result.fact.fact_id)
            self.ids[fact_id] = result.fact.fact_id
        self.strategy = SqliteFtsStrategy(source="facts")
        self.strategy.prepare(_corpus())
        self.texts = dict(FACTS)
        self.by_store_id = {store_id: fact_id for fact_id, store_id in self.ids.items()}

    def tearDown(self) -> None:
        self.strategy.close()
        self.store.close()
        self._tmp.cleanup()

    def test_online_and_eval_rank_the_same_facts_in_the_same_order(self) -> None:
        for query in self.QUERIES:
            with self.subTest(query=query):
                online = [
                    self.texts[self.by_store_id[hit.fact_id]]
                    for hit in self.store.search(query, scope=SCOPE, limit=5)
                ]
                offline = [self.texts[hit.fact_id] for hit in self.strategy.search({"question": query, "scope": SCOPE}, limit=5)]
                self.assertEqual(online, offline)

    def test_eval_strategy_uses_the_shared_match_expression(self) -> None:
        strategy_expr = self.strategy._match_query("山茶花的服务端版本")
        shared_expr = fts_match_expression(fts_terms("山茶花的服务端版本")[0])
        self.assertEqual(strategy_expr, shared_expr)

    def test_shared_terms_never_rebuild_a_single_phrase_for_chinese(self) -> None:
        match_terms, _ = fts_terms("山茶花的服务端版本是什么")
        self.assertGreater(len(match_terms), 1, "整句中文要拆成多个 3 字片段")

    def test_eval_strategy_defaults_to_the_online_term_cap(self) -> None:
        """评测基线的默认词项上限必须等于线上 ``FTS_MAX_TERMS``。

        回归背景：``SqliteFtsStrategy`` 与线上 ``MemoryStore`` 必须共用同一词项上限，
        避免长查询在评测与线上走不同的抽样截断口径。
        """
        self.assertEqual(self.strategy.max_terms, FTS_MAX_TERMS)
        self.assertGreater(FTS_MAX_TERMS, 12)

    def test_long_query_over_twelve_terms_keeps_the_online_expression(self) -> None:
        match_terms, _ = fts_terms(self.LONG_QUERY)
        self.assertGreater(len(match_terms), 12, "用例必须真的跨过旧的 12 词项上限")
        self.assertLessEqual(len(match_terms), FTS_MAX_TERMS, "上限内不该触发抽样")
        self.assertEqual(
            self.strategy._match_query(self.LONG_QUERY),
            fts_match_expression(fts_terms(self.LONG_QUERY)[0]),
        )

    def test_long_query_ranks_the_same_facts_as_online(self) -> None:
        online = [
            self.texts[self.by_store_id[hit.fact_id]]
            for hit in self.store.search(self.LONG_QUERY, scope=SCOPE, limit=5)
        ]
        offline = [
            self.texts[hit.fact_id]
            for hit in self.strategy.search(
                {"question": self.LONG_QUERY, "scope": SCOPE}, limit=5
            )
        ]
        self.assertEqual(online, offline)
        self.assertTrue(online, "长问句至少应命中一条事实，否则一致性对比没有意义")



if __name__ == "__main__":
    unittest.main()
