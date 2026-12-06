"""真实产物端到端：SQLite 权威库 → 真实嵌入式 Qdrant → 混合召回。

使用真实产物（不是手填分数）验证四条对照：纯 FTS、纯向量、
融合、无答案；并验证人物过滤、跨 scope 隔离与纠正退出在这条链上真的成立。

本文件直接导入 ``memory`` 模块，在仅安装 [memory] 可选依赖的环境中即可运行；缺 qdrant-edge-py 时向量用例跳过。
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.embedding import EmbeddingWorker  # noqa: E402
from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import FactDraft, FactKind, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.recall import RecallPolicy, recall  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:  # 真实嵌入式 Qdrant
    import qdrant_edge  # noqa: F401

    _HAS_QDRANT = True
except Exception:  # noqa: BLE001
    _HAS_QDRANT = False

SCOPE_A = "qqtpc:group:1001"
SCOPE_B = "qqtpc:group:2002"
FINGERPRINT = "fp-pipeline"
DIM = 4


class FakeEmbedding:
    """确定性的本地嵌入替身：文本里出现“花生”就朝花生方向。"""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.closed = False

    def embed(self, texts):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            if "花生" in text:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "咖啡" in text:
                rows.append([0.0, 1.0, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0, 0.0])
        return rows

    def close(self) -> None:
        self.closed = True


class PipelineCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "long_term" / "facts.db")
        self.worker = EmbeddingWorker(FakeEmbedding(), dim=DIM)
        self.index: FactIndex | None = None

    def tearDown(self) -> None:
        if self.index is not None:
            self.index.close()
        self.store.close()
        asyncio.run(self.worker.close(timeout=5.0))
        self._tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def add(self, text: str, *, scope: str = SCOPE_A, subject: str = "u:7", message_id: str = "m:1"):
        draft = FactDraft(
            scope=scope,
            kind=FactKind.PERSON,
            text=text,
            subject_id=subject,
            confidence=0.8,
            sources=(FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0),),
        )
        return self.store.add_fact(draft).fact

    def embed(self, texts: list[str]) -> list[list[float]]:
        return asyncio.run(self.worker.embed(texts))

    def open_index(self) -> FactIndex:
        index = FactIndex(self.root / "index")
        index.ensure_model(FINGERPRINT, DIM)
        self.index = index
        return index

    def index_fact(self, index: FactIndex, fact, vector: list[float]) -> None:
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)
        record = self.store.recall_records([fact.fact_id])[fact.fact_id]
        index.upsert(record, vector)

    def ask(self, query: str, *, scope: str = SCOPE_A, subject=None, index: FactIndex | None = None):
        fts_hits = self.store.search(query, scope=scope, subject_id=subject, limit=5)
        vector_hits = []
        if index is not None:
            query_vector = self.embed([query])[0]
            vector_hits = index.search(scope, query_vector, limit=5, subject_id=subject)
        ids = [hit.fact_id for hit in fts_hits] + [hit["fact_id"] for hit in vector_hits]
        records = self.store.recall_records(ids)
        return recall(
            query,
            scope=scope,
            facts=records,
            fts_hits=fts_hits,
            vector_hits=vector_hits,
            subject_id=subject,
            policy=RecallPolicy(top_k=5, char_budget=800),
        )


class PureFtsTests(PipelineCase):
    def test_real_fts_hits_reach_the_block(self) -> None:
        fact = self.add("主人对花生过敏，聚餐要避开花生")
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)

        hits = self.store.search("花生过敏", scope=SCOPE_A)
        self.assertTrue(hits and hits[0].score > 0.0)

        result = recall("花生过敏", scope=SCOPE_A, facts=self.store.recall_records([fact.fact_id]), fts_hits=hits)
        self.assertEqual(result.reason, "ok")
        self.assertEqual([item.fact_id for item in result.facts], [fact.fact_id])
        self.assertIn("花生过敏", result.block)

    def test_no_answer_stays_empty(self) -> None:
        fact = self.add("主人对花生过敏，聚餐要避开花生")
        self.store.mark_indexed(fact.fact_id)
        self.assertEqual(self.store.search("基金 定投 收益率", scope=SCOPE_A), [])
        result = self.ask("基金 定投 收益率")
        self.assertEqual(result.facts, ())
        self.assertEqual(result.block, "")


@unittest.skipUnless(_HAS_QDRANT, "qdrant-client 未安装：请在 .venv-memory 下运行")
class RealVectorTests(PipelineCase):
    def test_worker_vectors_flow_through_index_into_recall(self) -> None:
        fact = self.add("主人对花生过敏")
        index = self.open_index()
        self.index_fact(index, fact, self.embed([fact.text])[0])

        rows = index.search(SCOPE_A, self.embed(["花生过敏"])[0], limit=5)
        self.assertEqual([row["fact_id"] for row in rows], [fact.fact_id])
        self.assertAlmostEqual(rows[0]["score"], 1.0, places=5, msg="同向量命中必须是 1.0")

        result = self.ask("花生过敏", index=index)
        self.assertEqual(result.reason, "ok")
        self.assertEqual([item.fact_id for item in result.facts], [fact.fact_id])
        self.assertGreater(result.facts[0].vector_similarity, 0.9)

    def test_fusion_prefers_the_fact_hit_by_both_channels(self) -> None:
        both = self.add("主人对花生过敏，聚餐要避开花生", message_id="m:31")
        vector_only = self.add("花生糖是群里的年货", subject="u:8", message_id="m:32")
        index = self.open_index()
        self.index_fact(index, both, self.embed([both.text])[0])
        # 让第二条只在一个“近似但不含查询词”的方向上命中向量通道。
        self.store.mark_indexed(vector_only.fact_id, embedding_fingerprint=FINGERPRINT)
        index.upsert(self.store.recall_records([vector_only.fact_id])[vector_only.fact_id], [0.9, 0.1, 0.0, 0.0])

        result = self.ask("花生过敏", index=index)
        self.assertEqual(result.reason, "ok")
        self.assertEqual(result.facts[0].fact_id, both.fact_id, "双通道命中必须排第一")
        self.assertGreater(result.facts[0].fts_score, 0.0)
        self.assertGreater(result.facts[0].vector_similarity, 0.0)

    def test_orthogonal_vector_without_fts_empties_out(self) -> None:
        fact = self.add("主人对花生过敏")
        index = self.open_index()
        self.index_fact(index, fact, self.embed([fact.text])[0])

        rows = index.search(SCOPE_A, [0.0, 0.0, 1.0, 0.0], limit=5)
        self.assertEqual(rows, [], "正交向量的 cosine 为 0，索引层就该丢掉")
        result = self.ask("基金 定投", index=index)
        self.assertEqual(result.facts, ())
        self.assertEqual(result.block, "")

    def test_correction_exits_recall_end_to_end(self) -> None:
        old = self.add("主人最喜欢的饮料是冰美式", message_id="m:41")
        index = self.open_index()
        self.index_fact(index, old, self.embed([old.text])[0])

        revised = self.store.revise_fact(
            old.fact_id,
            text="主人戒掉了咖啡因饮品",
            sources=(FactSource(message_id="m:42", scope=SCOPE_A, source_ts=1_700_000_100.0),),
        ).fact
        self.index_fact(index, revised, self.embed([revised.text])[0])
        index.delete(old.fact_id)  # 对应 DELETE 任务真正执行

        self.assertEqual(self.ask("冰美式", index=index).facts, (), "旧事实必须退出召回")
        result = self.ask("咖啡因", index=index)
        self.assertEqual([item.fact_id for item in result.facts], [revised.fact_id])

    def test_cross_scope_isolation_end_to_end(self) -> None:
        mine = self.add("主人对花生过敏", scope=SCOPE_A, message_id="m:51")
        theirs = self.add("主人对花生过敏", scope=SCOPE_B, message_id="m:52")
        index = self.open_index()
        self.index_fact(index, mine, self.embed([mine.text])[0])
        self.index_fact(index, theirs, self.embed([theirs.text])[0])

        self.assertEqual([row["fact_id"] for row in index.search(SCOPE_A, [1.0, 0.0, 0.0, 0.0])], [mine.fact_id])
        result = self.ask("花生过敏", scope=SCOPE_A, index=index)
        self.assertEqual([item.fact_id for item in result.facts], [mine.fact_id])

    def test_subject_filter_cuts_both_channels(self) -> None:
        mine = self.add("主人对花生过敏", subject="u:7", message_id="m:61")
        other = self.add("群主对花生过敏", subject="u:8", message_id="m:62")
        index = self.open_index()
        self.index_fact(index, mine, self.embed([mine.text])[0])
        self.index_fact(index, other, self.embed([other.text])[0])

        unfiltered = self.ask("花生过敏", index=index)
        self.assertEqual({item.fact_id for item in unfiltered.facts}, {mine.fact_id, other.fact_id})

        filtered = self.ask("花生过敏", subject="u:7", index=index)
        self.assertEqual([item.fact_id for item in filtered.facts], [mine.fact_id])
        # 人物过滤已下推到两路查询：别人的事实根本不该成为候选，
        # 所以这里断言候选数为 1，而不是“被二次过滤丢掉”。
        self.assertEqual(filtered.candidate_count, 1, "人物过滤必须下推到查询，而不是事后补救")


if __name__ == "__main__":
    unittest.main()
