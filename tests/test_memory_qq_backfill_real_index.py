"""真实 Qdrant Edge 上的回填端到端：窗口 → 抽取 → 嵌入 → FTS＋向量同场召回。

只在装有 ``qdrant-edge-py`` 的解释器里跑（``.venv-memory``）；宿主 venv 缺该依赖时
整类跳过。向量由**确定性的概念嵌入**给出（本文件自带，不是线上模型），因此这里
验证的是「回填链路把三条不同时间段的哨兵事实写进同一条召回路径」，不是模型质量。
"""

from __future__ import annotations

import math
import re
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.qq_history import (  # noqa: E402
    QqHistoryReader,
    QqHistorySource,
)
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False

OWNER = "9001"
OTHER_OWNER = "9002"
DAY = 86_400_000
BASE_TS = 1_700_000_000_000

LEDGER_SCHEMA = """
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    adapter TEXT NOT NULL,
    group_id TEXT,
    user_id TEXT NOT NULL,
    nickname TEXT NOT NULL,
    content TEXT NOT NULL,
    is_bot INTEGER NOT NULL,
    reply_to_ts INTEGER,
    qq_message_id TEXT,
    private_owner_id TEXT,
    at_ids TEXT,
    reply_to_msg_id INTEGER,
    quote_prefix_len INTEGER
);
CREATE TABLE message_images (
    message_id INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    url TEXT NOT NULL,
    sha256 TEXT,
    mime_type TEXT,
    kind TEXT NOT NULL DEFAULT 'image',
    PRIMARY KEY (message_id, idx)
);
"""

#: 三条哨兵事实分布在三个时间段（间隔一周），加一条别人的私聊作为隔离对照。
ROWS = [
    (101, BASE_TS + 0 * DAY, "onebotv11", "9001", 0, OWNER,
     "主人说：以后早上只喝无糖冷萃，别再买甜的。（哨兵晨岚）"),
    (201, BASE_TS + 7 * DAY, "milky", "5555", 1, OWNER,
     "主人决定：周末去青松岭露营，带上帐篷。（哨兵青松）"),
    (301, BASE_TS + 14 * DAY, "onebotv12", "9001", 0, OWNER,
     "主人交代：车牌尾号九一八，别写进群公告。（哨兵九一）"),
    (401, BASE_TS + 15 * DAY, "milky", "9002", 0, OTHER_OWNER,
     "别人也说主人，但这条绝不能进本次回填。"),
]

FACT_TEXT = {
    "哨兵晨岚": "主人偏好：早上只喝无糖冷萃（哨兵晨岚）",
    "哨兵青松": "主人决定：周末去青松岭露营（哨兵青松）",
    "哨兵九一": "主人交代：车牌尾号九一八（哨兵九一）",
}

#: 概念表：够小、够确定，让「主人」这一个查询在两个通道里都能命中三条哨兵。
CONCEPTS = ("主人", "冷萃", "露营", "车牌")


def build_ledger(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(LEDGER_SCHEMA)
        con.executemany(
            "INSERT INTO messages(id, ts, adapter, group_id, user_id, nickname, content, "
            "is_bot, private_owner_id) VALUES (?, ?, ?, NULL, ?, 'nick', ?, ?, ?)",
            [(mid, ts, adapter, user, content, is_bot, owner)
             for mid, ts, adapter, user, is_bot, owner, content in ROWS],
        )
        con.commit()
    finally:
        con.close()


class ConceptEmbedding:
    """确定性概念嵌入：按概念关键词给维度加权，L2 归一化；离线、可复现。"""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts):
        return [self._vec(text) for text in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        return None

    def _vec(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        for index, concept in enumerate(CONCEPTS):
            if concept in text:
                vector[index] += 1.0
        if not any(vector):
            vector[-1] = 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class SentinelExtractor:
    """看到哪条哨兵就产出哪条事实；来源引用窗口里真实的 m:id。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def extract(self, *, summary: str, scope: str):
        self.calls.append(summary)
        for sentinel, text in FACT_TEXT.items():
            if sentinel in summary:
                message_id = next(
                    line.split(" ", 1)[0] for line in summary.splitlines()
                    if line.startswith("m:")
                )
                return {
                    "facts": [
                        {
                            "text": text,
                            "kind": "preference",
                            "subject_id": None,
                            "confidence": 0.9,
                            "sources": [message_id],
                        }
                    ]
                }
        return {"facts": []}


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行本文件")
class RealIndexBackfillTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig

        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ledger = self.root / "messages.db"
        build_ledger(self.ledger)
        self.data_dir = self.root / "long_term"
        self.service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.data_dir,
                model_name="concept-test-model",
                model_dim=512,
                admin_enabled=False,
            ),
            embedding=ConceptEmbedding(),
            extractor=SentinelExtractor(),
        )
        self.reader = QqHistoryReader(self.ledger)
        from nonebot_plugin_harness_acp.memory.acp_sources import source_catalog

        await self.service.start(
            source_resolver=lambda refs, scope: source_catalog(self.reader, refs, scope)
        )
        self.source = QqHistorySource(
            QqHistoryReader(self.ledger), owner=OWNER, max_rows=1, max_chars=6000
        )

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        self.source.close()
        self.reader.close()
        self._tmp.cleanup()

    async def _backfill(self) -> None:
        while True:
            report = await self.service.ingest_session(
                self.source.session_id,
                logical_scope=self.source.logical_scope,
                source=self.source,
                limit_pages=1,
            )
            if report.pulled == 0:
                break
        await self.service.drain_jobs(rounds=20, limit=16)

    def _ledger_ts(self, message_id: str) -> int:
        con = sqlite3.connect(self.ledger)
        try:
            row = con.execute(
                "SELECT ts FROM messages WHERE id = ?", (int(message_id[2:]),)
            ).fetchone()
        finally:
            con.close()
        return int(row[0])

    async def test_one_query_recalls_three_sentinels_from_three_periods(self) -> None:
        await self._backfill()
        store = self.service.store
        self.assertEqual(store.stats().active, 3)
        self.assertEqual(store.stats().quarantined, 0)
        self.assertEqual(store.stats().indexed, 3)

        # 通道一：FTS 词面命中三条哨兵
        fts_hits = store.search("主人", scope=self.source.logical_scope, limit=20)
        fts_texts = " ".join(hit.text if hasattr(hit, "text") else str(hit) for hit in fts_hits)
        for sentinel, text in FACT_TEXT.items():
            self.assertIn(sentinel, fts_texts, f"{sentinel} 应被 FTS 命中")
            self.assertIn(text, fts_texts)

        # 通道二：向量区命中同样的三条（确定性概念嵌入，「主人」与三条都同向）
        vectors = await self.service._embedding.embed(["主人"])
        vector_hits = self.service._index.search(
            self.source.logical_scope, vectors[0], limit=20
        )
        vector_texts = " ".join(
            str(getattr(store.get_fact(str(hit.get("fact_id"))), "text", "") or "")
            for hit in vector_hits
        )
        self.assertTrue(vector_hits)
        for sentinel in FACT_TEXT:
            self.assertIn(sentinel, vector_texts, f"{sentinel} 应被向量通道命中")

        # 同场融合：一次查询把三条都带回来，且不是降级结果
        result = await self.service.recall("主人", scope=self.source.logical_scope)
        self.assertEqual(result.degraded, "")
        self.assertEqual(result.reason, "ok")
        block = result.block
        for sentinel, text in FACT_TEXT.items():
            self.assertIn(sentinel, block)
            self.assertIn(text, block)

        # 来源完整性与「show 原文」：每条事实都能按 m:id 回到账本原文
        fact_ids = {fact.fact_id for fact in store.iter_facts(scope=self.source.logical_scope)}
        self.assertEqual(len(fact_ids), 3)
        seen_ts: list[int] = []
        for fact_id in fact_ids:
            sources = store.sources_for(fact_id)
            self.assertTrue(sources)
            for source in sources:
                self.assertRegex(source.message_id, r"^m:[1-9][0-9]{0,18}$")
                self.assertEqual(source.scope, self.source.logical_scope)
                original = self.reader.get_content(int(source.message_id[2:]))
                self.assertIsNotNone(original)
                self.assertRegex(original, r"哨兵(晨岚|青松|九一)")
                seen_ts.append(self._ledger_ts(source.message_id))
        spans = sorted(set(seen_ts))
        self.assertEqual(len(spans), 3)
        self.assertGreaterEqual(spans[-1] - spans[0], 14 * DAY)

        # 跨 owner 的那条从未进入本次回填
        self.assertNotIn("别人也说主人", block)
        self.assertNotIn("m:401", block)

    async def test_replay_adds_no_duplicate_facts_and_keeps_the_index_whole(self) -> None:
        await self._backfill()
        store = self.service.store
        before = store.stats()
        self.assertEqual(before.active, 3)
        report = await self.service.ingest_session(
            self.source.session_id,
            logical_scope=self.source.logical_scope,
            source=self.source,
            limit_pages=8,
        )
        self.assertEqual(report.pulled, 0)
        await self.service.drain_jobs(rounds=8, limit=8)
        after = store.stats()
        self.assertEqual(after.active, before.active)
        self.assertEqual(after.indexed, before.indexed)
        self.assertEqual(after.summaries, before.summaries)
        self.assertEqual(len(store.list_jobs()), before.summaries * 2)  # 每窗 1 抽取 + 1 嵌入


if __name__ == "__main__":
    unittest.main()
