"""真实嵌入式 Qdrant Edge 上的服务端到端：回采 → 抽取 → 嵌入 → 召回块。

只在装有 ``qdrant-edge-py`` 的解释器（项目 ``.venv-memory``）里运行；宿主 venv
没有该依赖时整类跳过，不影响主套件。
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

from nonebot_plugin_harness_acp.memory.ingest import SummaryPage, SummaryPageItem  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False

SCOPE = "qqtpc:group:1001"
SESSION = "acp-sess-real"


class FixedEmbedding:
    """确定性 4 维嵌入：任何文本都同一方向，确保向量通道可命中。"""

    def __init__(self) -> None:
        self._closed = False

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        self._closed = True


class FixedExtractor:
    def __init__(self, payload) -> None:
        self.payload = payload

    async def extract(self, *, summary: str, scope: str):
        return self.payload


class OnePage:
    def __init__(self, item) -> None:
        self.item = item

    async def fetch(self, *, session_key, after_id, limit):
        rows = [self.item] if after_id < self.item.row_id else []
        return SummaryPage(
            items=tuple(rows),
            has_more=False,
            next_after_id=rows[-1].row_id if rows else after_id,
        )


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行本文件")
class RealIndexServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.embedding = FixedEmbedding()
        self.service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.root / "data",
                model_name="test-model",
                model_dim=4,
                admin_enabled=False,
            ),
            store=self.store,
            embedding=self.embedding,
            extractor=FixedExtractor(
                {
                    "facts": [
                        {
                            "text": "阿明喜欢冰美式",
                            "kind": "person",
                            "subject_id": "u:7",
                            "confidence": 0.9,
                            "sources": ["m:101"],
                        }
                    ]
                }
            ),
        )
        await self.service.start()

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        self._tmp.cleanup()

    async def test_summary_becomes_a_recall_block_and_correction_retires_it(self) -> None:
        page = OnePage(
            SummaryPageItem(
                row_id=7,
                session_id=SESSION,
                content="阿明说他喜欢冰美式。 [m:101]",
                timestamp=1_700_000_000.0,
            )
        )
        report = await self.service.ingest_session(SESSION, logical_scope=SCOPE, source=page)
        self.assertEqual(report.created, 1)
        self.assertEqual(self.store.stats().active, 1)
        fact = self.store.iter_facts(scope=SCOPE)[0]
        self.assertIsNotNone(fact.indexed_at)  # 真实 Qdrant upsert 后回写

        block = await self.service.recall_block("阿明喝什么", scope=SCOPE)
        self.assertIn("阿明喜欢冰美式", block)
        self.assertIn("m:101", block)

        corrected = await self.service.correct(
            fact.fact_id,
            text="阿明改喝拿铁了",
            sources=[{"message_id": "m:102", "scope": SCOPE}],
        )
        after = await self.service.recall_block("阿明喝什么", scope=SCOPE)
        self.assertNotIn("阿明喜欢冰美式", after)
        self.assertIn("阿明改喝拿铁了", after)
        self.assertEqual(corrected["revision"], 2)

        await self.service.delete(corrected["fact_id"])
        self.assertEqual(await self.service.recall_block("阿明喝什么", scope=SCOPE), "")


if __name__ == "__main__":
    unittest.main()
