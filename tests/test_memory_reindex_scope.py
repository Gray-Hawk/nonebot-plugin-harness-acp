"""全量 reindex 回归：防止局部重建丢掉其他 scope 的向量，并覆盖删除状态边界。

两个 scope 各 1 条事实时，若按单个 scope 重建并切换集合，会静默丢掉其他 scope 的向量。
因此 service／admin／CLI 统一收敛为全量重建，不提供 scope 可选参数。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:
    import qdrant_edge  # noqa: F401

    _HAS_QDRANT = True
except Exception:  # noqa: BLE001
    _HAS_QDRANT = False

S1 = "qqtpc:group:1"
S2 = "qqtpc:group:2"


class FixedEmbedding:
    """确定性 4 维嵌入：所有文本同方向，保证向量通道必然命中。"""

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        return None


class RecordingIndex:
    """记录 rebuild 收到的点，用来断言"全量重建"而不是"局部重建"。"""

    def __init__(self) -> None:
        self.prepared: list[tuple[str, int]] = []
        self.rebuilt: list[list[str]] = []
        self.collection = "facts_0001"

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.prepared.append((fingerprint, int(vector_size)))

    @property
    def active_collection(self) -> str:
        return self.collection

    def rebuild(self, points, *, fingerprint: str, vector_size: int) -> int:
        rows = [(str(fact["fact_id"]), str(fact["scope"])) for fact, _ in points]
        self.rebuilt.append([scope for _, scope in rows])
        self.collection = "facts_0002"
        return len(rows)

    def close(self) -> None:
        return None


def _draft(scope: str, text: str, message_id: str) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind="person",
        text=text,
        subject_id="u:1",
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, quoted_text=text),),
    )


class ReindexFullRebuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_rebuild_receives_points_from_every_scope(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MemoryStore(root / "facts.db")
            self.addCleanup(store.close)
            index = RecordingIndex()
            service = MemoryService(
                MemoryServiceConfig(
                    enabled=True,
                    data_dir=root / "data",
                    model_name="fixed",
                    model_dim=4,
                    admin_enabled=False,
                ),
                store=store,
                index=index,
                embedding=FixedEmbedding(),
            )
            await service.start()
            self.addAsyncCleanup(service.stop)
            store.add_fact(_draft(S1, "阿明喜欢冰美式", "m:1"))
            store.add_fact(_draft(S2, "小红喜欢拿铁", "m:2"))

            await service.reindex()

            self.assertEqual(len(index.rebuilt), 1)
            self.assertEqual(
                sorted(index.rebuilt[0]),
                sorted([S1, S2]),
                "全量重建必须包含所有 scope 的点，否则切换集合会丢向量",
            )

    async def test_reindex_no_longer_accepts_a_scope(self) -> None:
        """局部重建入口必须消失：可选参数是这次数据丢失的来源。"""
        service = MemoryService(MemoryServiceConfig(enabled=False))
        with self.assertRaises(TypeError):
            await service.reindex(scope=S1)  # type: ignore[call-arg]


@unittest.skipUnless(_HAS_QDRANT, "qdrant-edge-py is not installed")
class ReindexKeepsOtherScopesTests(unittest.IsolatedAsyncioTestCase):
    """真实嵌入式 Qdrant Edge：两 scope 各 1 条，全量重建后都要能检索到。"""

    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = MemoryStore(root / "facts.db")
        self.service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=root / "data",
                model_name="fixed",
                model_dim=4,
                admin_enabled=False,
            ),
            store=self.store,
            embedding=FixedEmbedding(),
        )
        await self.service.start()

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        self._tmp.cleanup()

    async def _count(self, scope: str) -> int:
        return len(await self.service.search("随便问问", scope=scope, limit=5))

    async def test_reindex_keeps_both_scopes_searchable(self) -> None:
        self.store.add_fact(_draft(S1, "阿明喜欢冰美式", "m:1"))
        self.store.add_fact(_draft(S2, "小红喜欢拿铁", "m:2"))
        await self.service.drain_jobs()
        before = [await self._count(S1), await self._count(S2)]
        self.assertEqual(before, [1, 1], "前置条件：两个 scope 都必须先能检索到")

        await self.service.reindex()

        after = [await self._count(S1), await self._count(S2)]
        self.assertEqual(after, [1, 1], "全量重建后两个 scope 的向量都必须还在")


class DeleteReceiptTests(unittest.IsolatedAsyncioTestCase):
    """delete 回执必须是真实且有界的结果，不能靠永久增长的 ID 集合。"""

    async def _service(self, index) -> MemoryService:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        store = MemoryStore(root / "facts.db")
        self.addCleanup(store.close)
        service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=root / "data",
                model_name="fixed",
                model_dim=4,
                admin_enabled=False,
            ),
            store=store,
            index=index,
            embedding=FixedEmbedding(),
        )
        await service.start()
        self.addAsyncCleanup(service.stop)
        return service

    async def test_delete_reports_index_result_without_unbounded_state(self) -> None:
        index = RecordingIndex()
        index.delete = lambda fact_id: None  # type: ignore[attr-defined]
        service = await self._service(index)
        fact = service.store.add_fact(_draft(S1, "阿明喜欢冰美式", "m:1")).fact

        result = await service.delete(fact.fact_id)

        self.assertTrue(result["deleted"])
        self.assertIs(result["index_deleted"], True)
        self.assertFalse(
            hasattr(service, "_index_deleted"), "不得保留永久增长的已删除 ID 集合"
        )
        self.assertFalse(
            hasattr(service, "_index_delete_failed"), "不得保留只写不读的失败 ID 集合"
        )

    async def test_delete_reports_false_when_index_delete_fails(self) -> None:
        index = RecordingIndex()

        def boom(fact_id: str) -> None:
            raise RuntimeError("qdrant down")

        index.delete = boom  # type: ignore[attr-defined]
        service = await self._service(index)
        fact = service.store.add_fact(_draft(S1, "阿明喜欢冰美式", "m:1")).fact

        result = await service.delete(fact.fact_id)

        self.assertTrue(result["deleted"])
        self.assertIs(result["index_deleted"], False)


if __name__ == "__main__":
    unittest.main()
