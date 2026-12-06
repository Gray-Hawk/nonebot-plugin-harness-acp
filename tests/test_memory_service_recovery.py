"""MemoryService 恢复路径回归：成功重建清理 ``_index_error``，成功原生查询清理 ``_index_failure``。

全部跑**真实** ``qdrant_edge`` 0.9.0，覆盖两条恢复路径：

* S1 夹具在真实数据目录里写出一个活动的 ``facts_0001``，随后把 ``index_state.json``
  覆写成损坏字节；服务启动后 ``ensure_model`` 按关闭式失败置
  ``_index_error=IndexStateError``。随后分别走两条公开恢复入口
  （``service.reindex()`` 与 ``service.maintain("rebuild")``），要求同一进程的下一次
  召回真的回到向量通道（``degraded`` 为空、命中带 ``vector_similarity``）且
  ``status()["index"]["state"] == "ready"``；失败与 dry-run 必须保留原错误状态。
* S2 先在真实查询边界注入一次 ``RuntimeError``，再解障成功召回，要求
  ``status()["index"]["last_error"]`` 清为 ``null``。

注入点只在原生调用边界（``rebuild``／``search``），其余全部走真实实现。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.embedding import model_fingerprint  # noqa: E402
from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:  # 真实 Edge 是可选依赖：宿主 venv 没有它时整类跳过
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False

SCOPE = "qqtpc:group:1001"
DIM = 4
MODEL = "recovery-model"
FP = model_fingerprint(MODEL, DIM)
E1 = [1.0, 0.0, 0.0, 0.0]
E2 = [0.0, 1.0, 0.0, 0.0]


class TableEmbedding:
    """确定性嵌入：只替模型，不替索引。"""

    def __init__(self) -> None:
        self.table = {
            "阿明喜欢冰美式": list(E1),
            "阿明喜欢什么": list(E1),
            "小圆周末去杭州": list(E2),
        }

    @property
    def dim(self) -> int:
        return DIM

    async def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [list(self.table.get(str(text), E2)) for text in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        return None


class RecoveryIndex(FactIndex):
    """真实 Edge 索引；只在原生 ``rebuild``／``search`` 边界注入失败与计数。"""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        fail_rebuild: bool = False,
        fail_search: bool = False,
    ) -> None:
        self.fail_rebuild = bool(fail_rebuild)
        self.fail_search = bool(fail_search)
        self.rebuild_calls = 0
        super().__init__(data_dir)

    def rebuild(self, points: Any, *, fingerprint: str, vector_size: int) -> int:
        if self.fail_rebuild:
            raise RuntimeError("injected native rebuild failure")
        self.rebuild_calls += 1
        return super().rebuild(points, fingerprint=fingerprint, vector_size=vector_size)

    def search(
        self,
        scope: str,
        vector: Sequence[float],
        *,
        limit: int = 8,
        min_score: float = 0.0,
        subject_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.fail_search:
            raise RuntimeError("injected native search failure")
        return super().search(
            scope, vector, limit=limit, min_score=min_score, subject_id=subject_id
        )


def draft(text: str = "阿明喜欢冰美式", *, message_id: str = "m:901") -> FactDraft:
    return FactDraft(
        scope=SCOPE,
        kind="person",
        text=text,
        subject_id="u:7",
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=SCOPE, source_ts=1_700_000_000.0),),
    )


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class ServiceRecoveryCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.index_root = self.root / "data"
        self.store = MemoryStore(self.root / "facts.db")
        self.embedding = TableEmbedding()

    async def asyncTearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def make_service(self, index: Any, **overrides: Any) -> MemoryService:
        config = MemoryServiceConfig(
            enabled=True,
            data_dir=self.index_root,
            model_name=MODEL,
            model_dim=DIM,
            admin_enabled=False,
            **overrides,
        )
        return MemoryService(config, store=self.store, index=index, embedding=self.embedding)

    # ---------------------------------------------------------------- fixtures
    async def corrupt_state_after_seed(self) -> str:
        """真实建一代 ``facts_0001``（含一条已索引事实），然后把 state 覆写成损坏字节。"""
        fact = self.store.add_fact(draft()).fact
        seed = RecoveryIndex(self.index_root)
        try:
            seed.ensure_model(FP, DIM)
            seed.upsert(self.store.recall_records([fact.fact_id])[fact.fact_id], list(E1))
        finally:
            seed.close()
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FP)
        state_path = self.index_root / "index_state.json"
        self.assertTrue(state_path.is_file(), "真实 Edge 必须先落一份可信 state")
        state_path.write_bytes(b"{corrupt-state")
        return fact.fact_id

    async def assert_degraded_after_start(
        self, service: MemoryService, fact_id: str, error: str = "IndexStateError"
    ) -> None:
        await service.start()
        self.assertEqual(service.index_error, error)
        before = await service.recall("阿明喜欢冰美式", scope=SCOPE)
        self.assertIn(fact_id, {item.fact_id for item in before.facts})
        self.assertEqual(before.degraded, f"vector_unavailable:{error}")
        status = (await service.status())["index"]
        self.assertEqual(status["state"], f"error:{error}")

    async def seed_indexed_under_other_fingerprint(self) -> str:
        """真实建一代但指纹属于另一个模型：启动期 ``ensure_model`` 报指纹不符。"""
        other_fp = model_fingerprint("other-model", DIM)
        fact = self.store.add_fact(draft()).fact
        seed = RecoveryIndex(self.index_root)
        try:
            seed.ensure_model(other_fp, DIM)
            seed.upsert(self.store.recall_records([fact.fact_id])[fact.fact_id], list(E1))
        finally:
            seed.close()
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=other_fp)
        return fact.fact_id

    async def assert_vector_channel_recovered(
        self, service: MemoryService, fact_id: str
    ) -> None:
        self.assertIsNone(service.index_error, "成功重建后 _index_error 必须清理")
        result = await service.recall("阿明喜欢冰美式", scope=SCOPE)
        facts = {item.fact_id: item for item in result.facts}
        self.assertIn(fact_id, facts, "重建后事实必须仍可召回")
        self.assertEqual(result.degraded, "", "成功重建后不得继续走降级通道")
        self.assertIsNotNone(
            facts[fact_id].vector_similarity,
            "向量通道必须真的被使用（命中要带 vector_similarity）",
        )
        status = (await service.status())["index"]
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["version"], "facts_0002")
        self.assertIsNone(status["last_error"])


class RebuildRecoveryTests(ServiceRecoveryCase):
    async def test_legacy_reindex_clears_index_error_and_restores_vector_channel(self) -> None:
        fact_id = await self.corrupt_state_after_seed()
        service = self.make_service(RecoveryIndex(self.index_root))
        try:
            await self.assert_degraded_after_start(service, fact_id)
            receipt = await service.reindex()
            self.assertEqual(receipt["state"], "switched")
            self.assertEqual(receipt["facts"], 1)
            await self.assert_vector_channel_recovered(service, fact_id)
        finally:
            await service.stop()

    async def test_maintain_rebuild_clears_index_error_and_restores_vector_channel(self) -> None:
        fact_id = await self.corrupt_state_after_seed()
        service = self.make_service(RecoveryIndex(self.index_root))
        try:
            await self.assert_degraded_after_start(service, fact_id)
            report = await service.maintain("rebuild")
            self.assertIs(report["ok"], True, report)
            self.assertEqual(report["status"], "switched", report)
            self.assertEqual(report["written"], 1, report)
            await self.assert_vector_channel_recovered(service, fact_id)
        finally:
            await service.stop()

    async def test_failed_legacy_reindex_keeps_index_error(self) -> None:
        fact_id = await self.corrupt_state_after_seed()
        index = RecoveryIndex(self.index_root, fail_rebuild=True)
        service = self.make_service(index)
        try:
            await self.assert_degraded_after_start(service, fact_id)
            with self.assertRaises(RuntimeError) as captured:
                await service.reindex()
            self.assertIn("injected native rebuild failure", str(captured.exception))
            self.assertEqual(service.index_error, "IndexStateError")
            after = await service.recall("阿明喜欢冰美式", scope=SCOPE)
            self.assertEqual(after.degraded, "vector_unavailable:IndexStateError")
            self.assertEqual(
                (await service.status())["index"]["state"], "error:IndexStateError"
            )
        finally:
            await service.stop()

    async def test_failed_maintain_rebuild_keeps_index_error(self) -> None:
        fact_id = await self.corrupt_state_after_seed()
        index = RecoveryIndex(self.index_root, fail_rebuild=True)
        service = self.make_service(index)
        try:
            await self.assert_degraded_after_start(service, fact_id)
            with self.assertRaises(RuntimeError) as captured:
                await service.maintain("rebuild")
            self.assertIn("injected native rebuild failure", str(captured.exception))
            self.assertEqual(service.index_error, "IndexStateError")
            after = await service.recall("阿明喜欢冰美式", scope=SCOPE)
            self.assertEqual(after.degraded, "vector_unavailable:IndexStateError")
            self.assertEqual(
                (await service.status())["index"]["state"], "error:IndexStateError"
            )
        finally:
            await service.stop()

    async def test_maintain_rebuild_dry_run_keeps_index_error(self) -> None:
        fact_id = await self.corrupt_state_after_seed()
        state_path = self.index_root / "index_state.json"
        corrupt_bytes = state_path.read_bytes()
        index = RecoveryIndex(self.index_root)
        service = self.make_service(index)
        try:
            await self.assert_degraded_after_start(service, fact_id)
            report = await service.maintain("rebuild", dry_run=True)
            self.assertEqual(report["status"], "planned", report)
            self.assertEqual(index.rebuild_calls, 0, "dry-run 绝不能真写索引")
            self.assertEqual(state_path.read_bytes(), corrupt_bytes, "dry-run 不得改 state")
            self.assertEqual(service.index_error, "IndexStateError")
            after = await service.recall("阿明喜欢冰美式", scope=SCOPE)
            self.assertEqual(after.degraded, "vector_unavailable:IndexStateError")
            self.assertEqual(
                (await service.status())["index"]["state"], "error:IndexStateError"
            )
        finally:
            await service.stop()

    async def test_successful_rebuild_clears_fingerprint_mismatch(self) -> None:
        """指纹不符同样由真实重建解除：新代用当前模型重算，状态必须回到 ready。"""
        fact_id = await self.seed_indexed_under_other_fingerprint()
        service = self.make_service(RecoveryIndex(self.index_root))
        try:
            await self.assert_degraded_after_start(
                service, fact_id, error="IndexFingerprintMismatch"
            )
            receipt = await service.reindex()
            self.assertEqual(receipt["state"], "switched")
            await self.assert_vector_channel_recovered(service, fact_id)
        finally:
            await service.stop()

    async def test_maintain_inspect_does_not_clear_index_error(self) -> None:
        """“仅重建成功才清理”：巡检报告不是恢复入口。"""
        fact_id = await self.corrupt_state_after_seed()
        index = RecoveryIndex(self.index_root)
        service = self.make_service(index)
        try:
            await self.assert_degraded_after_start(service, fact_id)
            report = await service.maintain("inspect")
            self.assertEqual(report["status"], "corrupt", report)
            self.assertIs(report["ok"], False, report)
            self.assertEqual(index.rebuild_calls, 0)
            self.assertEqual(service.index_error, "IndexStateError")
        finally:
            await service.stop()


class NativeSearchRecoveryTests(ServiceRecoveryCase):
    async def test_native_search_success_clears_stale_last_error(self) -> None:
        index = RecoveryIndex(self.index_root)
        service = self.make_service(index)
        await service.start()
        try:
            fact = self.store.add_fact(draft()).fact
            await service.drain_jobs(limit=4)
            self.assertIsNotNone(self.store.get_fact(fact.fact_id).indexed_at)

            index.fail_search = True
            failed = await service.recall("阿明喜欢什么", scope=SCOPE)
            self.assertTrue(failed.is_empty, "原生查询失败必须关闭式空置")
            self.assertEqual(failed.reason, "error")
            failed_status = (await service.status())["index"]
            self.assertIn(
                "injected native search failure", str(failed_status["last_error"])
            )

            index.fail_search = False
            recovered = await service.recall("阿明喜欢什么", scope=SCOPE)
            self.assertIn(fact.fact_id, {item.fact_id for item in recovered.facts})
            self.assertEqual(recovered.degraded, "")
            recovered_status = (await service.status())["index"]
            self.assertIsNone(
                recovered_status["last_error"],
                "原生查询成功后 last_error 必须清为 null（交付文档契约）",
            )
            self.assertEqual(recovered_status["state"], "ready")
        finally:
            await service.stop()


if __name__ == "__main__":
    unittest.main()
