"""MemoryService × 真实 Qdrant Edge：事件循环隔离、单写串行、失败传播与降级可见性。

本文件只跑**真实** ``qdrant_edge``（0.9.0）：每个用例都通过 ``MemoryService`` 打开真实
Edge shard，写入／查询／重建／关闭都是原生实现。延迟与观测注入点全部落在**原生调用
边界**（``FactIndex.ensure_model``／``_run_search``／``_flush``／``rebuild``／``close``），
延迟之外照旧调用 ``super()``，因此不是用 mock 冒充原生通过。

覆盖以下四类行为：

* 服务走真实 ``FactIndex``／Edge exact，公共契约不变（CRUD、scope、subject、cutoff、
  混合召回、重开、重复 close 都在真实索引上验证）；
* 所有会阻塞的 Edge 原生调用都离开 NB 事件循环（心跳间隔 + 线程身份双重证据）；
* 单写串行；``stop()`` 与在途原生写入的并发窗口不冻结事件循环、不在写入未收尾时
  关闭 shard，并且把“没关成”显式记下来；
* 向量区故障不静默退化成 FTS-only：``RecallResult.degraded`` 带原因，原生查询失败
  时召回空置并在 ``status()["index"]["last_error"]`` 留痕。
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:  # 真实 Edge 是可选依赖：宿主 venv 没有它时整类跳过
    import qdrant_edge  # noqa: F401
    from importlib.metadata import version as _pkg_version

    _EDGE_VERSION = _pkg_version("qdrant-edge-py")
    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _EDGE_VERSION = ""
    _HAS_EDGE = False

SCOPE = "qqtpc:group:1001"
OTHER_SCOPE = "qqtpc:group:2002"
DIM = 4
E1 = [1.0, 0.0, 0.0, 0.0]
E2 = [0.0, 1.0, 0.0, 0.0]
E3 = [0.0, 0.0, 1.0, 0.0]
E4 = [0.0, 0.0, 0.0, 1.0]


# --------------------------------------------------------------------------- 替身（只替模型）
class TableEmbedding:
    """确定性嵌入：按正文查表，查不到落到 E4。模型本身不在本卡验收范围内。"""

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = dict(table or {})
        self.calls: list[list[str]] = []
        self._closed = False

    @property
    def dim(self) -> int:
        return DIM

    @property
    def closed(self) -> bool:
        return self._closed

    async def embed(self, texts: Iterable[str]) -> list[list[float]]:
        batch = [str(text) for text in texts]
        self.calls.append(batch)
        return [list(self.table.get(text, E4)) for text in batch]

    async def close(self, *, timeout: float | None = None) -> None:
        self._closed = True


# ------------------------------------------------------------------ 真实 Edge ＋ 原生边界探针
class ProbeIndex(FactIndex):
    """真实 Edge 索引，只在原生调用边界加延迟与观测。

    ``stall_writes`` 非空时，原生 ``flush`` 会先发信号再等闸门——模拟真实世界里
    （大盘、慢盘、fsync 抖动）一次写入在原生长调用里迟迟不返回的窗口。
    """

    def __init__(
        self,
        data_dir: Path | str,
        *,
        ensure_delay: float = 0.0,
        query_delay: float = 0.0,
        close_delay: float = 0.0,
        stall_seconds: float = 10.0,
    ) -> None:
        self.ensure_delay = float(ensure_delay)
        self.query_delay = float(query_delay)
        self.close_delay = float(close_delay)
        self.stall_seconds = float(stall_seconds)
        self.stall_writes: threading.Event | None = None
        self.write_stalled = threading.Event()
        self.threads: dict[str, set[int]] = {}
        self.spans: list[tuple[str, float, float]] = []
        self.native_active = 0
        self.native_peak = 0
        self.write_active = 0
        self.write_peak = 0
        self.closed_count = 0
        self.close_overlapped_native = False
        self._guard = threading.Lock()
        super().__init__(data_dir)

    # ---------------------------------------------------------------- 观测工具
    @contextlib.contextmanager
    def _native(self, name: str):
        started = time.perf_counter()
        with self._guard:
            self.native_active += 1
            self.native_peak = max(self.native_peak, self.native_active)
            self.threads.setdefault(name, set()).add(threading.get_ident())
            active_others = self.native_active - 1
        try:
            yield active_others
        finally:
            with self._guard:
                self.native_active -= 1
                self.spans.append((name, started, time.perf_counter()))

    @contextlib.contextmanager
    def _write_request(self, name: str):
        with self._guard:
            self.write_active += 1
            self.write_peak = max(self.write_peak, self.write_active)
        try:
            yield
        finally:
            with self._guard:
                self.write_active -= 1

    def break_native_query(self) -> None:
        """把底层 shard 关掉：后续原生 query 会真实失败（不是注入的假异常）。"""
        generation = self._generation
        if generation is not None:
            generation.shard.close()

    # ---------------------------------------------------------------- 原生边界
    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        with self._native("ensure_model"):
            if self.ensure_delay:
                time.sleep(self.ensure_delay)
            return super().ensure_model(fingerprint, vector_size)

    def upsert(self, fact: Any, vector: Any) -> None:
        with self._write_request("upsert"):
            return super().upsert(fact, vector)

    def delete(self, fact_id: str) -> None:
        with self._write_request("delete"):
            return super().delete(fact_id)

    def rebuild(self, points: Any, *, fingerprint: str, vector_size: int) -> int:
        with self._write_request("rebuild"):
            return super().rebuild(points, fingerprint=fingerprint, vector_size=vector_size)

    def _flush(self, generation: Any) -> None:
        with self._native("flush"):
            gate = self.stall_writes
            if gate is not None:
                self.write_stalled.set()
                gate.wait(self.stall_seconds)
            return super()._flush(generation)

    def _run_search(self, generation: Any, request: Any):
        with self._native("query"):
            if self.query_delay:
                time.sleep(self.query_delay)
            return super()._run_search(generation, request)

    def close(self) -> None:
        # ``active_others`` 在进入原生 close 的瞬间取值：>0 表示还有另一个原生调用在跑。
        with self._native("close") as active_others:
            if active_others > 0:
                self.close_overlapped_native = True
            if self.close_delay:
                time.sleep(self.close_delay)
            self.closed_count += 1
            return super().close()


# --------------------------------------------------------------------------- 心跳工具
async def run_with_heartbeat(
    awaitable: Any, *, interval: float = 0.005, drain: float = 0.05
) -> list[float]:
    """跑一个 awaitable，同时按固定节拍打心跳，返回每拍被拖延的时间（秒）。

    数值是“本该醒来的时刻”与“真正醒来时刻”之差：只要被测调用把事件循环占住，
    对应那一拍就会被显著拖延；收尾时再多等 ``drain`` 秒，让最后一段阻塞也被记下来。
    """
    lag: list[float] = []
    stop = asyncio.Event()

    async def beat() -> None:
        loop = asyncio.get_running_loop()
        expected = loop.time() + interval
        while not stop.is_set():
            await asyncio.sleep(max(0.0, expected - loop.time()))
            now = loop.time()
            lag.append(max(0.0, now - expected))
            expected = now + interval

    task = asyncio.create_task(beat())
    await asyncio.sleep(0)  # 让心跳先跑起来，再进被测调用
    try:
        await awaitable
    finally:
        await asyncio.sleep(drain)
        stop.set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    return lag


async def wait_until(predicate: Callable[[], bool], *, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.005)
    return predicate()


def draft(
    text: str,
    *,
    scope: str = SCOPE,
    subject: str | None = "u:7",
    message_id: str = "m:101",
    valid_from: Any = None,
    valid_to: Any = None,
) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind="person",
        text=text,
        subject_id=subject,
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0),),
        valid_from=valid_from,
        valid_to=valid_to,
    )


class EdgeServiceCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.embedding = TableEmbedding(
            {
                "阿明喜欢冰美式": E1,
                "小圆周末去杭州": E2,
                "群里决定周五团建": E3,
                "阿明讨厌加班": E1,
                "阿明曾经喜欢速溶咖啡": E1,
                "阿明计划明年去看雪": E1,
                "阿明喜欢什么": E1,
                "阿明喜欢杭州": E2,
                "出行计划": E2,
            }
        )
        self.index = ProbeIndex(self.root / "data")

    async def asyncTearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def make_service(
        self,
        *,
        index: Any = None,
        embedding: Any = None,
        **overrides: Any,
    ) -> MemoryService:
        config = MemoryServiceConfig(
            enabled=True,
            data_dir=self.root / "data",
            model_name="test-model",
            model_dim=DIM,
            admin_enabled=False,
            **overrides,
        )
        return MemoryService(
            config,
            store=self.store,
            index=self.index if index is None else index,
            embedding=self.embedding if embedding is None else embedding,
        )

    async def seed(self, *drafts: FactDraft, service: MemoryService | None = None) -> list[str]:
        """权威库写入 ＋ 真实 Edge 向量化（走服务自己的写队列）。"""
        target = service or getattr(self, "service", None)
        ids = [self.store.add_fact(item).fact.fact_id for item in drafts]
        await target.drain_jobs(limit=max(4, len(ids) * 4))
        return ids


# =========================================================== 1. 启动：原生准备离开事件循环
@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class StartLeavesTheLoopTests(EdgeServiceCase):
    async def test_start_prepares_the_real_edge_index_outside_the_event_loop(self) -> None:
        """真实 Edge 首次建 generation 很慢时，事件循环的抖动必须仍由心跳证明为“没被占住”。"""
        self.index.ensure_delay = 0.40
        service = self.make_service()
        loop_thread = threading.get_ident()

        gaps = await run_with_heartbeat(service.start())
        try:
            self.assertTrue(service.started)
            self.assertLess(
                max(gaps), 0.20, f"启动期事件循环被原生 ensure_model 占了 {max(gaps):.3f}s"
            )
            self.assertNotIn(
                loop_thread,
                self.index.threads.get("ensure_model", set()),
                "ensure_model 仍在事件循环线程里执行",
            )
            # 真实 Edge 确实建好了：查询能落到原生实现上
            fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact
            await service.drain_jobs(limit=4)
            hits = await asyncio.to_thread(
                self.index.search, SCOPE, E1, limit=5, subject_id=None
            )
            self.assertEqual([hit["fact_id"] for hit in hits], [fact.fact_id])
        finally:
            await service.stop()


# ================================================= 2. 关闭：原生 close 同样离开事件循环
@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class StopLeavesTheLoopTests(EdgeServiceCase):
    async def test_stop_closes_the_real_edge_shard_outside_the_event_loop(self) -> None:
        self.index.close_delay = 0.40
        service = self.make_service()
        await service.start()
        loop_thread = threading.get_ident()

        gaps = await run_with_heartbeat(service.stop())
        self.assertLess(max(gaps), 0.20, f"关闭期事件循环被原生 close 占了 {max(gaps):.3f}s")
        self.assertEqual(self.index.closed_count, 1, "真实 close 必须真的发生过")
        self.assertNotIn(loop_thread, self.index.threads.get("close", set()))

        gaps = await run_with_heartbeat(service.stop())
        self.assertLess(max(gaps), 0.20)
        self.assertEqual(self.index.closed_count, 1, "重复 close 必须幂等")

    async def test_stop_does_not_freeze_the_loop_while_a_native_write_is_in_flight(self) -> None:
        """写入卡在原生长调用里、stop 同时进来：旧实现会在 close 上冻住事件循环。"""
        self.index.stall_seconds = 1.0
        service = self.make_service(write_timeout=0.25)
        await service.start()
        self.store.add_fact(draft("阿明喜欢冰美式"))
        self.index.stall_writes = threading.Event()
        try:
            drain = asyncio.create_task(service.drain_jobs(limit=4))
            self.assertTrue(await wait_until(self.index.write_stalled.is_set))

            gaps = await run_with_heartbeat(service.stop())
            # 原生写入仍悬停时 stop 必须有界返回；旧实现会一直卡在 close 上
            self.assertLess(max(gaps), 0.20, f"stop 期事件循环被冻住 {max(gaps):.3f}s")
            self.assertEqual(service.close_error, "inflight_write")
            self.assertEqual(self.index.closed_count, 0, "写入未收尾时绝不能关闭 shard")
            self.assertFalse(self.index.close_overlapped_native)

            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await drain
        finally:
            self.index.stall_writes.set()
            await wait_until(lambda: self.index.native_active == 0, timeout=5.0)

    async def test_stop_waits_for_a_slow_write_then_closes_after_it_finishes(self) -> None:
        """写入只是慢（但超过写超时）：stop 有界等到它收尾再关 shard，顺序不许颠倒。"""
        self.index.stall_seconds = 3.0
        service = self.make_service(write_timeout=0.30)
        await service.start()
        self.store.add_fact(draft("阿明喜欢冰美式"))
        self.index.stall_writes = threading.Event()
        release = threading.Timer(0.50, self.index.stall_writes.set)
        release.daemon = True
        try:
            drain = asyncio.create_task(service.drain_jobs(limit=4))
            self.assertTrue(await wait_until(self.index.write_stalled.is_set))
            release.start()

            gaps = await run_with_heartbeat(service.stop())
            self.assertLess(max(gaps), 0.12, f"stop 期事件循环被冻住 {max(gaps):.3f}s")
            self.assertIsNone(service.close_error)
            self.assertEqual(self.index.closed_count, 1)
            self.assertFalse(self.index.close_overlapped_native, "close 与原生写入重叠了")

            flush_end = max(end for name, _, end in self.index.spans if name == "flush")
            close_start = min(start for name, start, _ in self.index.spans if name == "close")
            self.assertGreater(close_start, flush_end, "close 必须发生在写入收尾之后")

            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await drain
        finally:
            release.cancel()
            self.index.stall_writes.set()
            await wait_until(lambda: self.index.native_active == 0, timeout=5.0)


# ============================================================ 3. 写队列：单写者在原生边界串行
@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class ReadWriteWindowTests(EdgeServiceCase):
    """查询与写入并发的窗口：循环不卡、两个请求的 scope 不互相串。"""

    async def test_slow_native_query_does_not_block_the_loop(self) -> None:
        self.index.query_delay = 0.30
        service = self.make_service()
        await service.start()
        try:
            await self.seed(draft("阿明喜欢冰美式"), service=service)
            loop_thread = threading.get_ident()
            lag = await run_with_heartbeat(service.recall("阿明喜欢什么", scope=SCOPE))
            self.assertLess(max(lag), 0.20, f"召回期事件循环被原生 query 占了 {max(lag):.3f}s")
            self.assertNotIn(loop_thread, self.index.threads.get("query", set()))
        finally:
            await service.stop()

    async def test_concurrent_reads_during_a_slow_write_keep_their_own_scope(self) -> None:
        service = self.make_service(write_timeout=5.0)
        await service.start()
        try:
            mine, theirs = await self.seed(
                draft("阿明喜欢冰美式", message_id="m:101"),
                draft("小圆周末去杭州", scope=OTHER_SCOPE, subject="u:8", message_id="m:102"),
                service=service,
            )
            self.index.stall_seconds = 3.0
            self.index.stall_writes = threading.Event()
            self.index.write_stalled.clear()
            release = threading.Timer(0.25, self.index.stall_writes.set)
            release.daemon = True
            fresh = self.store.add_fact(draft("阿明喜欢手冲咖啡", message_id="m:103")).fact
            write = asyncio.create_task(service.drain_jobs(limit=4))
            try:
                self.assertTrue(await wait_until(self.index.write_stalled.is_set))
                release.start()
                loop_thread = threading.get_ident()
                reads = asyncio.gather(
                    service.recall("阿明喜欢什么", scope=SCOPE),
                    service.recall("出行计划", scope=OTHER_SCOPE),
                )
                lag = await run_with_heartbeat(reads)
                left, right = reads.result()
                self.assertLess(max(lag), 0.20, f"读写并发窗口把事件循环占了 {max(lag):.3f}s")
                self.assertEqual([item.fact_id for item in left.facts], [mine])
                self.assertEqual([item.fact_id for item in right.facts], [theirs])
                self.assertNotIn(loop_thread, self.index.threads.get("query", set()))
                self.assertNotIn(loop_thread, self.index.threads.get("flush", set()))
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(write, timeout=10.0)
                self.assertIsNotNone(self.store.get_fact(fresh.fact_id).indexed_at)
            finally:
                release.cancel()
                self.index.stall_writes.set()
                await wait_until(lambda: self.index.native_active == 0, timeout=5.0)
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await write
        finally:
            await service.stop()


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class SingleWriterTests(EdgeServiceCase):
    async def test_concurrent_writes_never_overlap_at_the_native_boundary(self) -> None:
        service = self.make_service()
        await service.start()
        ids = await self.seed(
            draft("阿明喜欢冰美式", message_id="m:101"),
            draft("小圆周末去杭州", subject="u:8", message_id="m:102"),
            draft("群里决定周五团建", subject=None, message_id="m:103"),
            service=service,
        )
        try:
            await asyncio.gather(
                service.correct(
                    ids[0], text="阿明改喝拿铁了",
                    sources=[{"message_id": "m:201", "scope": SCOPE}],
                ),
                service.retract(ids[1], reason="manual"),
                service.delete(ids[2]),
                service.reindex(),
            )
            self.assertEqual(self.index.write_peak, 1, "同一时刻只允许一个写入进原生索引")
            active = self.index.active_collection
            self.assertTrue(active)
        finally:
            await service.stop()


# ================================================ 4. 降级与失败：不许悄悄变成“正常 FTS-only”
@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class DegradedSignalTests(EdgeServiceCase):
    async def test_vector_unavailable_is_reported_instead_of_looking_normal(self) -> None:
        """真实故障：索引指纹与当前模型不一致 → 向量通道不可用。"""
        blocked = ProbeIndex(self.root / "data")
        blocked.ensure_model("other-model-fingerprint", DIM)
        blocked.close()

        service = self.make_service(index=blocked)
        await service.start()
        try:
            self.assertEqual(service.index_error, "IndexFingerprintMismatch")
            fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact
            self.store.mark_indexed(fact.fact_id, embedding_fingerprint=service.embedding_fingerprint)
            with self.assertLogs("memory.service", level="WARNING") as captured:
                result = await service.recall("阿明喜欢什么", scope=SCOPE)
            self.assertFalse(result.is_empty, "FTS 命中仍要交付，不能整块空掉")
            self.assertEqual(result.degraded, "vector_unavailable:IndexFingerprintMismatch")
            self.assertIn("degraded", " ".join(captured.output).lower())
            self.assertIn("vector_unavailable:IndexFingerprintMismatch", " ".join(captured.output))
            self.assertNotIn("%s", " ".join(captured.output))
            self.assertEqual((await service.status())["index"]["state"],
                             "error:IndexFingerprintMismatch")
        finally:
            await service.stop()

    async def test_native_query_failure_stays_empty_and_is_visible(self) -> None:
        """原生查询真的炸了：召回空置（绝不 FTS-only），并且 status 留下最近失败。"""
        service = self.make_service()
        await service.start()
        try:
            fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact
            await service.drain_jobs(limit=4)
            self.assertIsNotNone(self.store.get_fact(fact.fact_id).indexed_at)
            self.index.break_native_query()

            result = await service.recall("阿明喜欢什么", scope=SCOPE)
            self.assertTrue(result.is_empty, "向量区故障时不得悄悄退化成 FTS-only 结果")
            self.assertEqual(result.reason, "error")
            status = await service.status()
            self.assertIn("IndexStateError", str(status["index"].get("last_error") or ""))
        finally:
            await service.stop()

    async def test_native_write_failure_is_never_a_silent_success(self) -> None:
        """原生写入/删除失败必须留下可查痕迹，不能“看起来成功”。"""
        from nonebot_plugin_harness_acp.memory.models import JobKind

        service = self.make_service()
        await service.start()
        try:
            kept = self.store.add_fact(draft("阿明喜欢冰美式", message_id="m:101")).fact
            await service.drain_jobs(limit=4)
            self.assertIsNotNone(self.store.get_fact(kept.fact_id).indexed_at)

            self.index.break_native_query()  # shard 已关：后续原生写入会真实失败
            broken = self.store.add_fact(draft("小圆周末去杭州", subject="u:8", message_id="m:102")).fact
            await service.drain_jobs(limit=4)
            self.assertIsNone(
                self.store.get_fact(broken.fact_id).indexed_at,
                "原生 upsert 失败不得把事实标成已索引",
            )
            codes = [job.last_error_code for job in self.store.list_jobs(kind=JobKind.EMBED)]
            self.assertTrue(
                any("IndexStateError" in str(code) or "FactIndexError" in str(code) for code in codes),
                f"写入失败必须落到任务错误码：{codes}",
            )

            receipt = await service.delete(kept.fact_id)
            self.assertTrue(receipt["deleted"])
            self.assertIs(
                receipt["index_deleted"], False,
                "原生删除失败时回执必须是 False，而不是静默的“已处理”",
            )
        finally:
            await service.stop()


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class EmbeddingBoundaryTests(EdgeServiceCase):
    """服务内的同步本地 BGE 推理同样不能落在事件循环线程上。"""

    class _Backend:
        def __init__(self) -> None:
            self.threads: set[int] = set()
            self.calls = 0

        def embed(self, texts):
            self.threads.add(threading.get_ident())
            self.calls += 1
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def close(self) -> None:  # pragma: no cover - 由 EmbeddingWorker 调
            return None

    async def test_local_inference_runs_on_its_own_worker_thread(self) -> None:
        from nonebot_plugin_harness_acp.memory.embedding import EmbeddingWorker

        backend = self._Backend()
        worker = EmbeddingWorker(backend, timeout_seconds=5.0, dim=DIM)
        service = self.make_service(embedding=worker)
        await service.start()
        try:
            loop_thread = threading.get_ident()
            fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact  # 写入侧推理
            await service.drain_jobs(limit=4)
            result = await service.recall("阿明喜欢什么", scope=SCOPE)  # 读取侧推理
            self.assertFalse(result.is_empty)
            self.assertGreaterEqual(backend.calls, 2, "写入与读取都应触发本地推理")
            self.assertNotIn(loop_thread, backend.threads, "同步推理跑在了事件循环线程上")
            self.assertIsNotNone(self.store.get_fact(fact.fact_id).indexed_at)
        finally:
            await service.stop()


# ==================================================== 5. 真实 Edge 上的服务契约（不得回归）
@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行")
class RealEdgeContractTests(EdgeServiceCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.service = self.make_service()
        await self.service.start()

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        await super().asyncTearDown()

    async def test_crud_through_the_real_index(self) -> None:
        (fact_id,) = await self.seed(draft("阿明喜欢冰美式"))
        self.assertEqual(
            [row["fact_id"] for row in await self.service.search("阿明喜欢冰美式", scope=SCOPE)],
            [fact_id],
        )

        corrected = await self.service.correct(
            fact_id, text="阿明改喝拿铁了", sources=[{"message_id": "m:202", "scope": SCOPE}]
        )
        self.assertEqual(corrected["revision"], 2)
        block = await self.service.recall_block("阿明改喝拿铁", scope=SCOPE)
        self.assertIn("阿明改喝拿铁了", block)
        self.assertNotIn("阿明喜欢冰美式", block)

        retracted = await self.service.retract(corrected["fact_id"], reason="manual")
        self.assertEqual(retracted["status"], "retracted")
        self.assertEqual(await self.service.recall_block("阿明改喝拿铁", scope=SCOPE), "")

        (other,) = await self.seed(draft("群里决定周五团建", subject=None, message_id="m:103"))
        self.assertIn("周五团建", await self.service.recall_block("周五团建", scope=SCOPE))
        deleted = await self.service.delete(other)
        self.assertTrue(deleted["deleted"])
        self.assertTrue(deleted["index_deleted"], "真实索引删除结果必须是 True")
        self.assertEqual(await self.service.recall_block("周五团建", scope=SCOPE), "")

    async def test_scope_subject_and_cutoff_semantics_are_unchanged(self) -> None:
        (mine, expired, future) = await self.seed(
            draft("阿明喜欢冰美式", message_id="m:101"),
            draft("阿明曾经喜欢速溶咖啡", message_id="m:102", valid_to="2020-01-01"),
            draft("阿明计划明年去看雪", message_id="m:103", valid_from="2099-01-01"),
        )
        (elsewhere,) = await self.seed(
            draft("阿明讨厌加班", scope=OTHER_SCOPE, message_id="m:201")
        )

        result = await self.service.recall("阿明喜欢什么", scope=SCOPE)
        self.assertEqual([item.fact_id for item in result.facts], [mine])
        dropped = {(item.fact_id, item.reason) for item in result.dropped}
        self.assertIn((expired, "expired"), dropped)
        self.assertIn((future, "not_yet_valid"), dropped)
        self.assertNotIn(elsewhere, {item.fact_id for item in result.facts})

        # 人物过滤：同一逻辑域里按 subject 收窄（索引侧原生过滤 ＋ 回读复核）
        (other_person,) = await self.seed(
            draft("小圆周末去杭州", subject="u:8", message_id="m:301")
        )
        narrowed = await self.service.recall("阿明喜欢什么", scope=SCOPE, subject_id="u:8")
        self.assertEqual([item.fact_id for item in narrowed.facts], [])
        narrowed_query = await self.service.recall("出行计划", scope=SCOPE, subject_id="u:8")
        self.assertEqual([item.fact_id for item in narrowed_query.facts], [other_person])

    async def test_mixed_fts_and_vector_recall_keeps_both_channels(self) -> None:
        fts_only, vector_only = await self.seed(
            draft("阿明喜欢冰美式", message_id="m:101"),
            draft("小圆周末去杭州", subject="u:8", message_id="m:102"),
        )
        result = await self.service.recall("阿明喜欢杭州", scope=SCOPE)
        by_id = {item.fact_id: item for item in result.facts}
        self.assertEqual(set(by_id), {fts_only, vector_only})
        self.assertGreater(by_id[fts_only].fts_score, 0.0)
        self.assertEqual(by_id[fts_only].vector_similarity, 0.0)
        self.assertGreater(by_id[vector_only].vector_similarity, 0.9)
        self.assertTrue(result.block.startswith("【记忆参考】"))
        for item in result.facts:
            self.assertTrue(item.source_refs, "召回事实必须带 NB m:id 来源")
            for ref in item.source_refs:
                self.assertTrue(ref.startswith("m:"), ref)
                self.assertIn(ref, result.block)

    async def test_vectors_survive_a_restart_and_close_is_repeatable(self) -> None:
        (fact_id,) = await self.seed(draft("阿明喜欢冰美式"))
        await self.service.stop()
        await self.service.stop()  # 重复关闭

        reopened_index = ProbeIndex(self.root / "data")
        reopened = self.make_service(index=reopened_index)
        await reopened.start()
        try:
            status = await reopened.status()
            self.assertEqual(status["index"]["state"], "ready")
            self.assertEqual(status["facts"]["active"], 1)
            rows = await reopened.search("阿明喜欢什么", scope=SCOPE)
            self.assertEqual([row["fact_id"] for row in rows], [fact_id])
            # 重开后新写入仍走同一个真实 generation
            fresh = self.store.add_fact(draft("小圆周末去杭州", subject="u:8", message_id="m:9")).fact
            await reopened.drain_jobs(limit=4)
            self.assertIsNotNone(self.store.get_fact(fresh.fact_id).indexed_at)
            hits = await asyncio.to_thread(
                reopened_index.search, SCOPE, E2, limit=5, subject_id=None
            )
            self.assertIn(fresh.fact_id, {hit["fact_id"] for hit in hits})
        finally:
            await reopened.stop()
            await reopened.stop()
        self.service = reopened  # 交给 tearDown 收尾（已停止，幂等）

    async def test_reindex_switches_generation_and_keeps_every_scope(self) -> None:
        await self.seed(
            draft("阿明喜欢冰美式", message_id="m:101"),
            draft("小圆周末去杭州", scope=OTHER_SCOPE, message_id="m:102"),
        )
        before = self.index.active_collection
        report = await self.service.reindex()
        self.assertEqual(report["state"], "switched")
        self.assertEqual(report["facts"], 2)
        self.assertEqual(report["previous_version"], before)
        self.assertNotEqual(report["active_version"], before)
        self.assertEqual(self.index.write_peak, 1)
        hits = await asyncio.to_thread(self.index.search, OTHER_SCOPE, E2, limit=5, subject_id=None)
        self.assertEqual(len(hits), 1, "全量重建不得丢掉任何 scope")


if __name__ == "__main__":
    unittest.main()
