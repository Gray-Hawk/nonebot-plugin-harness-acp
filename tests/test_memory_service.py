"""NB 进程内记忆服务门面（C 段）：启动关闭、单写队列、召回空置与事务。

真实 SQLite 权威库；索引与嵌入用可断言的替身（不打开 Qdrant、不加载模型）。
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.embedding import EmbeddingError  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import (  # noqa: E402
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    JobKind,
    JobStatus,
    SummaryStatus,
)
from nonebot_plugin_harness_acp.memory.recall import RecallResult  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import (  # noqa: E402
    MemoryServiceError,
    MemoryService,
    MemoryServiceConfig,
    logical_scope,
)
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

SCOPE = "qqtpc:group:1001"
OTHER_SCOPE = "qqtpc:group:2002"
FINGERPRINT = "fp-service"


def draft(text: str = "阿明喜欢冰美式", *, scope: str = SCOPE, subject: str | None = "u:7",
          message_id: str = "m:101", kind: FactKind = FactKind.PERSON) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=kind,
        text=text,
        subject_id=subject,
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0),),
    )


class FakeIndex:
    """记录调用的索引替身；可注入失败。"""

    def __init__(self, *, dim: int = 4) -> None:
        self.dim = dim
        self.prepared: list[tuple[str, int]] = []
        self.upserts: list[tuple[str, list[float]]] = []
        self.deleted: list[str] = []
        self.searches: list[tuple[str, int, str | None]] = []
        self.hits: list[dict[str, Any]] = []
        self.fail_search: BaseException | None = None
        self.fail_upsert: BaseException | None = None
        self.closed = False
        self.collection = "facts_0001"
        self.rebuilds: list[int] = []

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.prepared.append((fingerprint, vector_size))

    @property
    def fingerprint(self) -> str | None:
        return self.prepared[-1][0] if self.prepared else None

    @property
    def vector_size(self) -> int | None:
        return self.prepared[-1][1] if self.prepared else None

    @property
    def active_collection(self) -> str:
        return self.collection

    def upsert(self, fact: dict[str, Any], vector: list[float]) -> None:
        if self.fail_upsert is not None:
            raise self.fail_upsert
        self.upserts.append((str(fact["fact_id"]), list(vector)))

    def delete(self, fact_id: str) -> None:
        self.deleted.append(str(fact_id))

    def search(self, scope: str, vector, *, limit: int = 8, min_score: float = 0.0,
               subject_id: str | None = None):
        self.searches.append((scope, int(limit), subject_id))
        if self.fail_search is not None:
            raise self.fail_search
        return [dict(hit) for hit in self.hits]

    def rebuild(self, points, *, fingerprint: str, vector_size: int) -> int:
        rows = list(points)
        self.rebuilds.append(len(rows))
        self.collection = "facts_0002"
        return len(rows)

    def close(self) -> None:
        self.closed = True


class FakeEmbedding:
    def __init__(self, *, dim: int = 4) -> None:
        self._dim = dim
        self.calls: list[list[str]] = []
        self.fail_with: BaseException | None = None
        self._closed = False

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def closed(self) -> bool:
        return self._closed

    async def embed(self, texts):
        self.calls.append([str(text) for text in texts])
        if self.fail_with is not None:
            raise self.fail_with
        return [[1.0, 0.0, 0.0, 0.0] for _ in self.calls[-1]]

    async def close(self, *, timeout: float | None = None) -> None:
        self._closed = True


class ServiceCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.index = FakeIndex()
        self.embedding = FakeEmbedding()

    async def asyncTearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def service(self, **overrides) -> MemoryService:
        config = MemoryServiceConfig(
            enabled=True,
            data_dir=self.root,
            model_name="test-model",
            model_dim=4,
            admin_enabled=False,
            **overrides,
        )
        return MemoryService(
            config, store=self.store, index=self.index, embedding=self.embedding
        )


class LifecycleTests(ServiceCase):
    async def test_disabled_service_never_opens_or_recalls(self) -> None:
        service = MemoryService(MemoryServiceConfig(enabled=False), store=self.store,
                                index=self.index, embedding=self.embedding)
        await service.start()
        self.assertFalse(service.started)
        self.assertFalse(service.ready)
        result = await service.recall("阿明喜欢什么", scope=SCOPE)
        self.assertTrue(result.is_empty)
        await service.stop()
        self.assertFalse(self.index.closed)

    async def test_start_prepares_index_and_stop_closes_dependencies(self) -> None:
        service = self.service()
        await service.start()
        self.assertTrue(service.started)
        self.assertTrue(service.ready)
        self.assertEqual(self.index.prepared, [(service.embedding_fingerprint, 4)])
        await service.start()  # 幂等
        self.assertEqual(len(self.index.prepared), 1)
        await service.stop()
        self.assertFalse(service.started)
        self.assertTrue(self.index.closed)
        self.assertTrue(self.embedding.closed)

    async def test_logical_scope_ignores_generation(self) -> None:
        """逻辑 scope 只由业务域＋会话形态＋目标决定；协议切换同域不变。"""
        self.assertEqual(
            logical_scope("onebotv11", is_private=False, user_id="u", group_id="1001"),
            SCOPE,
        )
        self.assertEqual(
            logical_scope("milky", is_private=False, user_id="u", group_id="1001"),
            SCOPE,
        )
        self.assertEqual(
            logical_scope("onebotv11", is_private=True, user_id="7", group_id=None),
            "qqtpc:private:7",
        )


class RecallTests(ServiceCase):
    async def _seed(self, text: str = "阿明喜欢冰美式。") -> str:
        result = self.store.add_fact(draft(text))
        fact_id = result.fact.fact_id
        self.store.mark_indexed(fact_id, embedding_fingerprint=FINGERPRINT)
        return fact_id

    async def test_recall_returns_block_from_authoritative_record(self) -> None:
        fact_id = await self._seed()
        self.index.hits = [{"fact_id": fact_id, "scope": SCOPE, "score": 0.92}]
        service = self.service()
        await service.start()
        result = await service.recall("阿明喜欢什么", scope=SCOPE)
        self.assertFalse(result.is_empty)
        self.assertIn("阿明喜欢冰美式", result.block)
        self.assertIn("m:101", result.block)
        self.assertEqual(self.index.searches[0][0], SCOPE)
        await service.stop()

    async def test_recall_failure_is_empty_and_never_raises(self) -> None:
        await self._seed()
        self.index.fail_search = RuntimeError("qdrant exploded")
        service = self.service()
        await service.start()
        result = await service.recall("阿明喜欢什么", scope=SCOPE)
        self.assertTrue(result.is_empty)
        self.assertEqual(await service.recall_block("阿明喜欢什么", scope=SCOPE), "")
        await service.stop()

    async def test_model_not_ready_yields_empty_block(self) -> None:
        await self._seed()
        self.embedding.fail_with = EmbeddingError("model missing")
        service = self.service()
        await service.start()
        self.assertEqual(await service.recall_block("阿明喜欢什么", scope=SCOPE), "")
        await service.stop()


class WriteQueueTests(ServiceCase):
    async def test_concurrent_writes_are_serialized_by_one_queue(self) -> None:
        """并发删除同一批事实：单写队列串行执行，绝不并发进权威库。"""
        first = self.store.add_fact(draft("阿明喜欢冰美式", message_id="m:101")).fact
        second = self.store.add_fact(draft("小圆喜欢拿铁", message_id="m:102", subject="u:8")).fact
        service = self.service()
        await service.start()

        active = 0
        peak = 0
        lock = threading.Lock()
        original = self.store.delete_fact

        def slow_delete(fact_id, *, now=None):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.02)
                return original(fact_id, now=now)
            finally:
                with lock:
                    active -= 1

        self.store.delete_fact = slow_delete  # type: ignore[method-assign]
        await asyncio.gather(
            service.delete(first.fact_id), service.delete(second.fact_id)
        )
        self.assertEqual(peak, 1)
        self.assertEqual(self.store.get_fact(first.fact_id), None)
        self.assertEqual(self.store.get_fact(second.fact_id), None)
        await service.stop()


class AdminWriteTests(ServiceCase):
    async def _seed(self, text: str = "阿明喜欢冰美式", *, subject: str | None = "u:7",
                    message_id: str = "m:101") -> str:
        fact = self.store.add_fact(draft(text, subject=subject, message_id=message_id)).fact
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)
        self.index.upserts.append((fact.fact_id, [1.0, 0.0, 0.0, 0.0]))
        return fact.fact_id

    async def test_correct_creates_new_revision_and_retires_old_vector(self) -> None:
        old_id = await self._seed()
        service = self.service()
        await service.start()
        result = await service.correct(
            old_id,
            text="阿明改喝拿铁了",
            sources=[{"message_id": "m:102", "scope": SCOPE}],
        )
        self.assertEqual(result["status"], "active")
        self.assertEqual(result["revision"], 2)
        self.assertEqual(result["superseded"], [old_id])
        new_id = result["fact_id"]
        self.assertNotEqual(new_id, old_id)
        old = self.store.get_fact(old_id)
        self.assertEqual(old.superseded_by, new_id)
        self.assertIn(old_id, self.index.deleted)
        self.assertIn(new_id, [fact_id for fact_id, _ in self.index.upserts])
        self.assertIsNotNone(self.store.get_fact(new_id).indexed_at)
        await service.stop()

    async def test_retract_and_delete_remove_the_vector(self) -> None:
        retract_id = await self._seed("小圆决定周五去杭州", subject="u:8", message_id="m:102")
        delete_id = await self._seed("群决定周五团建", subject=None, message_id="m:103")
        service = self.service()
        await service.start()
        retracted = await service.retract(retract_id, reason="manual")
        self.assertEqual(retracted["status"], "retracted")
        self.assertEqual(self.store.get_fact(retract_id).status, FactStatus.RETRACTED)
        self.assertIn(retract_id, self.index.deleted)

        deleted = await service.delete(delete_id)
        self.assertTrue(deleted["deleted"])
        self.assertTrue(deleted["index_deleted"])
        self.assertIsNone(self.store.get_fact(delete_id))
        self.assertIn(delete_id, self.index.deleted)
        await service.stop()

    async def test_status_and_show_report_authoritative_state(self) -> None:
        fact_id = await self._seed()
        service = self.service()
        await service.start()
        status = await service.status()
        self.assertEqual(status["facts"]["active"], 1)
        self.assertIn("pending", status["jobs"])
        self.assertEqual(status["model"]["fingerprint"], service.embedding_fingerprint)
        self.assertTrue(status["model"]["ready"])
        self.assertEqual(status["index"]["state"], "ready")

        shown = await service.show(fact_id)
        self.assertEqual(shown["fact"]["fact_id"], fact_id)
        self.assertEqual(shown["sources"][0]["message_id"], "m:101")
        self.assertEqual(shown["index"]["state"], "indexed")
        with self.assertRaises(LookupError):
            await service.show("no-such-fact")
        await service.stop()

    async def test_search_returns_recall_shaped_rows(self) -> None:
        fact_id = await self._seed()
        self.index.hits = [{"fact_id": fact_id, "scope": SCOPE, "score": 0.9}]
        service = self.service()
        await service.start()
        rows = await service.search("阿明喜欢什么", scope=SCOPE, limit=3)
        self.assertEqual(rows[0]["fact_id"], fact_id)
        for key in ("text", "subject_name", "subject_id", "scope", "happened_at",
                    "source_refs", "fused_score", "vector_similarity", "fts_score"):
            self.assertIn(key, rows[0])
        await service.stop()

    async def test_reindex_rebuilds_from_sqlite_and_switches(self) -> None:
        await self._seed("阿明喜欢冰美式", message_id="m:101")
        await self._seed("小圆喜欢拿铁", subject="u:8", message_id="m:102")
        service = self.service()
        await service.start()
        result = await service.reindex()
        self.assertEqual(result["state"], "switched")
        self.assertEqual(self.index.rebuilds, [2])
        self.assertNotEqual(result["active_version"], result["previous_version"])
        await service.stop()

    async def test_backfill_dry_run_reports_without_writing(self) -> None:
        self.store.record_summary(
            "acp-sess-1", 7, logical_scope=SCOPE,
            content="<系统通知区域起始>\nx\n<系统通知区域结束>\n阿明喜欢冰美式。 [m:101]",
        )
        service = self.service()
        await service.start()
        report = await service.backfill(dry_run=True)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["scanned"], 1)
        self.assertEqual(report["accepted"], 1)
        self.assertEqual(report["by_reason"].get("notice_block"), 3)
        self.assertEqual(self.store.stats().active, 0)
        self.assertEqual(self.store.get_summary("acp-sess-1", 7).extract_status,
                         SummaryStatus.PENDING)
        await service.stop()

    async def test_writes_after_stop_are_refused(self) -> None:
        service = self.service()
        await service.start()
        await service.stop()
        with self.assertRaises(MemoryServiceError):
            await service.retract("whatever")


class FakeExtractor:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[str] = []

    async def extract(self, *, summary: str, scope: str) -> Any:
        self.calls.append(summary)
        return self.payload


class FakeSource:
    def __init__(self, items) -> None:
        self.items = list(items)
        self.calls: list[int] = []

    async def fetch(self, *, session_key: str, after_id: int, limit: int):
        from nonebot_plugin_harness_acp.memory.ingest import SummaryPage, SummaryPageItem

        self.calls.append(after_id)
        rows = [item for item in self.items if item.row_id > after_id]
        page = rows[:limit]
        return SummaryPage(
            items=tuple(page),
            has_more=len(rows) > len(page),
            next_after_id=page[-1].row_id if page else after_id,
        )


def page_item(row_id: int, content: str):
    from nonebot_plugin_harness_acp.memory.ingest import SummaryPageItem

    return SummaryPageItem(
        row_id=row_id, session_id="acp-sess-1", content=content,
        timestamp=1_700_000_000.0,
    )


class IngestWiringTests(ServiceCase):
    async def test_ingest_pull_stores_summary_and_extracts_facts(self) -> None:
        """回采 → 抽取任务 → 权威事实；摘要标 done。"""
        extractor = FakeExtractor(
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
        )
        config = MemoryServiceConfig(
            enabled=True, data_dir=self.root, model_name="test-model", model_dim=4
        )
        service = MemoryService(
            config, store=self.store, index=self.index, embedding=self.embedding,
            extractor=extractor,
        )
        await service.start()
        source = FakeSource([page_item(7, "阿明说他喜欢冰美式。 [m:101]")])
        report = await service.ingest_session(
            "acp-sess-1", logical_scope=SCOPE, source=source
        )
        self.assertEqual(report.created, 1)
        self.assertEqual(self.store.get_summary("acp-sess-1", 7).extract_status,
                         SummaryStatus.DONE)
        self.assertEqual(self.store.stats().active, 1)
        self.assertEqual(self.store.get_cursor("acp-sess-1").last_row_id, 7)
        await service.stop()

    async def test_ingest_source_failure_is_reported_not_raised(self) -> None:
        class Failing(FakeSource):
            async def fetch(self, *, session_key, after_id, limit):
                raise RuntimeError("gateway down")

        service = self.service()
        await service.start()
        report = await service.ingest_session(
            "acp-sess-1", logical_scope=SCOPE, source=Failing([])
        )
        self.assertEqual(report.errors, ("source_failed:RuntimeError",))
        self.assertEqual(self.store.stats().summaries, 0)
        await service.stop()

    async def test_restart_processes_a_pending_extract_job(self) -> None:
        """重启后启动即处理上次遗留的抽取任务，游标不回退。"""
        self.store.record_summary(
            "acp-sess-1", 7, logical_scope=SCOPE, content="阿明喜欢冰美式。 [m:101]"
        )
        extractor = FakeExtractor(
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
        )
        config = MemoryServiceConfig(
            enabled=True, data_dir=self.root, model_name="test-model", model_dim=4
        )
        service = MemoryService(
            config, store=self.store, index=self.index, embedding=self.embedding,
            extractor=extractor,
        )
        await service.start()
        self.assertEqual(self.store.get_summary("acp-sess-1", 7).extract_status,
                         SummaryStatus.DONE)
        self.assertEqual(self.store.stats().active, 1)
        self.assertEqual(self.store.get_cursor("acp-sess-1").last_row_id, 7)
        await service.stop()


class FakeExtractorAvailabilityTests(ServiceCase):
    async def test_idle_writer_wakes_for_a_failed_jobs_deadline(self):
        from nonebot_plugin_harness_acp.memory import store as store_module

        clock = [100.0]
        retried = asyncio.Event()
        loop = asyncio.get_running_loop()
        service = self.service()
        service._clock = lambda: clock[0]
        self.store.record_summary('queued', 1, logical_scope=SCOPE, content='普通摘要。')
        attempts = []

        def work(job):
            attempts.append((clock[0], job.attempts))
            if job.attempts == 1:
                raise RuntimeError('temporary')
            loop.call_soon_threadsafe(retried.set)

        with patch.object(service, '_run_job_sync', side_effect=work), patch.object(store_module, '_RETRY_BASE_SECONDS', .05):
            await service.start()
            try:
                self.assertEqual(attempts, [(100.0, 1)])
                deadline = self.store.list_jobs()[0].next_attempt_at
                self.assertIsNotNone(deadline)
                await asyncio.sleep(.01)
                self.assertFalse(retried.is_set())
                clock[0] = 100.05
                await asyncio.wait_for(retried.wait(), .5)
                self.assertEqual(attempts, [(100.0, 1), (100.05, 2)])
            finally:
                await service.stop()

    async def test_extraction_without_a_model_stays_pending(self) -> None:
        """抽取模型未接：任务保持 pending 重试，摘要不被判死。"""
        self.store.record_summary(
            "acp-sess-1", 7, logical_scope=SCOPE, content="阿明喜欢冰美式。 [m:101]"
        )
        service = self.service()  # 无 extractor
        await service.start()
        summary = self.store.get_summary("acp-sess-1", 7)
        self.assertEqual(summary.extract_status, SummaryStatus.PENDING)
        jobs = [job for job in self.store.list_jobs(kind=JobKind.EXTRACT)]
        self.assertEqual(jobs[0].status, JobStatus.PENDING)
        self.assertEqual(jobs[0].last_error_code, "extractor_unavailable")
        await service.stop()


class CountingExtractor:
    def __init__(self) -> None:
        self.calls = 0

    async def extract(self, *, summary: str, scope: str):
        self.calls += 1
        return {"facts": []}


class RecallPathIsolationTests(ServiceCase):
    async def test_read_path_never_calls_the_extractor(self) -> None:
        """读取链只做本地嵌入/FTS/向量，绝不调用生成式抽取器。"""
        fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)
        self.index.hits = [{"fact_id": fact.fact_id, "scope": SCOPE, "score": 0.9}]
        extractor = CountingExtractor()
        service = MemoryService(
            MemoryServiceConfig(
                enabled=True, data_dir=self.root, model_name="test-model", model_dim=4
            ),
            store=self.store,
            index=self.index,
            embedding=self.embedding,
            extractor=extractor,
        )
        await service.start()
        await service.recall("阿明喜欢什么", scope=SCOPE)
        await service.search("阿明喜欢什么", scope=SCOPE)
        await service.status()
        self.assertEqual(extractor.calls, 0)
        await service.stop()


class BlankQueryGuardTests(ServiceCase):
    """空白查询在召回层直接空置：不调用嵌入、不查索引、不读权威命中。"""

    class SpyStore(MemoryStore):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.searches = 0
            self.recall_record_calls = 0

        def search(self, *args, **kwargs):
            self.searches += 1
            return super().search(*args, **kwargs)

        def recall_records(self, fact_ids, *args, **kwargs):
            self.recall_record_calls += 1
            return super().recall_records(fact_ids, *args, **kwargs)

    async def _service(self):
        self.store.close()
        self.store = self.SpyStore(self.root / "spy.db")
        service = self.service()
        await service.start()
        self.addAsyncCleanup(service.stop)
        return service

    async def test_whitespace_query_is_empty_without_any_lookup(self) -> None:
        service = await self._service()
        for blank in ("", "   ", "\u3000\t\n"):
            with self.subTest(query=blank):
                result = await service.recall(blank, scope=SCOPE)
                self.assertTrue(result.is_empty)
                self.assertEqual(result.reason, "empty_query")
                self.assertEqual(await service.recall_block(blank, scope=SCOPE), "")
                self.assertEqual(await service.search(blank, scope=SCOPE), [])
        self.assertEqual(self.embedding.calls, [])
        self.assertEqual(self.index.searches, [])
        self.assertEqual(self.store.searches, 0)
        self.assertEqual(self.store.recall_record_calls, 0)

    async def test_normal_query_still_searches(self) -> None:
        """护栏只挡空白：正常查询照旧走嵌入＋索引。"""
        service = await self._service()
        fact = self.store.add_fact(draft("阿明喜欢冰美式")).fact
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)
        self.index.hits = [{"fact_id": fact.fact_id, "scope": SCOPE, "score": 0.9}]
        result = await service.recall("  阿明喜欢什么  ", scope=SCOPE)
        self.assertFalse(result.is_empty)
        self.assertEqual(self.store.searches, 1)
        self.assertEqual(self.embedding.calls, [["阿明喜欢什么"]])
        self.assertEqual(self.index.searches, [(SCOPE, 20, None)])


class EmbeddingCacheDirTests(ServiceCase):
    """嵌入模型缓存必须走可配置／隔离目录，绝不隐式掉回全局 /tmp/fastembed_cache。"""

    async def test_explicit_embedding_cache_dir_is_passed_and_created(self) -> None:
        cache_dir = self.root / "custom-fastembed-cache"
        service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.root / "data-explicit",
                model_name="BAAI/bge-small-zh-v1.5",
                embedding_cache_dir=cache_dir,
                model_dim=4,
            ),
            store=self.store,
            index=self.index,
            embedding=None,
        )
        await service.start()
        self.addAsyncCleanup(service.stop)
        self.assertTrue(cache_dir.is_dir())
        self.assertIsNotNone(service._embedding)
        backend = service._embedding._backend
        self.assertEqual(backend.cache_dir, str(cache_dir))
        self.assertFalse(backend.loaded)

    async def test_default_embedding_cache_dir_used_when_unset(self) -> None:
        from unittest.mock import patch
        from nonebot_plugin_harness_acp.memory import service as service_mod

        fallback = self.root / "default-fastembed"
        with patch.object(service_mod, "default_embedding_cache_dir", return_value=fallback):
            service = MemoryService(
                MemoryServiceConfig(
                    enabled=True,
                    data_dir=self.root / "data-default",
                    model_name="BAAI/bge-small-zh-v1.5",
                    embedding_cache_dir=None,
                    model_dim=4,
                ),
                store=self.store,
                index=self.index,
                embedding=None,
            )
            await service.start()
            self.addAsyncCleanup(service.stop)
        self.assertTrue(fallback.is_dir())
        self.assertEqual(service._embedding._backend.cache_dir, str(fallback))

    async def test_default_embedding_cache_dir_falls_back_to_xdg_without_localstore(self) -> None:
        import os
        import builtins
        from unittest.mock import patch
        from nonebot_plugin_harness_acp.memory.service import default_embedding_cache_dir

        real_import = builtins.__import__

        def block_localstore(name, *args, **kwargs):
            if name == "nonebot_plugin_localstore":
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        xdg_cache = self.root / "xdg-cache"
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(xdg_cache)}, clear=False):
            with patch.object(builtins, "__import__", side_effect=block_localstore):
                resolved = default_embedding_cache_dir()
        self.assertEqual(resolved, xdg_cache / "nonebot2" / "nonebot_plugin_harness_acp" / "fastembed")


if __name__ == "__main__":
    unittest.main()
