"""生产抽取 runner：内部模型调用、严格 JSON 契约、错误分型与有界超时。

使用注入的模型调用；不发起真实模型请求。
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.extract import (  # noqa: E402
    ExtractionError,
    ExtractTimeout,
    ExtractUnavailable,
    ModelFactExtractor,
)

SCOPE = "qqtpc:group:1001"
SUMMARY = "阿明说他喜欢冰美式，每天一杯。 [m:101]"


class _Recorder:
    """记录 runner 送出的 prompt；按注入脚本返回或抛错。"""

    def __init__(self, reply="{\"facts\": []}", *, error: BaseException | None = None,
                 delay: float = 0.0) -> None:
        self.reply = reply
        self.error = error
        self.delay = delay
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.reply


class StrictJsonContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_extract_returns_the_parsed_json_object(self) -> None:
        """契约在抽取器边界收口：交出去的是解析后的对象，不是模型原文。"""
        runner = _Recorder(json.dumps({"facts": []}))
        extractor = ModelFactExtractor(runner)
        payload = await extractor.extract(summary=SUMMARY, scope=SCOPE)
        self.assertEqual(payload, {"facts": []})
        self.assertEqual(len(runner.prompts), 1)
        self.assertIn(SCOPE, runner.prompts[0])
        self.assertIn(SUMMARY, runner.prompts[0])

    async def _assert_code(self, reply: str, code: str) -> None:
        extractor = ModelFactExtractor(_Recorder(reply))
        with self.assertRaises(ExtractionError) as caught:
            await extractor.extract(summary=SUMMARY, scope=SCOPE)
        self.assertEqual(caught.exception.code, code)

    async def test_plain_text_reply_is_invalid_json(self) -> None:
        """模型回散文：判 invalid_json，绝不从散文里捞 JSON。"""
        await self._assert_code("好的，我抽出了两条事实。", "invalid_json")

    async def test_code_fenced_json_is_rejected(self) -> None:
        """严格契约：```json 围栏也算不合格（不剥围栏）。"""
        await self._assert_code('```json\n{"facts": []}\n```', "invalid_json")

    async def test_extra_top_level_keys_are_rejected(self) -> None:
        await self._assert_code(
            json.dumps({"facts": [], "notes": "顺便说一句"}), "invalid_payload"
        )

    async def test_facts_must_be_a_list(self) -> None:
        await self._assert_code(json.dumps({"facts": {"text": "x"}}), "invalid_payload")

    async def test_non_object_json_is_rejected(self) -> None:
        await self._assert_code("[1, 2, 3]", "invalid_payload")

    async def test_empty_reply_is_its_own_code(self) -> None:
        await self._assert_code("   \n", "empty_reply")

    async def test_blank_summary_never_reaches_the_model(self) -> None:
        """空摘要连一次模型调用都不发。"""
        runner = _Recorder(json.dumps({"facts": []}))
        extractor = ModelFactExtractor(runner)
        with self.assertRaises(ExtractionError) as caught:
            await extractor.extract(summary="  \n\t ", scope=SCOPE)
        self.assertEqual(caught.exception.code, "empty_summary")
        self.assertEqual(runner.prompts, [])


class _Index:
    """只实现服务用到的索引契约；记录 upsert 以便断言写入链真的走完。"""

    def __init__(self) -> None:
        self.prepared: list[tuple[str, int]] = []
        self.upserts: list[str] = []
        self.deleted: list[str] = []

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.prepared.append((fingerprint, vector_size))

    @property
    def active_collection(self) -> str:
        return "facts_0001"

    def upsert(self, fact, vector) -> None:
        self.upserts.append(str(fact["fact_id"]))

    def delete(self, fact_id: str) -> None:
        self.deleted.append(str(fact_id))

    def search(self, scope, vector, *, limit=8, min_score=0.0, subject_id=None):
        return []

    def close(self) -> None:
        pass


class _Embedding:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    async def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.1] * self.dim for _ in texts]

    async def close(self, timeout=None) -> None:
        return None


FACT_JSON = json.dumps(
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


class ServiceWiringTests(unittest.IsolatedAsyncioTestCase):
    """服务侧接线：配置里的抽取模型真的进了请求，失败按分型走既有重试。"""

    async def asyncSetUp(self) -> None:
        from nonebot_plugin_harness_acp.memory.store import MemoryStore

        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.index = _Index()
        self.embedding = _Embedding()
        self.prompts: list[str] = []
        self.factory_calls: list[dict] = []

    async def asyncTearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _config(self, **overrides):
        from nonebot_plugin_harness_acp.memory.service import MemoryServiceConfig

        base = dict(
            enabled=True,
            data_dir=self.root,
            model_name="test-model",
            model_dim=4,
            admin_enabled=False,
            extract_model="internal-extract-1",
            extract_timeout=3.0,
            recovery_timeout=5.0,
        )
        base.update(overrides)
        return MemoryServiceConfig(**base)

    async def _service(self, *, reply=FACT_JSON, error=None, **config):
        from nonebot_plugin_harness_acp.memory.service import MemoryService

        def factory(*, model: str, timeout: float):
            self.factory_calls.append({"model": model, "timeout": timeout})

            async def runner(prompt):
                self.prompts.append(prompt)
                if error is not None:
                    raise error
                return reply

            return runner

        service = MemoryService(
            self._config(**config),
            store=self.store,
            index=self.index,
            embedding=self.embedding,
            extract_runner_factory=factory,
        )
        await service.start()
        self.addAsyncCleanup(service.stop)
        self._last_service = service
        return service

    def _record_summary(self, content: str = SUMMARY) -> None:
        self.store.record_summary("sess-1", 7, logical_scope=SCOPE, content=content)

    def _extract_job(self):
        from nonebot_plugin_harness_acp.memory.models import JobKind

        jobs = [job for job in self.store.list_jobs(kind=JobKind.EXTRACT)]
        self.assertTrue(jobs)
        return jobs[0]

    async def test_configured_model_reaches_the_factory_and_facts_land(self) -> None:
        self._record_summary()
        await self._service()
        self.assertEqual(self.factory_calls, [{"model": "internal-extract-1", "timeout": 3.0}])
        self.assertIn("阿明说他喜欢冰美式", self.prompts[0])
        facts = self.store.iter_facts(scope=SCOPE)
        self.assertEqual([fact.text for fact in facts], ["阿明喜欢冰美式"])
        self.assertEqual(self.index.upserts, [facts[0].fact_id])

    async def test_invalid_json_is_classified_and_retried(self) -> None:
        self._record_summary()
        await self._service(reply="好的，我抽到了两条事实。")
        job = self._extract_job()
        self.assertEqual(job.last_error_code, "invalid_json")
        summary = self.store.get_summary("sess-1", 7)
        self.assertEqual(summary.last_error_code, "invalid_json")
        from nonebot_plugin_harness_acp.memory.models import SummaryStatus

        self.assertEqual(summary.extract_status, SummaryStatus.FAILED)
        self.assertEqual(job.status.value, "pending")  # 仍在既有重试链上

    async def test_timeout_is_classified_on_the_job(self) -> None:
        self._record_summary()
        await self._service(error=ExtractTimeout())
        self.assertEqual(self._extract_job().last_error_code, "extract_timeout")

    async def test_factory_failure_leaves_the_job_pending(self) -> None:
        from unittest.mock import patch

        from nonebot_plugin_harness_acp.memory.service import MemoryService

        self._record_summary()

        def broken(**_kwargs):
            raise RuntimeError("no endpoint")

        service = MemoryService(
            self._config(),
            store=self.store,
            index=self.index,
            embedding=self.embedding,
            extract_runner_factory=broken,
        )
        with patch("nonebot_plugin_harness_acp.memory.service.logger"):
            await service.start()
        self.addAsyncCleanup(service.stop)
        self.assertEqual(self._extract_job().last_error_code, "extractor_unavailable")

    async def test_build_extract_runner_keeps_acp_transport_failure_retryable(self) -> None:
        from unittest.mock import AsyncMock, patch
        from nonebot_plugin_harness_acp.core.acp import internal_task
        from nonebot_plugin_harness_acp.core.acp.rpc import ACPDisconnected
        from nonebot_plugin_harness_acp.memory.extract import ExtractUnavailable, build_extract_runner

        with patch.object(internal_task, 'run_text_task', AsyncMock(side_effect=ACPDisconnected('fixture'))) as run:
            with self.assertRaisesRegex(ExtractUnavailable, 'extract_transport_error'):
                await build_extract_runner(model='m-2', timeout=4.0)('PROMPT')
        run.assert_awaited_once()

    async def test_status_reports_the_extractor_wiring(self) -> None:
        """状态面能看出抽取 runner 是否真的接上（配置不是无人调用的摆设）。"""
        service = await self._service()
        status = await service.status()
        self.assertEqual(
            status["extractor"],
            {"configured": True, "model": "internal-extract-1", "timeout": 3.0},
        )

    async def test_read_path_never_calls_the_runner(self) -> None:
        await self._service()
        service = self._last_service
        await service.recall("阿明喜欢什么", scope=SCOPE)
        await service.search("阿明喜欢什么", scope=SCOPE)
        await service.status()
        self.assertEqual(self.prompts, [])

    async def test_without_a_factory_no_model_call_is_attempted(self) -> None:
        from nonebot_plugin_harness_acp.memory.service import MemoryService

        self._record_summary()
        service = MemoryService(
            self._config(), store=self.store, index=self.index, embedding=self.embedding
        )
        await service.start()
        self.addAsyncCleanup(service.stop)
        self.assertEqual(self.prompts, [])
        self.assertEqual(self._extract_job().last_error_code, "extractor_unavailable")
