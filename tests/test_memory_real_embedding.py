"""真实 FastEmbed 模型验收（E0）。

默认跳过：真实模型只在显式开启时加载，避免常规测试触发下载或长耗时推理。

启用方式::

    MEMORY_REAL_EMBEDDING=1 \
    MEMORY_MODEL_CACHE=<已下载模型的缓存目录> \
    .venv-memory/bin/python -B -m unittest tests.test_memory_real_embedding -v

缓存路径必须是调用方事先用同一份模型下好的目录；启用后本模块强制 ``HF_HUB_OFFLINE=1``，
所以缓存缺失时是失败而不是静默重新下载。
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.embedding import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    EmbeddingWorker,
    FastEmbedBackend,
    model_fingerprint,
)
from scripts.real_embedding_smoke import (  # noqa: E402
    batch_rows,
    dir_bytes,
    disk_bytes,
    percentiles,
    summarize_latency,
)

try:  # 嵌入式 Qdrant 是可选依赖
    import qdrant_edge  # noqa: F401

    _HAS_QDRANT = True
except Exception:  # noqa: BLE001
    _HAS_QDRANT = False

REAL_ENV = "MEMORY_REAL_EMBEDDING"
CACHE_ENV = "MEMORY_MODEL_CACHE"
REAL_SKIP = f"真实模型未启用：需要 {REAL_ENV}=1 且 {CACHE_ENV}=<已缓存模型的目录>"


def _model_cache() -> Path | None:
    if os.environ.get(REAL_ENV) != "1":
        return None
    raw = os.environ.get(CACHE_ENV, "").strip()
    if not raw:
        return None
    cache = Path(raw).expanduser()
    return cache if cache.is_dir() else None


def _real(fn):  # type: ignore[no-untyped-def]
    """门控装饰器：环境缺失时跳过，而不是下载模型。"""
    return unittest.skipUnless(_model_cache() is not None, REAL_SKIP)(fn)


_NEED_REAL = unittest.skipUnless(_model_cache() is not None, REAL_SKIP)
_NEED_QDRANT = unittest.skipUnless(_HAS_QDRANT, "qdrant-client 未安装：请在工作树 .venv-memory 下运行")


def _cosine(left, right) -> float:  # type: ignore[no-untyped-def]
    dot = sum(x * y for x, y in zip(left, right))
    na = sum(x * x for x in left) ** 0.5
    nb = sum(x * x for x in right) ** 0.5
    return dot / (na * nb) if na and nb else float("nan")


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation_matches_definition(self):
        self.assertEqual(percentiles([1.0, 2.0, 3.0, 4.0], (50,))["p50"], 2.5)
        self.assertEqual(percentiles([1.0, 2.0, 3.0, 4.0], (0, 100)), {"p0": 1.0, "p100": 4.0})

    def test_single_sample_returns_that_sample_for_every_point(self):
        got = percentiles([7.5], (50, 95, 99))
        self.assertEqual(got, {"p50": 7.5, "p95": 7.5, "p99": 7.5})

    def test_percentiles_are_monotonic_and_ignore_input_order(self):
        samples = [0.5, 9.0, 1.5, 3.0, 2.25, 8.0]
        got = percentiles(samples, (50, 95, 99))
        self.assertLessEqual(got["p50"], got["p95"])
        self.assertLessEqual(got["p95"], got["p99"])
        self.assertEqual(got, percentiles(sorted(samples), (50, 95, 99)))

    def test_empty_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            percentiles([], (50,))


class LatencySummaryTests(unittest.TestCase):
    def test_summary_reports_count_spread_and_percentiles(self):
        got = summarize_latency([10.0, 20.0, 30.0])
        self.assertEqual(got["n"], 3)
        self.assertEqual(got["min"], 10.0)
        self.assertEqual(got["max"], 30.0)
        self.assertEqual(got["mean"], 20.0)
        self.assertEqual(got["p50"], 20.0)
        self.assertEqual(got["p95"], 29.0)

    def test_summary_rejects_empty_samples(self):
        with self.assertRaises(ValueError):
            summarize_latency([])


class BatchRowTests(unittest.TestCase):
    def test_rows_are_full_size_and_never_empty(self):
        rows = batch_rows(list(range(40)), batch_size=16, batches=2)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(len(row) == 16 for row in rows))

    def test_insufficient_corpus_is_rejected_instead_of_yielding_empty_rows(self):
        with self.assertRaises(ValueError):
            batch_rows(list(range(10)), batch_size=16, batches=2)

    def test_non_positive_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            batch_rows(list(range(10)), batch_size=0, batches=2)


class DirBytesTests(unittest.TestCase):
    def test_sums_only_regular_files_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"x" * 10)
            (root / "nested").mkdir()
            (root / "nested" / "b.bin").write_bytes(b"y" * 25)
            (root / "nested" / "empty.bin").write_bytes(b"")
            self.assertEqual(dir_bytes(root), 35)

    def test_missing_directory_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(dir_bytes(Path(tmp) / "absent"), 0)

    def test_hardlinked_copies_are_counted_once_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"z" * 4096
            (root / "a.bin").write_bytes(payload)
            os.link(root / "a.bin", root / "b.bin")
            logical = dir_bytes(root)
            on_disk = disk_bytes(root)
            self.assertEqual(logical, 8192)
            self.assertLess(on_disk, logical)
            self.assertGreaterEqual(on_disk, 4096)


class _RealModelCase(unittest.TestCase):
    """一次加载模型，供本模块所有真实用例共享。"""

    backend: FastEmbedBackend

    @classmethod
    def setUpClass(cls) -> None:
        cache = _model_cache()
        if cache is None:  # 双保险：类级门控失效时也不能静默下载
            raise unittest.SkipTest(REAL_SKIP)
        cls._cls_saved_env = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "HF_HOME")}
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("HF_HOME", str(cache / "hf"))
        cls.backend = FastEmbedBackend(model_name=DEFAULT_MODEL_NAME, cache_dir=str(cache / "fastembed"))
        cls.vectors = {}
        for name, text in (
            ("zh", "小糯米昨天说他要搬到杭州去住"),
            ("zh_paraphrase", "糯米说他打算搬去杭州生活"),
            ("zh_unrelated", "今天群里在讨论显卡的价格和矿卡风险"),
            ("en", "The quick brown fox jumps over the lazy dog"),
        ):
            cls.vectors[name] = cls.backend.embed([text])[0]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend.close()
        for key, value in getattr(cls, "_cls_saved_env", {}).items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@_NEED_REAL
class RealBackendTests(_RealModelCase):
    def test_dimension_and_normalisation_match_default_model(self):
        vector = self.vectors["zh"]
        self.assertEqual(len(vector), 512)
        self.assertAlmostEqual(sum(x * x for x in vector) ** 0.5, 1.0, places=5)
        self.assertEqual(model_fingerprint(DEFAULT_MODEL_NAME, 512), "32a712dc8f88b4c9ea0150f970684af2")

    def test_paraphrase_scores_above_unrelated_text(self):
        paraphrase = _cosine(self.vectors["zh"], self.vectors["zh_paraphrase"])
        unrelated = _cosine(self.vectors["zh"], self.vectors["zh_unrelated"])
        self.assertGreater(paraphrase, 0.85)
        self.assertLess(unrelated, 0.5)
        self.assertGreater(paraphrase - unrelated, 0.4)

    def test_english_text_is_embedded_in_the_same_space(self):
        vector = self.vectors["en"]
        self.assertEqual(len(vector), 512)
        self.assertAlmostEqual(sum(x * x for x in vector) ** 0.5, 1.0, places=5)
        self.assertLess(_cosine(vector, self.vectors["zh"]), 0.6)

    def test_empty_and_whitespace_text_produce_one_stable_vector(self):
        """真实行为：fastembed 不拒绝空串，而是给出一个“无内容”向量。

        这是被测行为，不是期望行为：后端没有空文本护栏，空事实或空查询会得到
        同一个可检索向量。此处钉住现状，供上游在 API 层决定是否拒绝。
        """
        empty = self.backend.embed([""])[0]
        self.assertEqual(len(empty), 512)
        self.assertAlmostEqual(sum(x * x for x in empty) ** 0.5, 1.0, places=5)
        for blank in ("   ", "\n\n", "\t"):
            self.assertEqual(self.backend.embed([blank])[0], empty)

    def test_long_text_is_truncated_repeatably_without_nan(self):
        text = "长期记忆测试" * 2500  # 15000 字，远超 512 token 上限
        first = self.backend.embed([text])[0]
        second = self.backend.embed([text])[0]
        self.assertEqual(len(first), 512)
        self.assertEqual(first, second)
        self.assertTrue(all(v == v and abs(v) != float("inf") for v in first))

    def test_batch_preserves_positional_order(self):
        texts = ["早点睡", "显卡价格", "杭州下雨了", "周末聚餐"]
        singles = [self.backend.embed([text])[0] for text in texts]
        batch = self.backend.embed(texts)
        self.assertEqual(len(batch), len(texts))
        for single, row in zip(singles, batch):
            self.assertGreater(_cosine(single, row), 0.9999)
        self.assertGreater(_cosine(batch[0], batch[1]), -1.0)
        self.assertLess(_cosine(batch[0], batch[1]), 0.9)

    def test_backend_loads_lazily_and_can_reload_after_close(self):
        cache = _model_cache()
        assert cache is not None
        backend = FastEmbedBackend(model_name=DEFAULT_MODEL_NAME, cache_dir=str(cache / "fastembed"))
        self.assertFalse(backend.loaded)
        first = backend.embed(["懒加载验证"])[0]
        self.assertTrue(backend.loaded)
        backend.close()
        self.assertFalse(backend.loaded)
        again = backend.embed(["懒加载验证"])[0]
        self.assertGreater(_cosine(first, again), 0.9999)
        backend.close()


@_NEED_REAL
@_NEED_QDRANT
class RealIndexIntegrationTests(_RealModelCase):
    """真实模型 × 真实嵌入式 Qdrant：写入、查询、scope/人物过滤、关闭重开、指纹。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.fingerprint = model_fingerprint(DEFAULT_MODEL_NAME, 512)
        self.index = None

    def tearDown(self) -> None:
        if self.index is not None:
            self.index.close()
        self.tmp.cleanup()

    def _open(self):
        from nonebot_plugin_harness_acp.memory.index import FactIndex

        index = FactIndex(self.data_dir)
        index.ensure_model(self.fingerprint, 512)
        return index

    def _seed(self):
        index = self._open()
        facts = {
            "f1": ("qq_group#1", "u1", "小糯米下周要搬到杭州去住"),
            "f2": ("qq_group#1", "u2", "阿泽昨天通宵打游戏到凌晨四点"),
            "f3": ("qq_group#2", "u1", "小糯米下周要搬到杭州去住"),
            "f4": ("qq_group#1", "u1", "显卡价格又涨了，矿卡别碰"),
        }
        for fact_id, (scope, subject, text) in facts.items():
            index.upsert(
                {
                    "fact_id": fact_id,
                    "scope": scope,
                    "subject_id": subject,
                    "status": "active",
                    "valid_from": 1,
                    "valid_to": None,
                    "content_sha256": "sha-" + fact_id,
                },
                self.backend.embed([text])[0],
            )
        self.index = index
        return index

    def test_upsert_search_and_scope_filter_isolate_groups(self):
        index = self._seed()
        query = self.backend.embed(["糯米要搬去杭州"])[0]
        rows = index.search("qq_group#1", query, limit=5)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["fact_id"], "f1")
        self.assertTrue(all(row["scope"] == "qq_group#1" for row in rows))
        self.assertNotIn("f3", {row["fact_id"] for row in rows})
        self.assertGreater(rows[0]["score"], 0.8)

        other = index.search("qq_group#2", query, limit=5)
        self.assertEqual([row["fact_id"] for row in other], ["f3"])

    def test_subject_filter_restricts_results(self):
        index = self._seed()
        query = self.backend.embed(["糯米要搬去杭州"])[0]
        rows = index.search("qq_group#1", query, limit=5, subject_id="u2")
        self.assertEqual([row["fact_id"] for row in rows], ["f2"])

    def test_close_and_reopen_keeps_vectors_and_fingerprint(self):
        index = self._seed()
        query = self.backend.embed(["糯米要搬去杭州"])[0]
        before = index.search("qq_group#1", query, limit=3)
        fingerprint_before = index.fingerprint
        index.close()
        self.index = None

        reopened = self._open()  # 同目录重开：state 从磁盘读回，集合必须还在
        try:
            self.assertEqual(reopened.fingerprint, fingerprint_before)
            self.assertEqual(reopened.fingerprint, self.fingerprint)
            self.assertEqual(reopened.vector_size, 512)
            after = reopened.search("qq_group#1", query, limit=3)
            self.assertEqual([row["fact_id"] for row in after], [row["fact_id"] for row in before])
            self.assertAlmostEqual(after[0]["score"], before[0]["score"], places=5)
        finally:
            reopened.close()

    def test_data_and_state_survive_process_restart(self):
        """跨进程重开：新进程从磁盘读回 state，并用同一指纹检索到旧向量。"""
        import json
        import subprocess
        import sys

        index = self._seed()
        query = self.backend.embed(["糯米要搬去杭州"])[0]
        fingerprint = index.fingerprint
        index.close()
        self.index = None

        child = (
            "import json, os, sys\n"
            "sys.path.insert(0, os.environ['E0_ROOT'])\n"
            "from nonebot_plugin_harness_acp.memory.index import FactIndex\n"
            "case = json.load(open(os.environ['E0_CASE'], encoding='utf-8'))\n"
            "index = FactIndex(case['data_dir'])\n"
            "try:\n"
            "    index.ensure_model(case['fingerprint'], 512)\n"
            "    rows = index.search(case['scope'], case['vector'], limit=3)\n"
            "    print(json.dumps({'fingerprint': index.fingerprint, 'top': rows[0]['fact_id'] if rows else None, 'n': len(rows)}))\n"
            "finally:\n"
            "    index.close()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "reopen_probe.py"
            script.write_text(child, "utf-8")
            case_path = Path(tmp) / "case.json"
            case_path.write_text(
                json.dumps(
                    {
                        "data_dir": str(self.data_dir),
                        "fingerprint": fingerprint,
                        "scope": "qq_group#1",
                        "vector": query,
                    }
                ),
                "utf-8",
            )
            env = dict(os.environ)
            env.update(
                {
                    "E0_ROOT": str(ROOT),
                    "E0_CASE": str(case_path),
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
            )
            proc = subprocess.run(
                [sys.executable, "-B", str(script)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["fingerprint"], fingerprint)
        self.assertEqual(payload["top"], "f1")
        self.assertGreaterEqual(payload["n"], 1)

    def test_reopen_with_other_fingerprint_fails_closed_at_ensure_model(self):
        """指纹不符必须在 ``ensure_model`` 处关闭式失败。

        真实契约：失败不破坏旧索引（模块文档写明“失败保留旧索引继续只读服务”），
        所以此处同时钉住两件事——不匹配会抛错、旧集合仍可用；生产路径在
        ``service`` 启动时就调用 ``ensure_model``，因此在写/查之前就会拦住。
        """
        from nonebot_plugin_harness_acp.memory.index import FactIndex, IndexFingerprintMismatch

        index = self._seed()
        index.close()
        self.index = None

        reopened = FactIndex(self.data_dir)
        try:
            with self.assertRaises(IndexFingerprintMismatch):
                reopened.ensure_model(model_fingerprint(DEFAULT_MODEL_NAME, 384), 384)
            self.assertEqual(reopened.fingerprint, self.fingerprint)
            self.assertEqual(reopened.vector_size, 512)
            rows = reopened.search("qq_group#1", self.backend.embed(["糯米要搬去杭州"])[0])
            self.assertEqual(rows[0]["fact_id"], "f1")  # 旧索引仍可只读
        finally:
            reopened.close()

    def test_upsert_overwrites_and_delete_removes_point(self):
        index = self._seed()
        query = self.backend.embed(["糯米要搬去杭州"])[0]
        index.upsert(
            {
                "fact_id": "f1",
                "scope": "qq_group#1",
                "subject_id": "u1",
                "status": "active",
                "valid_from": 2,
                "valid_to": None,
                "content_sha256": "sha-f1-v2",
            },
            self.backend.embed(["小糯米下个月搬去杭州"])[0],
        )
        rows = index.search("qq_group#1", query, limit=5)
        self.assertEqual(rows[0]["fact_id"], "f1")
        self.assertEqual(rows[0]["content_sha256"], "sha-f1-v2")
        self.assertEqual(len([row for row in rows if row["fact_id"] == "f1"]), 1)

        index.delete("f1")
        remaining = {row["fact_id"] for row in index.search("qq_group#1", query, limit=5)}
        self.assertNotIn("f1", remaining)

    def test_query_with_wrong_vector_size_fails_closed(self):
        from nonebot_plugin_harness_acp.memory.index import IndexStateError

        index = self._seed()
        with self.assertRaises(IndexStateError):
            index.search("qq_group#1", [0.1] * 384)


class _DelegatingBackend:
    """把真实后端包一层，用于注入慢推理与单次失败。"""

    def __init__(self, real: FastEmbedBackend, *, delay: float = 0.0, fail_on: str = "") -> None:
        self.real = real
        self.delay = delay
        self.fail_on = fail_on
        self.events: list[str] = []
        self.started = threading.Event()
        self.inference_count = 0
        self._lock = threading.Lock()

    def embed(self, texts):
        batch = list(texts)
        with self._lock:
            self.inference_count += 1
        self.events.append("start")
        self.started.set()
        if self.delay:
            time.sleep(self.delay)
        if self.fail_on and any(self.fail_on in text for text in batch):
            self.events.append("fail")
            raise RuntimeError("injected inference failure")
        vectors = self.real.embed(batch)
        self.events.append("finish")
        return vectors

    def close(self):
        self.events.append("close")


@_NEED_REAL
class RealWorkerTests(_RealModelCase):
    """现有 EmbeddingWorker × 真实模型：顺序、失败传播、停止等待在途推理。"""

    def test_worker_output_matches_direct_backend_by_position(self):
        texts = ["糯米搬家", "显卡价格", "杭州下雨", "周末聚餐", "矿卡风险", "早点睡"]
        direct = self.backend.embed(texts)
        backend = _DelegatingBackend(self.backend)

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
            try:
                return await worker.embed(texts)
            finally:
                await worker.close()

        got = asyncio.run(run())
        self.assertEqual(len(got), len(texts))
        for expected, actual in zip(direct, got):
            self.assertGreater(_cosine(expected, actual), 0.9999)
        self.assertIn("close", backend.events)

    def test_worker_propagates_backend_failure_and_keeps_serving(self):
        backend = _DelegatingBackend(self.backend, fail_on="BOOM")

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
            try:
                with self.assertRaises(EmbeddingError) as ctx:
                    await worker.embed(["BOOM 注入失败"])
                self.assertIn("embedding backend failed", str(ctx.exception))
                recovered = await worker.embed(["失败之后的正常请求"])
                return recovered
            finally:
                await worker.close()

        recovered = asyncio.run(run())
        self.assertEqual(len(recovered[0]), 512)
        self.assertEqual(backend.inference_count, 2)  # 失败一次 + 恢复一次，没有多余重试

    def test_dim_mismatch_is_rejected_by_worker(self):
        backend = _DelegatingBackend(self.backend)

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=3)
            try:
                with self.assertRaises(EmbeddingError) as ctx:
                    await worker.embed(["维度不匹配"])
                self.assertIn("dim mismatch", str(ctx.exception))
            finally:
                await worker.close()

        asyncio.run(run())

    def test_concurrent_submissions_are_serialised_and_keep_own_vectors(self):
        """单工作线程：并发提交串行执行，且每个调用只拿到自己的向量。"""
        texts = ["第一条并发提交：糯米搬家", "第二条并发提交：显卡价格", "第三条并发提交：杭州天气"]
        direct = {text: self.backend.embed([text])[0] for text in texts}
        backend = _DelegatingBackend(self.backend)

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
            try:
                tasks = [asyncio.create_task(worker.embed([text])) for text in texts]
                return await asyncio.gather(*tasks)
            finally:
                await worker.close()

        results = asyncio.run(run())
        self.assertEqual(len(results), len(texts))
        for text, vectors in zip(texts, results):
            self.assertGreater(_cosine(direct[text], vectors[0]), 0.9999)
        # 串行化证据：推理事件严格交替 start/finish，任意两次推理都不重叠。
        inference_events = [event for event in backend.events if event != "close"]
        self.assertEqual(inference_events, ["start", "finish"] * len(texts))
        self.assertEqual(backend.events[-1], "close")

    def test_close_waits_for_inflight_inference_then_closes_backend(self):
        backend = _DelegatingBackend(self.backend, delay=1.2)

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
            inflight = asyncio.create_task(worker.embed(["慢推理"]))
            while not backend.started.is_set():
                await asyncio.sleep(0.01)

            started = time.perf_counter()
            await worker.close(timeout=0.2)  # 有界返回：不能卡在 1.2s 的推理上
            close_elapsed = time.perf_counter() - started
            events_at_close_return = list(backend.events)

            vectors = await asyncio.wait_for(inflight, timeout=30.0)
            for _ in range(300):  # 后端释放发生在推理结束之后
                if "close" in backend.events:
                    break
                await asyncio.sleep(0.01)
            return close_elapsed, events_at_close_return, vectors, list(backend.events)

        close_elapsed, at_return, vectors, final = asyncio.run(run())
        self.assertLess(close_elapsed, 1.0, "close 必须在超时附近返回，不能被推理拖住")
        self.assertEqual(at_return, ["start"], "关闭调用返回时推理还在跑，后端不得先被释放")
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 512)
        self.assertEqual(final, ["start", "finish", "close"], "顺序必须是 推理结束 → 释放后端")

    def test_embed_after_close_is_rejected_without_new_inference(self):
        backend = _DelegatingBackend(self.backend)

        async def run():
            worker = EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
            await worker.embed(["关闭之前"])
            await worker.close()
            with self.assertRaises(EmbeddingError):
                await worker.embed(["关闭之后"])
            return backend.inference_count

        self.assertEqual(asyncio.run(run()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
