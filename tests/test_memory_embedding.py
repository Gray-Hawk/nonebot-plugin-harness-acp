import asyncio
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from nonebot_plugin_harness_acp.memory.embedding import EmbeddingError, EmbeddingWorker, model_fingerprint

ROOT = Path(__file__).resolve().parents[1]


class SlowBackend:
    def __init__(self, delay=0):
        self.delay = delay
        self.closed = False

    def embed(self, texts):
        if self.delay:
            time.sleep(self.delay)
        return [[float(i), float(len(text))] for i, text in enumerate(texts)]

    def close(self):
        self.closed = True


class ShortBackend:
    """故意少返回一条向量，验证顺序/数量契约。"""

    def embed(self, texts):
        return [[1.0, 1.0] for _ in list(texts)[:-1]]

    def close(self):
        pass


class BlockingBackend:
    """推理开始后阻塞，直到测试放行；记录 start/finish/close 的真实顺序。"""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.events: list[str] = []

    def embed(self, texts):
        self.events.append("start")
        self.started.set()
        self.release.wait(30.0)
        self.events.append("finish")
        return [[1.0, 0.0] for _ in texts]

    def close(self):
        self.events.append("close")


class EmbeddingTests(unittest.TestCase):
    def test_fingerprint_is_stable_and_covers_pipeline(self):
        a = model_fingerprint("model-a", 2, normalize=True, version="1")
        self.assertEqual(a, model_fingerprint("model-a", 2, normalize=True, version="1"))
        self.assertNotEqual(a, model_fingerprint("model-a", 3, normalize=True, version="1"))
        self.assertNotEqual(a, model_fingerprint("model-a", 2, normalize=False, version="1"))
        self.assertNotEqual(a, model_fingerprint("model-a", 2, normalize=True, version="2"))

    def test_worker_preserves_order_and_closes(self):
        async def run():
            backend = SlowBackend()
            worker = EmbeddingWorker(backend)
            self.assertEqual(await worker.embed(["a", "bb"]), [[0.0, 1.0], [1.0, 2.0]])
            await worker.close()
            self.assertTrue(backend.closed)
            with self.assertRaises(EmbeddingError):
                await worker.embed(["later"])
        asyncio.run(run())

    def test_worker_timeout_is_bounded(self):
        async def run():
            worker = EmbeddingWorker(SlowBackend(delay=0.2), timeout_seconds=0.02)
            with self.assertRaises(EmbeddingError):
                await worker.embed(["slow"])
            await worker.close()
        asyncio.run(run())

    def test_worker_rejects_count_mismatch(self):
        async def run():
            worker = EmbeddingWorker(ShortBackend())
            with self.assertRaises(EmbeddingError):
                await worker.embed(["a", "bb"])
            await worker.close()
        asyncio.run(run())

    def test_fastembed_backend_is_lazy_and_never_downloads_on_construct(self):
        """构造后端不得加载模型：测试与 CLI 只读命令不触发下载。

        必须在干净子进程里判定：同一进程里 Qdrant/FastEmbed 可能已被别的用例
        导入过，"fastembed 不在 sys.modules" 会被误判（复审第 1 轮 #5）。
        """
        script = (
            "import sys\n"
            "from nonebot_plugin_harness_acp.memory.embedding import FastEmbedBackend\n"
            "backend = FastEmbedBackend(model_name='fake/never-loaded')\n"
            "assert backend.loaded is False, 'construction must not load a model'\n"
            "assert 'fastembed' not in sys.modules, 'construction must not import fastembed'\n"
            "assert backend._model is None, 'no model instance may exist before first embed'\n"
            "print('lazy-ok')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("lazy-ok", completed.stdout)


class CloseRaceTests(unittest.TestCase):
    """关闭必须与在途推理串行：先等推理结束，再释放后端资源（复审第 1 轮 #5）。"""

    def test_close_waits_for_inflight_inference_before_backend_close(self) -> None:
        async def run() -> None:
            backend = BlockingBackend()
            worker = EmbeddingWorker(backend, timeout_seconds=30.0)
            inflight = asyncio.create_task(worker.embed(["a"]))
            while not backend.started.is_set():
                await asyncio.sleep(0.01)

            ticks = 0

            async def ticker() -> None:
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.01)
                    ticks += 1

            ticker_task = asyncio.create_task(ticker())
            closer = asyncio.create_task(worker.close(timeout=10.0))
            try:
                await asyncio.sleep(0.1)
                self.assertFalse(closer.done(), "在途推理未结束前 close 不得返回")
                self.assertNotIn("close", backend.events, "不得先关闭后端再去等推理")
                self.assertGreater(ticks, 0, "关闭等待期间事件循环必须保持可用")

                backend.release.set()
                self.assertEqual(await inflight, [[1.0, 0.0]], "已接单推理必须正常完成")
                await asyncio.wait_for(closer, timeout=10.0)
            finally:
                ticker_task.cancel()
                backend.release.set()

            self.assertEqual(
                backend.events,
                ["start", "finish", "close"],
                "推理结束后才允许关闭后端资源",
            )
            with self.assertRaises(EmbeddingError):
                await worker.embed(["later"])

        asyncio.run(run())

    def test_close_is_bounded_when_inference_never_finishes(self) -> None:
        async def run() -> None:
            backend = BlockingBackend()
            worker = EmbeddingWorker(backend, timeout_seconds=30.0)
            inflight = asyncio.create_task(worker.embed(["a"]))
            while not backend.started.is_set():
                await asyncio.sleep(0.01)

            begin = time.monotonic()
            await worker.close(timeout=0.2)
            elapsed = time.monotonic() - begin
            self.assertLess(elapsed, 5.0, "关闭等待必须有界，不得无限等待本地推理")
            self.assertNotIn("close", backend.events, "推理未结束时不得关闭后端")

            backend.release.set()
            await asyncio.wait_for(inflight, timeout=10.0)
            deadline = time.monotonic() + 10.0
            while "close" not in backend.events and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            self.assertIn("close", backend.events, "推理结束后仍必须释放后端")

        asyncio.run(run())


    def test_queued_embed_fails_cleanly_when_close_cancels_it(self) -> None:
        """关闭取消排队中的推理时，调用方拿到 EmbeddingError 而不是裸 CancelledError。"""

        async def run() -> None:
            backend = BlockingBackend()
            worker = EmbeddingWorker(backend, timeout_seconds=30.0)
            first = asyncio.create_task(worker.embed(["a"]))
            while not backend.started.is_set():
                await asyncio.sleep(0.01)

            # 单线程队列：b 必然排在仍在阻塞的 a 后面，尚未开始推理。
            queued = asyncio.create_task(worker.embed(["b"]))
            await asyncio.sleep(0.05)
            closer = asyncio.create_task(worker.close(timeout=10.0))
            await asyncio.sleep(0.05)

            with self.assertRaises(EmbeddingError):
                await asyncio.wait_for(queued, timeout=5.0)

            backend.release.set()
            self.assertEqual(await asyncio.wait_for(first, timeout=10.0), [[1.0, 0.0]])
            await asyncio.wait_for(closer, timeout=10.0)
            self.assertIn("close", backend.events)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
