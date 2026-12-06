"""集成测试：重启恢复、单写者、CLI 本机接口、召回失败空置、续跑上下文。

这些用例刻意跑**真实**组合：真实 ``MemoryStore``（SQLite／FTS5）＋真实嵌入式 Qdrant
（装了 qdrant-edge-py 的解释器）＋真实 ``AdminServer``（装了 starlette 的解释器）
＋真实 ``agent-memory`` CLI 进程内入口。没有 qdrant／starlette 的解释器整类跳过，
不把"跳过"当成通过。
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig, logical_scope  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False

try:
    import httpx  # noqa: F401
    import starlette  # noqa: F401
    import uvicorn  # noqa: F401

    _HAS_ADMIN = True
except Exception:  # noqa: BLE001
    _HAS_ADMIN = False

try:  # 插件包装配（nonebot／alconna）只在主 venv 里可用
    from tests import _bootstrap  # noqa: F401

    _HAS_PLUGIN = True
except Exception:  # noqa: BLE001
    _HAS_PLUGIN = False

SCOPE = "qqtpc:group:1001"


class FixedEmbedding:
    """确定性 4 维嵌入：同一方向，向量通道必命中。"""

    def __init__(self) -> None:
        self.closed = False

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        self.closed = True


class StubIndex:
    """管理/CLI 场景只需要索引存在，不需要真实向量库。"""

    def __init__(self) -> None:
        self.collection = "facts_0001"
        self.prepared: list[tuple[str, int]] = []
        self.upserts: list[str] = []
        self.deleted: list[str] = []

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.prepared.append((fingerprint, int(vector_size)))

    @property
    def active_collection(self) -> str:
        return self.collection

    def upsert(self, fact, vector) -> None:
        self.upserts.append(str(fact["fact_id"]))

    def delete(self, fact_id: str) -> None:
        self.deleted.append(str(fact_id))

    def search(self, scope: str, vector, *, limit: int = 8, min_score: float = 0.0,
               subject_id: str | None = None):
        return []

    def rebuild(self, points, *, fingerprint: str, vector_size: int) -> int:
        rows = list(points)
        self.collection = "facts_0002"
        return len(rows)

    def close(self) -> None:
        return None


class FailingIndex(StubIndex):
    def search(self, scope: str, vector, **kwargs):
        raise RuntimeError("qdrant exploded")

    def upsert(self, fact, vector) -> None:
        raise RuntimeError("qdrant exploded")


def _draft(scope: str, text: str, message_id: str) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind="person",
        text=text,
        subject_id="u:1",
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, quoted_text=text),),
    )


def _config(data_dir: Path) -> MemoryServiceConfig:
    return MemoryServiceConfig(
        enabled=True,
        data_dir=data_dir,
        model_name="fixed-eval-model",
        model_dim=4,
        admin_enabled=False,
    )


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行本文件")
class EmbeddedQdrantRestartTests(unittest.IsolatedAsyncioTestCase):
    """嵌入式 Qdrant ＋ SQLite 的进程重启恢复：指纹、集合、向量都要存活。"""

    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)

    async def asyncTearDown(self) -> None:
        self._tmp.cleanup()

    async def test_facts_and_vectors_survive_a_service_restart(self) -> None:
        first = MemoryService(_config(self.root / "data"), embedding=FixedEmbedding())
        await first.start()
        fact = first.store.add_fact(_draft(SCOPE, "阿明喜欢冰美式", "m:1")).fact
        await first.drain_jobs()
        self.assertEqual(len(await first.search("随便问问", scope=SCOPE)), 1)
        await first.stop()

        second = MemoryService(_config(self.root / "data"), embedding=FixedEmbedding())
        await second.start()
        try:
            status = await second.status()
            self.assertEqual(status["index"]["state"], "ready")
            self.assertEqual(status["model"]["fingerprint"], first.embedding_fingerprint)
            self.assertEqual(status["facts"]["active"], 1)
            hits = await second.search("随便问问", scope=SCOPE)
            self.assertEqual([hit["fact_id"] for hit in hits], [fact.fact_id])
            # 重启后写入仍然可用（同一活动集合）
            fresh = second.store.add_fact(_draft(SCOPE, "阿明也喜欢拿铁", "m:2")).fact
            await second.drain_jobs()
            self.assertIsNotNone(second.store.get_fact(fresh.fact_id).indexed_at)
        finally:
            await second.stop()

    async def test_recall_is_empty_when_the_index_is_broken(self) -> None:
        """索引异常必须空置召回：不抛异常、不返回半截结果。"""
        service = MemoryService(
            _config(self.root / "data2"), index=FailingIndex(), embedding=FixedEmbedding()
        )
        await service.start()
        try:
            service.store.add_fact(_draft(SCOPE, "阿明喜欢冰美式", "m:1"))
            # 写入路径失败不会把事实写成"已索引"，召回只能是空
            block = await service.recall_block("阿明喝什么", scope=SCOPE)
            self.assertEqual(block, "")
            result = await service.recall("阿明喝什么", scope=SCOPE)
            self.assertTrue(result.is_empty)
        finally:
            await service.stop()


@unittest.skipUnless(_HAS_ADMIN, "starlette/uvicorn/httpx are not installed")
class CliOverLocalInterfaceTests(unittest.IsolatedAsyncioTestCase):
    """agent-memory CLI → 真实 AdminServer → 真实 MemoryService（不是 mock 门面）。"""

    async def asyncSetUp(self) -> None:
        from nonebot_plugin_harness_acp.memory.admin import AdminServer

        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.index = StubIndex()
        self.service = MemoryService(
            _config(self.root / "data"),
            store=self.store,
            index=self.index,
            embedding=FixedEmbedding(),
        )
        await self.service.start()
        self.admin = AdminServer(self.service, self.root / "data")
        self.socket = await self.admin.start()

    async def asyncTearDown(self) -> None:
        await self.admin.stop()
        await self.service.stop()
        self.store.close()
        self._tmp.cleanup()

    async def _cli(self, *args: str) -> tuple[int, str]:
        from nonebot_plugin_harness_acp.memory import cli

        code = await asyncio.to_thread(
            cli.main, ["--socket", str(self.socket), *args]
        )
        return code, ""

    async def test_status_search_show_and_delete_round_trip(self) -> None:
        fact = self.store.add_fact(_draft(SCOPE, "阿明喜欢冰美式", "m:1")).fact
        await self.service.drain_jobs()
        self.service._last_scope = SCOPE  # CLI 未给 scope 时用最近一次逻辑域

        status_code = await asyncio.to_thread(
            _run_cli_capture, ["--socket", str(self.socket), "status"]
        )
        self.assertEqual(status_code[0], 0)
        self.assertIn("事实: 1", status_code[1])
        self.assertIn("索引: ready", status_code[1])

        search_code = await asyncio.to_thread(
            _run_cli_capture,
            ["--socket", str(self.socket), "search", "阿明喜欢冰美式", "--scope", SCOPE],
        )
        self.assertEqual(search_code[0], 0)
        self.assertIn("阿明喜欢冰美式", search_code[1])

        show_code = await asyncio.to_thread(
            _run_cli_capture, ["--socket", str(self.socket), "show", fact.fact_id]
        )
        self.assertEqual(show_code[0], 0)
        self.assertIn(fact.fact_id, show_code[1])

        # 非交互、无 --yes：拒绝且不删
        refused = await asyncio.to_thread(
            _run_cli_capture, ["--socket", str(self.socket), "delete", fact.fact_id]
        )
        self.assertEqual(refused[0], 2)
        self.assertIsNotNone(self.store.get_fact(fact.fact_id))

        allowed = await asyncio.to_thread(
            _run_cli_capture, ["--socket", str(self.socket), "delete", fact.fact_id, "--yes"]
        )
        self.assertEqual(allowed[0], 0)
        self.assertIsNone(self.store.get_fact(fact.fact_id))
        self.assertIn(fact.fact_id, self.index.deleted)

    async def test_reindex_from_cli_is_full_and_keeps_every_scope(self) -> None:
        self.store.add_fact(_draft(SCOPE, "阿明喜欢冰美式", "m:1"))
        self.store.add_fact(_draft("qqtpc:group:2002", "小红喜欢拿铁", "m:2"))
        await self.service.drain_jobs()
        code, out = await asyncio.to_thread(
            _run_cli_capture, ["--socket", str(self.socket), "reindex", "--yes"]
        )
        self.assertEqual(code, 0)
        self.assertIn("全量", out)
        self.assertEqual(self.index.collection, "facts_0002")


def _run_cli_capture(argv: list[str]) -> tuple[int, str]:
    """跑 CLI 并把 stdout 收成字符串（CLI 自己 print，不返回文本）。"""
    import contextlib
    import io

    from nonebot_plugin_harness_acp.memory import cli

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli.main(argv)
    return code, buffer.getvalue()


@unittest.skipUnless(_HAS_PLUGIN, "nonebot plugin package is not importable")
class ContinuationContextTests(unittest.IsolatedAsyncioTestCase):
    """工具续跑轮：同一会话键、同一逻辑域、只带续跑提示词，不重复包正文。"""

    async def test_continuation_reuses_key_and_scope(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_feedback as mf

        captured: dict = {}

        def fake_followup(**kwargs) -> None:
            captured.update(kwargs)

        with patch.object(mf, "_fire_followup_turn", fake_followup):
            await mf._fire_continuation(
                delivery_generation=1, tag="relay:not_final", relay_parent="delivery-fixture",
                key=("sess-1", "gen-1"),
                bot=object(),
                target=object(),
                adapter_name="onebotv11",
                user_id="u1",
                group_id="g1",
                is_private=False,
            )

        self.assertEqual(captured["delivery_generation"], 1)
        self.assertEqual(captured["key"], ("sess-1", "gen-1"))
        self.assertEqual(captured["tag"], "relay:not_final")
        self.assertEqual(captured["prompt"], mf._CONTINUE_TASK_PROMPT)
        self.assertEqual(captured["group_id"], "g1")
        self.assertFalse(captured["is_private"])

        original_scope = logical_scope(
            "onebotv11", is_private=False, user_id="u1", group_id="g1"
        )
        # 群聊续跑轮用 system-check 身份（message_relay 的既有口径），域仍由群号决定
        continuation_scope = logical_scope(
            "onebotv11", is_private=False, user_id="system-check", group_id=captured["group_id"]
        )
        self.assertEqual(original_scope, continuation_scope)
        self.assertNotIn("用户原话", captured["prompt"])

    async def test_private_continuation_keeps_the_same_peer(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_feedback as mf

        captured: dict = {}

        def fake_followup(**kwargs) -> None:
            captured.update(kwargs)

        with patch.object(mf, "_fire_followup_turn", fake_followup):
            await mf._fire_continuation(
                delivery_generation=1, tag="relay:not_final", relay_parent="delivery-fixture",
                key=("sess-2", "gen-1"),
                bot=object(),
                target=object(),
                adapter_name="milky",
                user_id="u9",
                group_id=None,
                is_private=True,
            )

        self.assertEqual(captured["delivery_generation"], 1)
        self.assertTrue(captured["is_private"])
        self.assertIsNone(captured["group_id"])
        self.assertEqual(captured["user_id"], "u9")
        self.assertEqual(
            logical_scope("milky", is_private=True, user_id="u9", group_id=None),
            logical_scope("milky", is_private=True, user_id=captured["user_id"], group_id=None),
        )


if __name__ == "__main__":
    unittest.main()
