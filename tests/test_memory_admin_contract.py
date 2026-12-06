"""管理接口（D）＋真实记忆门面（C）的契约联调：UDS 上的 status/search/show/retract。

索引与嵌入用替身；协议层用真实 Starlette/uvicorn + 真实 UDS。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import httpx  # noqa: F401
    import starlette  # noqa: F401
    import uvicorn  # noqa: F401

    _HAS_HTTP = True
except Exception:  # noqa: BLE001
    _HAS_HTTP = False

from nonebot_plugin_harness_acp.memory.admin import AdminServer  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import FactDraft, FactKind, FactSource  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

SCOPE = "qqtpc:group:1001"


class _FakeIndex:
    def __init__(self) -> None:
        self.hits: list[dict] = []
        self.collection = "facts_0001"
        self.deleted: list[str] = []

    def ensure_model(self, fingerprint: str, size: int) -> None:
        self.prepared = (fingerprint, size)

    @property
    def active_collection(self) -> str:
        return self.collection

    def upsert(self, fact, vector) -> None:
        return None

    def delete(self, fact_id: str) -> None:
        self.deleted.append(fact_id)

    def search(self, scope, vector, *, limit=8, min_score=0.0, subject_id=None):
        return [dict(hit) for hit in self.hits]

    def close(self) -> None:
        return None


class _FakeEmbedding:
    dim = 4

    async def embed(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout=None) -> None:
        return None


@unittest.skipUnless(_HAS_HTTP, "starlette/uvicorn/httpx are not installed")
class AdminServiceContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.store = MemoryStore(self.data_dir / "facts.db")
        self.index = _FakeIndex()
        self.service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.data_dir,
                model_name="test-model",
                model_dim=4,
                admin_enabled=False,
            ),
            store=self.store,
            index=self.index,
            embedding=_FakeEmbedding(),
        )
        await self.service.start()
        self.server = AdminServer(self.service, self.data_dir)
        await self.server.start()

    async def asyncTearDown(self) -> None:
        await self.server.stop()
        await self.service.stop()
        self._tmp.cleanup()

    async def _client(self):
        import httpx

        transport = httpx.AsyncHTTPTransport(uds=str(self.server.path))
        return httpx.AsyncClient(transport=transport, base_url="http://localhost")

    def _seed(self) -> str:
        fact = self.store.add_fact(
            FactDraft(
                scope=SCOPE,
                kind=FactKind.PERSON,
                text="阿明喜欢冰美式",
                subject_id="u:7",
                confidence=0.9,
                sources=(FactSource(message_id="m:101", scope=SCOPE),),
            )
        ).fact
        self.store.mark_indexed(fact.fact_id, embedding_fingerprint="fp")
        return fact.fact_id

    async def test_status_search_show_and_retract_over_real_socket(self) -> None:
        fact_id = self._seed()
        self.index.hits = [{"fact_id": fact_id, "scope": SCOPE, "score": 0.93}]
        async with await self._client() as client:
            status = (await client.get("/v1/status")).json()
            self.assertTrue(status["ok"])
            self.assertEqual(status["data"]["facts"]["active"], 1)

            search = (await client.get("/v1/search", params={"query": "阿明喝什么", "scope": SCOPE})).json()
            self.assertTrue(search["ok"])
            self.assertEqual(search["data"][0]["fact_id"], fact_id)

            shown = (await client.get(f"/v1/facts/{fact_id}")).json()
            self.assertTrue(shown["ok"])
            self.assertEqual(shown["data"]["sources"][0]["message_id"], "m:101")

            retracted = (
                await client.post(f"/v1/facts/{fact_id}/retract", json={"reason": "manual"})
            ).json()
            self.assertTrue(retracted["ok"])
            self.assertEqual(retracted["data"]["status"], "retracted")

            # 重复 retract 是幂等的：同状态返回，不抛 500。
            again = (await client.post(f"/v1/facts/{fact_id}/retract", json={})).json()
            self.assertTrue(again["ok"])
            self.assertEqual(again["data"]["status"], "retracted")

            missing = await client.get("/v1/facts/no-such-fact")
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
