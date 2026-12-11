"""回归：记忆容量双水位、隐私分级与跨域召回开关。

覆盖四组契约：

1. 老库平滑迁移：缺 ``visibility`` / ``last_recalled_at`` / ``recall_count`` 列的
   既有 SQLite 库可以直接打开，老行默认 ``private`` 且不丢数据；
2. ``reindex`` 之后 ``facts.indexed_at`` / ``embedding_fingerprint`` 写齐，待处理
   ``embed`` 任务全部收口为 ``done``（``/v1/status`` 的 indexed 与 jobs.pending 才对得上）；
3. 容量双水位：软阈值只触发分层整理（``decision`` / ``group_event`` 按 LRU 温和退库，
   核心记忆受 365 天与豁免域保护），硬上限拒绝新增但放行去重合并／修订／撤回；
4. 隐私分级与跨域召回：抽取默认 ``private``、非法值回退 ``private``、``shareable``
   正常入库入索引；跨域开关关闭时零跨域，打开后只有本人群聊发言能拿到私聊域的
   ``shareable`` 事实，私聊 ``private`` 记忆绝不泄露。

全部使用临时目录里的真实 SQLite 与合成 ID（``10001`` / ``20001``），不触网、
不打开向量索引、不加载嵌入模型。
"""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import sys
from contextlib import closing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: F401,E402

from nonebot_plugin_harness_acp.core.delivery_ledger import make_scope_key  # noqa: E402
from nonebot_plugin_harness_acp.handlers import message_turns as turns  # noqa: E402
from nonebot_plugin_harness_acp.memory import (  # noqa: E402
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    JobKind,
    JobStatus,
    MemoryStore,
    sha256_text,
)
from nonebot_plugin_harness_acp.memory.extract import (  # noqa: E402
    ExtractionContext,
    parse_extraction,
)
from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: E402
from nonebot_plugin_harness_acp.memory.recall import recall  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import (  # noqa: E402
    MemoryService,
    MemoryServiceConfig,
)

ADAPTER = "milky"
MASTER_USER = "20001"
OTHER_USER = "30001"
GROUP_ID = "10001"
GROUP = make_scope_key(ADAPTER, False, MASTER_USER, GROUP_ID)
PRIVATE = make_scope_key(ADAPTER, True, MASTER_USER, None)
OTHER_GROUP = make_scope_key(ADAPTER, False, OTHER_USER, "10002")
DAY = 86400.0
FINGERPRINT = "fp-lifecycle"


def draft(
    text: str,
    *,
    scope: str = GROUP,
    kind: FactKind | str = FactKind.PERSON,
    subject: str | None = "u:20001",
    message_id: str = "m:1",
    visibility: Any = "private",
    valid_to: Any = None,
) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=kind,
        text=text,
        subject_id=subject,
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0),),
        valid_to=valid_to,
        visibility=visibility,
    )


class _FakeIndex:
    """索引替身：只记录调用，不打开任何原生 shard。"""

    def __init__(self) -> None:
        self.collection = "facts_0001"
        self.prepared: list[tuple[str, int]] = []
        self.searches: list[tuple[str, str | None]] = []
        self.upserts: list[str] = []
        self.rebuilds: list[int] = []

    def ensure_model(self, fingerprint: str, vector_size: int) -> None:
        self.prepared.append((fingerprint, int(vector_size)))

    @property
    def active_collection(self) -> str:
        return self.collection

    def search(
        self,
        scope: str,
        vector: Any,
        *,
        limit: int = 8,
        min_score: float = 0.0,
        subject_id: str | None = None,
        visibility: str | None = None,
    ) -> list[dict[str, Any]]:
        self.searches.append((str(scope), visibility))
        return []

    def upsert(self, fact: dict[str, Any], vector: Any) -> None:
        self.upserts.append(str(fact["fact_id"]))

    def delete(self, fact_id: str) -> None:
        return None

    def rebuild(self, points: Any, *, fingerprint: str, vector_size: int) -> int:
        rows = list(points)
        self.rebuilds.append(len(rows))
        self.collection = "facts_0002"
        return len(rows)

    def close(self) -> None:
        return None


class _FakeEmbedding:
    def __init__(self) -> None:
        self._dim = 4

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: Any) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def close(self, *, timeout: float | None = None) -> None:
        return None


class _StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def active(self, text: str, **kwargs) -> Any:
        now = kwargs.pop("now", None)
        result = self.store.add_fact(draft(text, **kwargs), now=now)
        self.assertEqual(result.fact.status, FactStatus.ACTIVE, result.fact.status_reason)
        return result.fact


# --------------------------------------------------------------- 1. 老库迁移
_LEGACY_FACTS_SCHEMA = """
CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE facts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id TEXT NOT NULL UNIQUE,
    scope TEXT NOT NULL,
    subject_id TEXT,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    confidence REAL NOT NULL,
    status TEXT NOT NULL,
    status_reason TEXT,
    valid_from REAL,
    valid_to REAL,
    superseded_by TEXT,
    replaces_fact_id TEXT,
    revision INTEGER NOT NULL DEFAULT 1,
    content_sha256 TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    indexed_at REAL,
    schema_version INTEGER NOT NULL,
    embedding_fingerprint TEXT
);
"""


class LegacySchemaMigrationTests(unittest.TestCase):
    def test_old_table_gains_columns_without_losing_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy" / "facts.db"
            path.parent.mkdir(parents=True)
            text = "阿明喜欢冰美式"
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript(_LEGACY_FACTS_SCHEMA)
                conn.execute(
                    "INSERT INTO schema_meta(key, value) VALUES ('schema_version', '1')"
                )
                conn.execute(
                    """
                    INSERT INTO facts(
                        fact_id, scope, subject_id, kind, text, confidence, status,
                        status_reason, valid_from, valid_to, superseded_by, replaces_fact_id,
                        revision, content_sha256, created_at, updated_at, indexed_at,
                        schema_version, embedding_fingerprint
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, 1, ?, ?, ?, NULL, 1, NULL)
                    """,
                    (
                        "legacy-fact-1",
                        GROUP,
                        "u:20001",
                        FactKind.PERSON.value,
                        text,
                        0.8,
                        FactStatus.ACTIVE.value,
                        sha256_text(text),
                        1_600_000_000.0,
                        1_600_000_000.0,
                    ),
                )
                conn.commit()

            store = MemoryStore(path)
            try:
                fact = store.get_fact("legacy-fact-1")
                self.assertIsNotNone(fact)
                # 缺列迁移的默认值：保守私有、从未召回、零计数。
                self.assertEqual(fact.visibility, "private")
                self.assertIsNone(fact.last_recalled_at)
                self.assertEqual(fact.recall_count, 0)
                self.assertEqual(fact.text, text)
                self.assertEqual(store.active_count(), 1)
            finally:
                store.close()

            with closing(sqlite3.connect(path)) as conn:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(facts)")}
            self.assertTrue({"visibility", "last_recalled_at", "recall_count"} <= columns)

            # 重复打开同一库必须幂等（迁移不能重复 ALTER）。
            again = MemoryStore(path)
            try:
                self.assertEqual(again.get_fact("legacy-fact-1").visibility, "private")
            finally:
                again.close()


# ------------------------------------------------- 容量口径与缺省上限一致
class IndexableCapacityConsistencyTests(unittest.TestCase):
    """重建口径的上限必须与容量硬上限同一量级，否则重建会静默少写。"""

    def test_defaults_match_hard_capacity(self) -> None:
        from nonebot_plugin_harness_acp.memory.store import MAX_INDEXABLE_FACTS

        config = MemoryServiceConfig()
        self.assertEqual(MAX_INDEXABLE_FACTS, 5000)
        self.assertEqual(config.hard_capacity_limit, 5000)
        self.assertEqual(config.soft_cleanup_threshold, 4800)
        self.assertEqual(config.protected_stale_days, 365)
        self.assertFalse(config.cross_scope_enabled)
        self.assertGreaterEqual(MAX_INDEXABLE_FACTS, config.hard_capacity_limit)
        for method in (MemoryStore.iter_facts, MemoryStore.indexable_facts):
            default = inspect.signature(method).parameters["limit"].default
            self.assertEqual(default, MAX_INDEXABLE_FACTS, method.__name__)


# ------------------------------------------------------- 2. reindex 收口账目
class ReindexAccountingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.index = _FakeIndex()
        self.embedding = _FakeEmbedding()
        self.service = MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.root,
                model_name="fixture-model",
                model_dim=4,
                admin_enabled=False,
            ),
            store=self.store,
            index=self.index,
            embedding=self.embedding,
        )

    async def asyncTearDown(self) -> None:
        await self.service.stop()
        self.store.close()
        self._tmp.cleanup()

    async def test_reindex_marks_indexed_and_completes_pending_embed_jobs(self) -> None:
        # 先启动服务，再写入事实：启动期 drain 不会再动这些任务，
        # 后续的收口只能来自 reindex 本身。
        await self.service.start()
        facts = [
            self.store.add_fact(draft(f"事实编号 {index}", message_id=f"m:{index}")).fact
            for index in range(1, 4)
        ]
        for fact in facts:
            self.assertIsNone(self.store.get_fact(fact.fact_id).indexed_at)
        self.assertEqual(
            len(self.store.list_jobs(kind=JobKind.EMBED, status=JobStatus.PENDING)), 3
        )

        result = await self.service.reindex()

        self.assertEqual(result["state"], "switched")
        self.assertEqual(result["facts"], 3)
        self.assertEqual(result["indexed"], 3)
        for fact in facts:
            refreshed = self.store.get_fact(fact.fact_id)
            self.assertIsNotNone(refreshed.indexed_at)
            self.assertEqual(refreshed.embedding_fingerprint, self.service.embedding_fingerprint)
        self.assertEqual(self.store.list_jobs(kind=JobKind.EMBED, status=JobStatus.PENDING), [])
        self.assertEqual(len(self.store.list_jobs(kind=JobKind.EMBED, status=JobStatus.DONE)), 3)

        status = await self.service.status()
        self.assertEqual(status["facts"]["indexed"], 3)
        self.assertEqual(status["jobs"]["pending"], 0)


# --------------------------------------------------- 3. 容量双水位与保护规则
class CapacityCleanupTests(_StoreCase):
    def _service(self, **overrides) -> MemoryService:
        params: dict[str, Any] = {
            "enabled": True,
            "data_dir": self.root,
            "model_name": "fixture-model",
            "model_dim": 4,
            "admin_enabled": False,
            "soft_cleanup_threshold": 4,
            "hard_capacity_limit": 6,
        }
        params.update(overrides)
        config = MemoryServiceConfig(**params)
        return MemoryService(
            config, store=self.store, index=_FakeIndex(), embedding=_FakeEmbedding()
        )

    def test_soft_watermark_allows_write_and_lru_retracts_operational_facts(self) -> None:
        service = self._service()
        oldest = self.active(
            "群活动：周五晚八点开黑", kind=FactKind.GROUP_EVENT, subject=None, now=1000.0
        )
        decision = self.active(
            "决定周五晚八点固定开黑", kind=FactKind.DECISION, subject=None, now=1001.0
        )
        person = self.active("阿明喜欢冰美式", kind=FactKind.PERSON, now=1002.0)
        preference = self.active("小圆偏好无糖", kind=FactKind.PREFERENCE, now=1003.0)
        self.assertEqual(self.store.active_count(), 4)  # 到软阈值仍照常写入

        async def _run() -> dict[str, Any]:
            return await service.run_capacity_cleanup(now=1004.0)

        result = asyncio.run(_run())
        self.assertEqual(result["soft_threshold"], 4)
        self.assertEqual(result["active_before"], 4)
        # 软阈值只让活跃数压回阈值以下：退掉最久未出现的一条 group_event。
        self.assertEqual(result["lru_retracted"], [oldest.fact_id])
        self.assertEqual(self.store.get_fact(oldest.fact_id).status, FactStatus.RETRACTED)
        self.assertEqual(
            self.store.get_fact(oldest.fact_id).status_reason, "capacity_lru_cleanup"
        )
        for kept in (decision, person, preference):
            self.assertEqual(self.store.get_fact(kept.fact_id).status, FactStatus.ACTIVE)
        self.assertEqual(self.store.active_count(), 3)

    def test_core_facts_never_lru_deleted_before_365_days(self) -> None:
        service = self._service()
        for index, kind in enumerate(
            (FactKind.PERSON, FactKind.PREFERENCE, FactKind.QUOTE, FactKind.PERSON)
        ):
            self.active(
                f"核心记忆条目 {index}", kind=kind, message_id=f"m:{index}", now=2000.0 + index
            )

        result = asyncio.run(service.run_capacity_cleanup(now=2004.0))
        # 没有可退的候选：核心记忆未满 365 天，绝不因 LRU 退库。
        self.assertEqual(result["lru_retracted"], [])
        self.assertGreaterEqual(result["lru_protected"], 1)
        self.assertEqual(self.store.active_count(), 4)

    def test_core_fact_retires_only_after_a_year_of_silence(self) -> None:
        one_year = 400 * DAY
        service = self._service()
        stale = self.active("很久没被提起的核心事实", kind=FactKind.QUOTE, now=1.0)
        fresh = [
            self.active(
                f"近期核心事实 {index}",
                kind=kind,
                message_id=f"m:{index}",
                now=one_year - 30 + index,
            )
            for index, kind in enumerate(
                (FactKind.PERSON, FactKind.PREFERENCE, FactKind.QUOTE)
            )
        ]
        self.assertEqual(self.store.active_count(), 4)

        # 300 天零出现：仍是保护期，最久未出现的核心事实也不能退库。
        result = asyncio.run(service.run_capacity_cleanup(now=300 * DAY))
        self.assertEqual(result["lru_retracted"], [])
        self.assertEqual(self.store.get_fact(stale.fact_id).status, FactStatus.ACTIVE)

        # 满 365 天零出现：允许温和退库，近期出现过的一条都不动。
        result = asyncio.run(service.run_capacity_cleanup(now=one_year))
        self.assertEqual(result["lru_retracted"], [stale.fact_id])
        self.assertEqual(self.store.get_fact(stale.fact_id).status, FactStatus.RETRACTED)
        for fact in fresh:
            self.assertEqual(self.store.get_fact(fact.fact_id).status, FactStatus.ACTIVE)

    def test_exempt_scope_core_facts_are_never_retracted(self) -> None:
        service = self._service()
        deep_past = 500 * DAY
        private_person = self.active(
            "主人的长期偏好", kind=FactKind.PREFERENCE, scope=PRIVATE, now=1.0
        )
        other_stale = self.active(
            "群友超期偏好",
            kind=FactKind.PREFERENCE,
            scope=GROUP,
            subject="u:other",
            message_id="m:stale",
            now=2.0,
        )
        for index in range(2):
            self.active(
                f"群友近期偏好 {index}",
                kind=FactKind.PREFERENCE,
                scope=GROUP,
                subject=f"u:fresh{index}",
                message_id=f"m:fresh{index}",
                now=deep_past - 5 * DAY + index,
            )

        result = asyncio.run(
            service.run_capacity_cleanup(exempt_scopes=(PRIVATE,), now=deep_past)
        )
        self.assertEqual(result["lru_retracted"], [other_stale.fact_id])
        self.assertNotIn(private_person.fact_id, result["lru_retracted"])
        self.assertEqual(self.store.get_fact(private_person.fact_id).status, FactStatus.ACTIVE)
        self.assertGreaterEqual(result["lru_protected"], 1)

    def test_hard_limit_refuses_new_fact_but_allows_merge_and_revision(self) -> None:
        facts = []
        for index in range(6):
            result = self.store.add_fact(
                draft(f"容量条目 {index}", message_id=f"m:{index + 1}"), max_active=6
            )
            self.assertTrue(result.created)
            facts.append(result.fact)
        self.assertEqual(self.store.active_count(), 6)

        refused = self.store.add_fact(
            draft("满库后的新事实", message_id="m:90"), max_active=6
        )
        self.assertFalse(refused.created)
        self.assertTrue(refused.capacity_blocked)
        self.assertIsNone(refused.fact)
        self.assertEqual(self.store.active_count(), 6)

        # 去重合并到已有活跃事实照常放行，并带回合并进来的来源。
        merged = self.store.add_fact(
            draft("容量条目 0", message_id="m:91"), max_active=6
        )
        self.assertFalse(merged.created)
        self.assertFalse(merged.capacity_blocked)
        self.assertEqual(merged.fact.fact_id, facts[0].fact_id)
        self.assertEqual(merged.merged_sources, ("m:91",))

        # 修订与撤回在满库时同样必须可用，否则内容无法纠正、库也无法腾出位置。
        revised = self.store.revise_fact(
            facts[1].fact_id,
            text="容量条目 1（已纠正）",
            sources=(FactSource(message_id="m:20", scope=GROUP),),
        )
        self.assertEqual(revised.fact.revision, 2)
        retracted = self.store.retract_fact(facts[2].fact_id, reason="fixture")
        self.assertEqual(retracted.status, FactStatus.RETRACTED)
        # 修订用新 revision 顶替旧行，活跃数不变；撤回真的腾出一个位置。
        self.assertEqual(self.store.active_count(), 5)

    def test_write_crossing_soft_watermark_schedules_single_flight_cleanup(self) -> None:
        async def _scenario() -> tuple[bool, bool, dict[str, Any], int]:
            service = self._service()
            await service.start()
            try:
                for index in range(4):
                    self.active(
                        f"触发条目 {index}",
                        kind=FactKind.GROUP_EVENT,
                        subject=None,
                        message_id=f"m:{index}",
                        now=3000.0 + index,
                    )
                first = service.schedule_capacity_cleanup()
                second = service.schedule_capacity_cleanup()  # 单飞：第二次不再排队
                await service.wait_capacity_cleanup()
                report = await service.run_capacity_cleanup(now=3010.0)
                return first, second, report, self.store.active_count()
            finally:
                await service.stop()

        first, second, report, remaining = asyncio.run(_scenario())
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(report["lru_retracted"], [])
        self.assertLess(remaining, 4)  # 后台整理已经把水位压回软阈值以下

    def test_operational_facts_retract_before_stale_protected_and_beyond_64_prefix(self) -> None:
        """第二步 decision 必须早于第三步超期核心事实退库，且不被前 64 条保护项截断。"""
        base = 1_700_000_000.0
        now = base + 400 * 86400
        stale_person = self.active(
            "超期人物事实",
            kind=FactKind.PERSON,
            subject="u:old",
            message_id="m:p0",
            now=base,
        )
        # 放 70 条较老但未满 365 天的受保护项，验证清理池不会被 64 条窗口截断。
        for index in range(70):
            self.active(
                f"受保护偏好 {index}",
                kind=FactKind.PREFERENCE,
                subject=f"u:pref{index}",
                message_id=f"m:pref{index}",
                now=now - 200 * 86400 + index,
            )
        newer_decision = self.active(
            "可优先退库的决策",
            kind=FactKind.DECISION,
            subject=None,
            message_id="m:d1",
            now=now - 10 * 86400,
        )
        service = self._service(
            soft_cleanup_threshold=72, hard_capacity_limit=80, protected_stale_days=365
        )
        report = asyncio.run(service.run_capacity_cleanup(now=now))
        self.assertEqual(report["lru_retracted"], [newer_decision.fact_id])
        self.assertEqual(
            self.store.get_fact(newer_decision.fact_id).status, FactStatus.RETRACTED
        )
        self.assertEqual(
            self.store.get_fact(stale_person.fact_id).status, FactStatus.ACTIVE
        )

    def test_master_private_scope_is_auto_exempt_from_capacity_cleanup(self) -> None:
        """自动整理不传 exempt_scopes 时，master_users 推导的主人私聊核心记忆依然永久豁免。"""
        base = 1_700_000_000.0
        now = base + 400 * 86400
        master_pref = self.active(
            "主人私聊核心偏好",
            scope=PRIVATE,
            kind=FactKind.PREFERENCE,
            subject=f"u:{MASTER_USER}",
            message_id="m:mp1",
            now=base,
        )
        other_pref = self.active(
            "群聊超期偏好",
            scope=GROUP,
            kind=FactKind.PREFERENCE,
            subject="u:other",
            message_id="m:gp1",
            now=base + 10,
        )
        fake_lists = type("_Lists", (), {"master_users": {f"{ADAPTER}:{MASTER_USER}"}})()
        service = self._service(
            soft_cleanup_threshold=2, hard_capacity_limit=6, protected_stale_days=365
        )
        with patch(
            "nonebot_plugin_harness_acp.core.user_lists.load_user_lists",
            return_value=fake_lists,
        ):
            report = asyncio.run(service.run_capacity_cleanup(now=now))
        self.assertEqual(report["lru_retracted"], [other_pref.fact_id])
        self.assertEqual(self.store.get_fact(master_pref.fact_id).status, FactStatus.ACTIVE)
        self.assertEqual(self.store.get_fact(other_pref.fact_id).status, FactStatus.RETRACTED)


# --------------------------------------------------------- 4. 隐私分级入库
class VisibilityExtractionTests(_StoreCase):
    def _context(self) -> ExtractionContext:
        return ExtractionContext(
            scope=GROUP,
            summary_text="m:1 阿明说：我习惯先写测试。",
            sources={"m:1": FactSource(message_id="m:1", scope=GROUP)},
        )

    def _plan(self, **extra):
        payload = {
            "facts": [
                {
                    "text": "主人习惯先写测试再写实现",
                    "kind": "preference",
                    "confidence": 0.9,
                    "sources": ["m:1"],
                    **extra,
                }
            ]
        }
        plan = parse_extraction(payload, context=self._context())
        self.assertEqual(plan.rejected, ())
        return plan.facts[0].draft

    def test_missing_visibility_defaults_to_private(self) -> None:
        self.assertEqual(self._plan().visibility, "private")

    def test_illegal_visibility_falls_back_to_private(self) -> None:
        self.assertEqual(self._plan(visibility="public").visibility, "private")
        self.assertEqual(self._plan(visibility=None).visibility, "private")

    def test_shareable_is_stored_and_indexed_with_payload(self) -> None:
        shareable = self._plan(visibility="shareable")
        self.assertEqual(shareable.visibility, "shareable")
        result = self.store.add_fact(shareable)
        self.assertEqual(result.fact.visibility, "shareable")
        self.assertEqual(self.store.get_fact(result.fact.fact_id).visibility, "shareable")

        record = self.store.recall_records([result.fact.fact_id])[result.fact.fact_id]
        self.assertEqual(FactIndex._payload(record)["visibility"], "shareable")


# ------------------------------------------------------ 5. 跨域召回开关门禁
class CrossScopeRecallTests(_StoreCase):
    def _service(self, *, cross_scope: bool) -> MemoryService:
        return MemoryService(
            MemoryServiceConfig(
                enabled=True,
                data_dir=self.root,
                model_name="fixture-model",
                model_dim=4,
                admin_enabled=False,
                cross_scope_enabled=cross_scope,
            ),
            store=self.store,
            index=_FakeIndex(),
            embedding=_FakeEmbedding(),
        )

    def test_disabled_switch_keeps_recall_single_domain(self) -> None:
        extra, subject = turns._cross_scope_recall_params(
            self._service(cross_scope=False),
            adapter_name=ADAPTER,
            is_private=False,
            user_id=MASTER_USER,
            group_id=GROUP_ID,
            scope=GROUP,
        )
        self.assertEqual((extra, subject), ((), None))

    def test_enabled_switch_applies_to_any_user_in_group_and_private(self) -> None:
        service = self._service(cross_scope=True)
        other_private = make_scope_key(ADAPTER, True, OTHER_USER, None)

        # 普通群友在群里发言：带出本人私聊域 + 本人 subject_id，不依赖 master_users。
        self.assertEqual(
            turns._cross_scope_recall_params(
                service,
                adapter_name=ADAPTER,
                is_private=False,
                user_id=OTHER_USER,
                group_id="10002",
                scope=OTHER_GROUP,
            ),
            ((other_private,), f"u:{OTHER_USER}"),
        )

        # 私聊发言：本人私聊域就是当前域，不再重复放进 extra，但保留 subject_id 跨查其它群。
        self.assertEqual(
            turns._cross_scope_recall_params(
                service,
                adapter_name=ADAPTER,
                is_private=True,
                user_id=OTHER_USER,
                group_id=None,
                scope=other_private,
            ),
            ((), f"u:{OTHER_USER}"),
        )

    def test_second_pass_enforces_shareable_owner_and_platform_boundaries(self) -> None:
        """召回层二次校验：private 零例外、他人事实拦截、跨平台域拦截。"""
        other_private = make_scope_key(ADAPTER, True, OTHER_USER, None)
        facts = {
            "fact-private": {
                "fact_id": "fact-private",
                "scope": other_private,
                "subject_id": f"u:{OTHER_USER}",
                "kind": "person",
                "text": "群友的私密关系细节",
                "status": "active",
                "visibility": "private",
                "indexed_at": 1.0,
                "superseded_by": None,
                "sources": [
                    {"message_id": "m:1", "scope": other_private, "source_ts": 1_700_000_000.0}
                ],
            },
            "fact-third-party-in-private": {
                "fact_id": "fact-third-party-in-private",
                "scope": other_private,
                "subject_id": f"u:{MASTER_USER}",
                "kind": "preference",
                "text": "私聊里提到的别人通用习惯",
                "status": "active",
                "visibility": "shareable",
                "indexed_at": 1.0,
                "superseded_by": None,
                "sources": [
                    {"message_id": "m:2", "scope": other_private, "source_ts": 1_700_000_000.0}
                ],
            },
            "fact-other-user-group": {
                "fact_id": "fact-other-user-group",
                "scope": GROUP,
                "subject_id": f"u:{MASTER_USER}",
                "kind": "preference",
                "text": "别人在别的群的通用习惯",
                "status": "active",
                "visibility": "shareable",
                "indexed_at": 1.0,
                "superseded_by": None,
                "sources": [
                    {"message_id": "m:3", "scope": GROUP, "source_ts": 1_700_000_000.0}
                ],
            },
            "fact-other-platform": {
                "fact_id": "fact-other-platform",
                "scope": "discord:group:99",
                "subject_id": f"u:{OTHER_USER}",
                "kind": "preference",
                "text": "其它平台的通用习惯",
                "status": "active",
                "visibility": "shareable",
                "indexed_at": 1.0,
                "superseded_by": None,
                "sources": [
                    {"message_id": "m:4", "scope": "discord:group:99", "source_ts": 1_700_000_000.0}
                ],
            },
        }
        result = recall(
            "通用习惯 私密关系",
            scope=OTHER_GROUP,
            facts=facts,
            fts_hits=[SimpleNamespace(fact_id=fid, score=1.0) for fid in facts],
            extra_shareable_scopes=(other_private,),
            cross_scope_subject_id=f"u:{OTHER_USER}",
        )
        self.assertTrue(result.is_empty)
        reasons = {item.fact_id: item.reason for item in result.dropped}
        self.assertEqual(reasons["fact-private"], "visibility_not_shareable")
        self.assertEqual(reasons["fact-third-party-in-private"], "subject_mismatch")
        self.assertEqual(reasons["fact-other-user-group"], "subject_mismatch")
        self.assertEqual(reasons["fact-other-platform"], "scope_mismatch")

    def test_any_user_cross_scope_recalls_own_shareable_across_groups_and_private(self) -> None:
        other_private = make_scope_key(ADAPTER, True, OTHER_USER, None)

        async def _scenario() -> tuple[Any, Any, Any, list[tuple[str, str | None]]]:
            # 普通群友 OTHER_USER 在私聊留下的非隐私习惯（省略 subject_id）与隐私事实
            priv_share = self.store.add_fact(
                draft(
                    "写代码时习惯优先写单测验证",
                    kind=FactKind.PREFERENCE,
                    scope=other_private,
                    subject=None,
                    message_id="m:11",
                    visibility="shareable",
                )
            ).fact
            priv_secret = self.store.add_fact(
                draft(
                    "私聊里的隐秘心事不对外讲",
                    kind=FactKind.PERSON,
                    scope=other_private,
                    subject=f"u:{OTHER_USER}",
                    message_id="m:12",
                    visibility="private",
                )
            ).fact
            # 同一群友在群 A 留下的非隐私习惯与隐私梗
            group_a_share = self.store.add_fact(
                draft(
                    "讨论方案习惯优先列出验收清单",
                    kind=FactKind.PREFERENCE,
                    scope=GROUP,
                    subject=f"u:{OTHER_USER}",
                    message_id="m:13",
                    visibility="shareable",
                )
            ).fact
            group_a_secret = self.store.add_fact(
                draft(
                    "群A专属内部隐私梗不外传",
                    kind=FactKind.GROUP_EVENT,
                    scope=GROUP,
                    subject=f"u:{OTHER_USER}",
                    message_id="m:14",
                    visibility="private",
                )
            ).fact
            # 另一位用户 MASTER_USER 在群 A 的非隐私习惯：绝不能串给 OTHER_USER
            someone_else_share = self.store.add_fact(
                draft(
                    "别人习惯优先用暗色主题写文档",
                    kind=FactKind.PREFERENCE,
                    scope=GROUP,
                    subject=f"u:{MASTER_USER}",
                    message_id="m:15",
                    visibility="shareable",
                )
            ).fact
            for fact in (
                priv_share,
                priv_secret,
                group_a_share,
                group_a_secret,
                someone_else_share,
            ):
                self.store.mark_indexed(fact.fact_id, embedding_fingerprint=FINGERPRINT)

            service = self._service(cross_scope=True)
            await service.start()
            try:
                # 1) 开关未传跨域参数：群 B 零跨域
                plain = await service.recall("习惯优先", scope=OTHER_GROUP)
                # 2) OTHER_USER 在群 B 发言：同时带回私聊 + 群 A 自己的 shareable，绝不带 private/他人
                in_group_b = await service.recall(
                    "习惯优先",
                    scope=OTHER_GROUP,
                    extra_shareable_scopes=(other_private,),
                    cross_scope_subject_id=f"u:{OTHER_USER}",
                )
                # 3) OTHER_USER 在私聊发言：带回群 A 自己的 shareable，绝不带群 A 的 private/他人
                in_private = await service.recall(
                    "习惯优先",
                    scope=other_private,
                    cross_scope_subject_id=f"u:{OTHER_USER}",
                )
                return plain, in_group_b, in_private, list(service._index.searches)
            finally:
                await service.stop()

        plain, in_group_b, in_private, searches = asyncio.run(_scenario())
        self.assertTrue(plain.is_empty)
        self.assertFalse(in_group_b.is_empty)
        self.assertIn("单测验证", in_group_b.block)
        self.assertIn("验收清单", in_group_b.block)
        self.assertNotIn("隐秘心事", in_group_b.block)
        self.assertNotIn("内部隐私梗", in_group_b.block)
        self.assertNotIn("暗色主题", in_group_b.block)

        self.assertFalse(in_private.is_empty)
        self.assertIn("验收清单", in_private.block)
        self.assertNotIn("内部隐私梗", in_private.block)
        self.assertNotIn("暗色主题", in_private.block)

        self.assertIn((other_private, "shareable"), searches)
        self.assertIn((GROUP, "shareable"), searches)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()