"""Edge 维护闭环：完整性巡检、备份与从 SQLite 权威库全量重建。

只用真实 ``qdrant_edge``（0.9.0）与真实 SQLite；嵌入用**确定性替身**（按文本生成
互不相同的向量），损坏测试用真实 mmap 字节覆盖并先证明 damage_effective，不用 mock
冒充损坏或恢复。产品代码不 import 私有评测目录。

设计要点（与卡面逐条对应）：

* 巡检返回 healthy／degraded／corrupt／error 与可审计事实，不以“能打开”代表完整；
* 巡检只读：不删最后一代、不写 state、不自举空索引；
* 备份使用全新路径，SQLite 只读源 + online backup + quick_check，Edge 在 flush
  边界记录 state／活动代／文件清单与哈希，并在备份副本上重新打开实测；
* 全量重建只从 SQLite 与现有嵌入管线产生，复用 ``FactIndex.rebuild`` 影子切换。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行测试时的导入路径
    sys.path.insert(0, str(ROOT))

_DAMAGE_SCAN = 4096

_REAL_ENABLED = os.environ.get("MEMORY_REAL_EMBEDDING") == "1"
_REAL_CACHE = os.environ.get("MEMORY_MODEL_CACHE", "").strip()
_REAL_CACHE_PATH = Path(_REAL_CACHE).expanduser() if _REAL_CACHE else None
_NEED_REAL = unittest.skipUnless(
    _REAL_ENABLED and _REAL_CACHE_PATH is not None and _REAL_CACHE_PATH.is_dir(),
    "真实模型未启用：需要 MEMORY_REAL_EMBEDDING=1 且 MEMORY_MODEL_CACHE=<已缓存模型目录>",
)

from nonebot_plugin_harness_acp.memory import cli as memory_cli  # noqa: E402
from nonebot_plugin_harness_acp.memory import maintenance as mt  # noqa: E402
from nonebot_plugin_harness_acp.memory.embedding import EmbeddingError, model_fingerprint  # noqa: E402
from nonebot_plugin_harness_acp.memory.index import FactIndex, IndexStateError  # noqa: E402
from nonebot_plugin_harness_acp.memory.models import FactDraft, FactKind, FactSource, FactStatus  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import (  # noqa: E402
    MemoryService,
    MemoryServiceConfig,
    MemoryServiceError,
)
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

try:  # 真实 Edge 是可选依赖：宿主 venv 没有它时跳过，不污染主套件
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False

SCOPE = "qqtpc:group:1001"
OTHER_SCOPE = "qqtpc:group:2002"
FINGERPRINT = "fp-maintenance"
DIM = 8
NEED_EDGE = "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行本文件"


class TextEmbedding:
    """确定性嵌入：不同文本 → 不同向量；可注入失败。"""

    def __init__(self, dim: int = DIM) -> None:
        self._dim = dim
        self.calls: list[list[str]] = []
        self.fail_on_call: int | None = None
        self._closed = False

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def closed(self) -> bool:
        return self._closed

    def vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(str(text).encode("utf-8")).digest()
        return [((digest[i] / 255.0) - 0.5) * 2.0 + 0.01 for i in range(self._dim)]

    async def embed(self, texts):  # type: ignore[no-untyped-def]
        chunk = [str(text) for text in texts]
        self.calls.append(chunk)
        if self.fail_on_call is not None and len(self.calls) >= self.fail_on_call:
            raise EmbeddingError("injected embedding failure")
        return [self.vector(text) for text in chunk]

    async def close(self, *, timeout: float | None = None) -> None:
        self._closed = True


def draft(
    text: str,
    *,
    scope: str = SCOPE,
    subject: str | None = "u:7",
    message_id: str = "m:101",
) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=FactKind.PERSON,
        text=text,
        subject_id=subject,
        confidence=0.9,
        sources=(FactSource(message_id=message_id, scope=scope, source_ts=1_700_000_000.0),),
    )


def seed(store: MemoryStore) -> dict[str, str]:
    """六条事实：3 条合格（两个 scope）、1 条 superseded、1 条撤回、1 条隔离。"""
    first = store.add_fact(draft("阿明喜欢冰美式", message_id="m:101")).fact
    second = store.add_fact(draft("阿明每天早上七点跑步", message_id="m:102")).fact
    other = store.add_fact(
        draft("小红在杭州工作", scope=OTHER_SCOPE, subject="u:8", message_id="m:201")
    ).fact
    revised = store.revise_fact(
        second.fact_id,
        text="阿明每天晚上九点跑步",
        sources=(FactSource(message_id="m:103", scope=SCOPE, source_ts=1_700_000_100.0),),
    ).fact
    retracted = store.retract_fact(
        store.add_fact(
            draft("小红明天去上海", scope=OTHER_SCOPE, subject="u:9", message_id="m:202")
        ).fact.fact_id
    )
    quarantined = store.add_fact(
        FactDraft(
            scope=SCOPE,
            kind=FactKind.PERSON,
            text="没有来源的传闻",
            subject_id="u:7",
            confidence=0.4,
            sources=(),
        )
    ).fact
    assert retracted.status is FactStatus.RETRACTED
    assert quarantined.status is FactStatus.QUARANTINED
    return {
        "a1": first.fact_id,
        "a2_old": second.fact_id,
        "a2": revised.fact_id,
        "b1": other.fact_id,
        "b2": retracted.fact_id,
        "q1": quarantined.fact_id,
    }


def eligible(store: MemoryStore) -> list[Any]:
    return [fact for fact in store.iter_facts(status=FactStatus.ACTIVE) if not fact.superseded_by]


def prime_index(
    index: FactIndex, store: MemoryStore, embedding: TextEmbedding, *, fingerprint: str = FINGERPRINT
) -> list[str]:
    index.ensure_model(fingerprint, embedding.dim)
    facts = eligible(store)
    records = store.recall_records([fact.fact_id for fact in facts])
    for fact in facts:
        index.upsert(records[fact.fact_id], embedding.vector(fact.text))
    return [fact.fact_id for fact in facts]


def tree_files(root: Path) -> dict[str, int]:
    """相对路径 → 字节数（只看文件）。"""
    return {
        str(path.relative_to(root)): path.stat().st_size
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def state_bytes(data_dir: Path) -> bytes:
    return (data_dir / "index_state.json").read_bytes()


def generation_dirs(data_dir: Path) -> list[str]:
    return sorted(
        path.name for path in data_dir.iterdir() if path.is_dir() and path.name.startswith("facts_")
    )


def vector_chunk(data_dir: Path, generation: str) -> Path:
    chunks = sorted(
        (data_dir / generation).glob("segments/*/vector_storage-embedding/vectors/chunk_0.mmap")
    )
    assert chunks, "no vector chunk found"
    return max(chunks, key=lambda path: path.stat().st_size)


def damage_vector_region(path: Path) -> dict[str, Any]:
    """真实覆盖向量区里的**非零数据页**（工程验证 ops_recovery 同口径）。

    小索引的数据可能不从 4KiB 对齐处开始，因此先定位第一段非零字节，避免“写进去的
    全是原本就有的零”这种假损坏。
    """
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    offset = 0
    window = b""
    with path.open("rb") as handle:
        while offset < size:
            window = handle.read(_DAMAGE_SCAN)
            if not window:
                break
            if window.strip(b"\0"):
                break
            offset += len(window)
        if not window.strip(b"\0"):
            raise AssertionError(f"vector region has no non-zero data to damage: {path}")
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(b"\0" * min(65536, max(0, size - offset)))
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "bytes": size, "offset": offset, "before": before, "after": after}


@unittest.skipUnless(_HAS_EDGE, NEED_EDGE)
class MaintenanceCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")
        self.embedding = TextEmbedding()
        self.ids = seed(self.store)
        self.data = self.root / "data"
        self.index = FactIndex(self.data)
        self.live = prime_index(self.index, self.store, self.embedding)

    def tearDown(self) -> None:
        try:
            self.index.close()
        except Exception:  # noqa: BLE001
            pass
        self.store.close()
        self._tmp.cleanup()

    def probes(self, limit: int = 8) -> list[dict[str, Any]]:
        return mt.probe_facts(self.store, limit=limit)

    def inspect(self, index: FactIndex | None = None, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "probes": self.probes(),
            "embedding": self.embedding,
            "expected_fingerprint": FINGERPRINT,
            "expected_vector_size": DIM,
            "eligible_facts": len(eligible(self.store)),
        }
        kwargs.update(overrides)
        return mt.inspect_index(index or self.index, **kwargs)

    def reopen(self) -> FactIndex:
        self.index.close()
        self.index = FactIndex(self.data)
        return self.index


# --------------------------------------------------------------------------- #
# 1. 完整性巡检
# --------------------------------------------------------------------------- #
class InspectionTests(MaintenanceCase):
    def test_healthy_index_reports_auditable_facts(self) -> None:
        report = self.inspect()
        self.assertEqual(report["status"], "healthy", report)
        self.assertTrue(report["ok"])
        self.assertEqual(report["reason"], "")
        self.assertEqual(report["generation"]["active"], self.index.active_collection)
        self.assertTrue(report["generation"]["active_present"])
        self.assertGreater(report["generation"]["manifest_files"], 0)
        self.assertEqual(report["generation"]["missing_files"], [])
        self.assertEqual(report["generation"]["files"], len(tree_files(self.data / report["generation"]["active"])))
        self.assertEqual(len(report["state"]["sha256"]), 64)
        self.assertEqual(report["vectors"]["checked"], len(self.live))
        self.assertEqual(report["vectors"]["hits"], len(self.live))
        self.assertEqual(report["vectors"]["misses"], [])
        self.assertEqual(report["vectors"]["errors"], [])
        self.assertEqual(report["coverage"]["eligible_facts"], len(self.live))
        self.assertEqual(report["coverage"]["points"], len(self.live))
        self.assertEqual(report["coverage"]["missing"], 0)
        self.assertTrue(report["fingerprint"]["match"])
        self.assertTrue(report["vector_size"]["match"])
        names = {check["name"] for check in report["checks"]}
        for expected in (
            "state_trusted",
            "active_generation_present",
            "manifest_files_present",
            "self_query",
            "coverage_reconciles",
        ):
            self.assertIn(expected, names)
        self.assertTrue(all(check["ok"] for check in report["checks"]), report["checks"])

    def test_corrupt_state_is_corrupt_and_never_removes_last_generation(self) -> None:
        generations = generation_dirs(self.data)
        files_before = tree_files(self.data / self.index.active_collection)
        self.index.close()
        corrupt = b'{"collection": "facts_0001", "fingerprint": '
        (self.data / "index_state.json").write_bytes(corrupt)

        index = FactIndex(self.data)  # 状态不可信：构造本身不得删代或自举
        self.index = index
        report = self.inspect(index)
        self.assertEqual(report["status"], "corrupt", report)
        self.assertFalse(report["usable"])
        self.assertIn("state_untrusted", report["reason"])
        self.assertFalse(report["state"]["trusted"])
        self.assertTrue(report["state"]["problem"])
        self.assertEqual(generation_dirs(self.data), generations)
        self.assertEqual(tree_files(self.data / generations[0]), files_before)
        self.assertEqual(state_bytes(self.data), corrupt)
        with self.assertRaises(IndexStateError):
            index.ensure_model(FINGERPRINT, DIM)
        self.assertEqual(state_bytes(self.data), corrupt)  # 失败关闭也没有改写 state
        again = self.inspect(index)
        self.assertEqual(again["status"], "corrupt")
        self.assertEqual(generation_dirs(self.data), generations)

    def test_missing_state_with_generation_is_corrupt_not_bootstrapped(self) -> None:
        generations = generation_dirs(self.data)
        self.index.close()
        (self.data / "index_state.json").unlink()
        index = FactIndex(self.data)
        self.index = index

        report = self.inspect(index)
        self.assertEqual(report["status"], "corrupt", report)
        self.assertIn("state_untrusted", report["reason"])
        self.assertEqual(generation_dirs(self.data), generations)
        self.assertFalse((self.data / "index_state.json").exists())  # 不自举空索引
        with self.assertRaises(IndexStateError):
            index.ensure_model(FINGERPRINT, DIM)
        self.assertFalse((self.data / "index_state.json").exists())

    def test_missing_active_generation_directory_is_corrupt(self) -> None:
        active = self.index.active_collection
        self.index.close()
        shutil.rmtree(self.data / active)
        index = FactIndex(self.data)
        self.index = index

        report = self.inspect(index)
        self.assertEqual(report["status"], "corrupt", report)
        self.assertIn("generation", report["reason"])
        self.assertFalse(report["generation"]["active_present"])
        self.assertFalse((self.data / active).exists())  # 巡检不重建空代

    def test_missing_manifest_file_is_corrupt_even_if_shard_still_opens(self) -> None:
        active = self.index.active_collection
        meta = self.index.snapshot_metadata()
        self.assertGreater(meta["generation"]["manifest_files"], 0)
        self.index.close()
        # 删掉引擎仍能打开、但 manifest 明确声明过的向量区配置：缺件必须被检出。
        target = sorted((self.data / active).glob("segments/*/vector_storage-embedding/vectors/config.json"))[0]
        rel = str(target.relative_to(self.data / active))
        before_state = state_bytes(self.data)
        target.unlink()
        index = FactIndex(self.data)
        self.index = index

        report = self.inspect(index)
        self.assertEqual(report["status"], "corrupt", report)
        self.assertIn(rel, report["generation"]["missing_files"])
        self.assertIn("manifest_files", report["reason"])
        self.assertEqual(state_bytes(self.data), before_state)
        # 仍然不能因为“巡检说 corrupt”就自举或删代
        self.assertTrue((self.data / active).is_dir())

    def test_dimension_and_fingerprint_mismatch_are_corrupt(self) -> None:
        size_report = self.inspect(expected_vector_size=DIM + 1)
        self.assertEqual(size_report["status"], "corrupt", size_report)
        self.assertIn("vector_size", size_report["reason"])
        self.assertFalse(size_report["vector_size"]["match"])
        self.assertEqual(size_report["vector_size"]["expected"], DIM + 1)
        self.assertEqual(size_report["vector_size"]["actual"], DIM)

        fp_report = self.inspect(expected_fingerprint="fp-someone-else")
        self.assertEqual(fp_report["status"], "corrupt", fp_report)
        self.assertIn("fingerprint", fp_report["reason"])
        self.assertFalse(fp_report["fingerprint"]["match"])
        self.assertEqual(fp_report["fingerprint"]["actual"], FINGERPRINT)

    def test_empty_index_with_authoritative_facts_is_degraded_not_healthy(self) -> None:
        self.index.close()
        empty = FactIndex(self.root / "empty")
        empty.ensure_model(FINGERPRINT, DIM)  # 空索引：能打开但没有向量
        self.index = empty
        report = mt.inspect_index(
            empty,
            probes=self.probes(),
            embedding=self.embedding,
            expected_fingerprint=FINGERPRINT,
            expected_vector_size=DIM,
            eligible_facts=len(eligible(self.store)),
        )
        self.assertEqual(report["status"], "degraded", report)
        self.assertIn("coverage", report["reason"])
        self.assertTrue(report["usable"])  # 可用但不完整：必须与 corrupt 区分
        self.assertEqual(report["coverage"]["points"], 0)
        self.assertEqual(report["coverage"]["missing"], len(eligible(self.store)))
        self.assertFalse(report["ok"])

    def test_damaged_vector_region_is_detected_after_damage_is_proven_effective(self) -> None:
        baseline = self.inspect()
        self.assertEqual(baseline["status"], "healthy")
        self.assertEqual(baseline["vectors"]["hits"], baseline["vectors"]["checked"])
        active = self.index.active_collection
        chunk = vector_chunk(self.data, active)
        before_state = state_bytes(self.data)

        # 1) 先证明破坏有效：关闭 → 覆盖真实向量区 → 重新打开后检索降质或原生报错。
        self.index.close()
        damage = damage_vector_region(chunk)
        self.assertNotEqual(damage["before"], damage["after"])
        index = FactIndex(self.data)
        self.index = index
        degraded = mt.probe_hits(index, self.probes(), self.embedding)
        damage_effective = bool(degraded["errors"]) or degraded["hits"] < degraded["checked"]
        self.assertTrue(
            damage_effective,
            f"damage_effective 未成立：只覆盖文件但检索仍全命中 {degraded}",
        )

        # 2) 再验证巡检能检出：不以“引擎还能打开”代表完整。
        report = self.inspect(index)
        self.assertEqual(report["status"], "corrupt", report)
        self.assertIn("self_query", report["reason"])
        self.assertLess(report["vectors"]["hits"], report["vectors"]["checked"])
        self.assertEqual(report["generation"]["active_present"], True)
        self.assertEqual(generation_dirs(self.data), [active])  # 不删最后一代
        self.assertEqual(state_bytes(self.data), before_state)  # 不改写 state
        self.assertGreaterEqual(
            len(degraded["misses"]) + len(degraded["errors"]), 1
        )

    def test_inspection_without_probes_says_vectors_were_not_checked(self) -> None:
        report = mt.inspect_index(
            self.index,
            probes=None,
            expected_fingerprint=FINGERPRINT,
            expected_vector_size=DIM,
            eligible_facts=len(eligible(self.store)),
        )
        self.assertEqual(report["vectors"]["checked"], 0)
        self.assertEqual(report["status"], "healthy")  # 结构合格但明确记录未验内容
        check = {entry["name"]: entry for entry in report["checks"]}["self_query"]
        self.assertTrue(check["ok"])
        self.assertIn("not_requested", check["detail"])


# --------------------------------------------------------------------------- #
# 2. 备份
# --------------------------------------------------------------------------- #
class LiveDiskStateTests(MaintenanceCase):
    """运行中的进程必须按**磁盘现状**判健康，不能拿构造时缓存的 state 冒充。

    回归场景：真实 Edge 保持打开时把 ``index_state.json`` 覆写成损坏字节，
    巡检仍返回 healthy、``state.trusted=true``，而报告里的 sha256 已是损坏文件的新
    哈希——可信判定与磁盘读取口径分裂。
    """

    def _corrupt_live_state(self) -> bytes:
        self._original_state()  # 损坏前先留下原始 state 供后续用例改写
        corrupt = b"{review-live-corrupt-state"
        (self.data / "index_state.json").write_bytes(corrupt)
        return corrupt

    def _original_state(self) -> dict[str, Any]:
        if not hasattr(self, "_state_original"):
            self._state_original = json.loads(state_bytes(self.data))
        return dict(self._state_original)

    def _rewrite_live_state(self, **changes: Any) -> dict[str, Any]:
        payload = self._original_state()
        payload.update(changes)
        (self.data / "index_state.json").write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def test_live_corrupt_disk_state_is_corrupt_not_healthy(self) -> None:
        active = self.index.active_collection
        generations = generation_dirs(self.data)
        files_before = tree_files(self.data / active)
        self.assertEqual(self.inspect()["status"], "healthy")

        corrupt = self._corrupt_live_state()
        report = self.inspect()
        self.assertEqual(report["status"], "corrupt", report)
        self.assertFalse(report["usable"])
        self.assertFalse(report["state"]["trusted"])
        self.assertIn("state_untrusted", report["reason"])
        # 报告的 sha 就是损坏文件的哈希，可信判定不能再来自另一份缓存
        self.assertEqual(report["state"]["sha256"], hashlib.sha256(corrupt).hexdigest())
        self.assertFalse(report["state"].get("matches_process"))
        # 只读：state 与活动代逐字节不变，也没有冒出新代
        self.assertEqual(state_bytes(self.data), corrupt)
        self.assertEqual(generation_dirs(self.data), generations)
        self.assertEqual(tree_files(self.data / active), files_before)

    def test_live_missing_disk_state_is_corrupt_not_healthy(self) -> None:
        generations = generation_dirs(self.data)
        (self.data / "index_state.json").unlink()

        report = self.inspect()
        self.assertEqual(report["status"], "corrupt", report)
        self.assertFalse(report["state"]["present"])
        self.assertFalse(report["state"]["trusted"])
        self.assertFalse(report["state"].get("matches_process"))
        self.assertIn("state_untrusted", report["reason"])
        # 不自举空索引、不删代
        self.assertFalse((self.data / "index_state.json").exists())
        self.assertEqual(generation_dirs(self.data), generations)

    def test_live_valid_but_different_disk_state_is_corrupt(self) -> None:
        original = json.loads(state_bytes(self.data))
        for changes in (
            {"fingerprint": "fp-replaced-by-someone-else"},
            {"vector_size": DIM + 4},
            {"collection": "facts_9999"},
        ):
            with self.subTest(changes=changes):
                payload = self._rewrite_live_state(**changes)
                self.assertTrue(FactIndex._trusted_state(payload))  # 结构上“有效”
                report = self.inspect()
                self.assertEqual(report["status"], "corrupt", report)
                self.assertFalse(report["state"]["trusted"])
                self.assertFalse(report["state"].get("matches_process"))
                self.assertIn("state_untrusted", report["reason"])

        # 还原成原字节后仍健康：差异只来自被替换的磁盘状态，不是巡检本身变红
        (self.data / "index_state.json").write_text(json.dumps(original), encoding="utf-8")
        healthy = self.inspect()
        self.assertEqual(healthy["status"], "healthy", healthy)
        self.assertTrue(healthy["state"].get("matches_process"))

    def test_live_corruption_verdict_survives_reopen(self) -> None:
        active = self.index.active_collection
        corrupt = self._corrupt_live_state()
        live = self.inspect()
        reopened_index = self.reopen()
        reopened = self.inspect(reopened_index)

        self.assertEqual(live["status"], "corrupt", live)
        self.assertEqual(reopened["status"], "corrupt", reopened)
        self.assertFalse(reopened["state"]["trusted"])
        self.assertEqual(reopened["state"]["sha256"], hashlib.sha256(corrupt).hexdigest())
        self.assertEqual(state_bytes(self.data), corrupt)
        self.assertEqual(generation_dirs(self.data), [active])

    def test_backup_refuses_live_disk_state_mismatch_without_half_target(self) -> None:
        before_state = state_bytes(self.data)
        generations = generation_dirs(self.data)
        backups_root = self.root / "backups"

        def attempt() -> None:
            with self.assertRaises(mt.MaintenanceError) as ctx:
                mt.backup(
                    self.store,
                    self.index,
                    backups_root,
                    label="live",
                    probes=self.probes(),
                    embedding=self.embedding,
                    expected_fingerprint=FINGERPRINT,
                    expected_vector_size=DIM,
                )
            self.assertIn("trustworthy", str(ctx.exception))
            leftovers = list(backups_root.iterdir()) if backups_root.exists() else []
            self.assertEqual(leftovers, [])  # 无半截目标目录
            self.assertEqual(generation_dirs(self.data), generations)

        corrupt = self._corrupt_live_state()
        attempt()
        self.assertEqual(state_bytes(self.data), corrupt)
        # 结构有效但语义不同的磁盘 state 同样必须失败关闭
        self._rewrite_live_state(fingerprint="fp-other")
        attempt()
        self.assertEqual(generation_dirs(self.data), generations)

    def test_backup_dry_run_also_refuses_live_mismatch(self) -> None:
        backups_root = self.root / "backups"
        self.assertEqual(
            mt.backup(self.store, self.index, backups_root, dry_run=True)["status"], "planned"
        )
        self._corrupt_live_state()
        with self.assertRaises(mt.MaintenanceError):
            mt.backup(self.store, self.index, backups_root, dry_run=True)
        self.assertFalse(backups_root.exists())


class BackupTests(MaintenanceCase):
    def backup(self, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "label": "nightly",
            "probes": self.probes(),
            "embedding": self.embedding,
            "expected_fingerprint": FINGERPRINT,
            "expected_vector_size": DIM,
        }
        kwargs.update(overrides)
        return mt.backup(self.store, self.index, self.root / "backups", **kwargs)

    def test_backup_uses_fresh_paths_and_never_overwrites_old_backup(self) -> None:
        stamp = 1_800_000_000.0
        first = self.backup(now=stamp)
        self.assertTrue(first["ok"], first)
        first_root = Path(first["root"])
        first_hashes = first["index"]["hashes"]
        self.assertTrue(first_root.is_dir())

        second = self.backup(now=stamp)
        self.assertTrue(second["ok"], second)
        self.assertNotEqual(second["root"], first["root"])
        self.assertTrue(Path(second["root"]).is_dir())
        # 旧备份逐文件哈希不变（没有被覆盖）
        for rel, digest in first_hashes.items():
            path = first_root / "index" / first["index"]["generation"] / rel
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, rel)

    def test_sqlite_backup_uses_readonly_source_and_quick_checks(self) -> None:
        report = self.backup()
        self.assertTrue(report["ok"], report)
        database = report["database"]
        self.assertTrue(database["source_readonly"])
        self.assertEqual(database["quick_check"], "ok")
        target = Path(database["target"])
        self.assertTrue(target.is_file())
        self.assertEqual(len(database["sha256"]), 64)
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), database["sha256"])
        # 备份副本可独立读取，事实数/来源数与在线权威库一致
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
        try:
            facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            sources = conn.execute("SELECT COUNT(*) FROM fact_sources").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(facts, self.store.stats().active + self.store.stats().quarantined + self.store.stats().retracted)
        self.assertEqual(sources, 5)  # a1/a2_old/a2(修订来源)/b1/b2 各 1 条
        # 在线权威库仍然可写可读（备份没有锁住或破坏它）
        self.assertEqual(self.store.integrity_check(), True)

    def test_edge_backup_records_state_files_hashes_and_verifies_by_reopening(self) -> None:
        report = self.backup()
        self.assertTrue(report["ok"], report)
        index = report["index"]
        self.assertEqual(index["generation"], self.index.active_collection)
        self.assertEqual(len(index["state_sha256"]), 64)
        self.assertGreater(index["files"], 0)
        self.assertGreater(index["manifest_files"], 0)
        self.assertEqual(index["points"], len(self.live))
        self.assertEqual(index["backup_points"], len(self.live))
        self.assertTrue(index["verified"], index)
        self.assertEqual(index["inspection_status"], "healthy")
        self.assertEqual(len(index["hashes"]), index["files"])
        for rel, digest in index["hashes"].items():
            self.assertEqual(len(digest), 64, rel)
            self.assertTrue(
                (Path(index["target"]) / index["generation"] / rel).is_file(), rel
            )
            self.assertEqual(
                hashlib.sha256(
                    (Path(index["target"]) / index["generation"] / rel).read_bytes()
                ).hexdigest(),
                digest,
                rel,
            )
        # 备份根可以直接被生产同款 FactIndex 打开并召回
        copied = FactIndex(Path(index["target"]))
        try:
            hits = mt.probe_hits(copied, self.probes(), self.embedding)
        finally:
            copied.close()
        self.assertEqual(hits["hits"], hits["checked"])
        self.assertEqual(hits["errors"], [])

    def test_backup_failure_leaves_live_index_intact_and_no_partial_target(self) -> None:
        before_state = state_bytes(self.data)
        probes_before = mt.probe_hits(self.index, self.probes(), self.embedding)
        backups_root = self.root / "backups"
        original = mt._copy_tree_hashes  # noqa: SLF001 - 测试注入故障点
        calls = {"count": 0}

        def exploding_copy(source: Path, target: Path) -> dict[str, str]:
            calls["count"] += 1
            result = original(source, target)
            raise OSError("injected copy failure after partial copy")

        mt._copy_tree_hashes = exploding_copy  # type: ignore[assignment]
        try:
            with self.assertRaises(mt.MaintenanceError) as ctx:
                self.backup()
        finally:
            mt._copy_tree_hashes = original  # type: ignore[assignment]
        self.assertEqual(calls["count"], 1)
        self.assertIn("injected copy failure", str(ctx.exception))
        self.assertEqual(list(backups_root.iterdir()), [])  # 半截备份已清理
        self.assertEqual(state_bytes(self.data), before_state)
        probes_after = mt.probe_hits(self.index, self.probes(), self.embedding)
        self.assertEqual(probes_after["hits"], probes_before["hits"])
        self.assertEqual(probes_after["errors"], [])

    def test_backup_refuses_corrupt_state_instead_of_copying_a_half_index(self) -> None:
        self.index.close()
        (self.data / "index_state.json").write_bytes(b"{not json")
        index = FactIndex(self.data)
        self.index = index
        with self.assertRaises(mt.MaintenanceError) as ctx:
            self.backup()
        self.assertIn("trustworthy", str(ctx.exception))
        backups = list((self.root / "backups").iterdir()) if (self.root / "backups").exists() else []
        self.assertEqual(backups, [])  # 失败不留下空备份目录
        self.assertTrue(generation_dirs(self.data))  # 最后一代仍在

    def test_backup_dry_run_writes_nothing(self) -> None:
        report = self.backup(dry_run=True)
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["status"], "planned")
        self.assertFalse((self.root / "backups").exists())
        self.assertEqual(report["database"]["target"], None)
        self.assertEqual(report["index"]["generation"], self.index.active_collection)

    def test_sqlite_backup_target_is_never_overwritten(self) -> None:
        target = self.root / "existing.db"
        target.write_bytes(b"keep me")
        with self.assertRaises(mt.MaintenanceError):
            mt.backup_database(self.store.path, target)
        self.assertEqual(target.read_bytes(), b"keep me")


# --------------------------------------------------------------------------- #
# 3. 从 SQLite 权威库全量重建
# --------------------------------------------------------------------------- #
class RebuildTests(MaintenanceCase):
    def rebuild(self, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "fingerprint": FINGERPRINT,
            "vector_size": DIM,
        }
        kwargs.update(overrides)
        return mt.rebuild_from_store(self.store, self.index, self.embedding, **kwargs)

    def test_rebuild_writes_only_eligible_facts_and_verifies_counts(self) -> None:
        previous = self.index.active_collection
        report = self.rebuild()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "switched")
        self.assertEqual(report["eligible_facts"], 3)
        self.assertEqual(report["records"], 3)
        self.assertEqual(report["written"], 3)
        self.assertEqual(report["points_after"], 3)
        self.assertNotEqual(report["active_version"], previous)
        self.assertEqual(report["active_version"], self.index.active_collection)
        self.assertEqual(report["probe"]["hits"], report["probe"]["checked"])
        self.assertEqual(report["probe"]["misses"], [])
        self.assertEqual(report["sources"]["complete"], report["sources"]["checked"])
        self.assertEqual(report["sources"]["mismatched"], [])
        # superseded／撤回／隔离都不在索引里
        rows = self.index.search(SCOPE, self.embedding.vector("阿明喜欢冰美式"), limit=10)
        ids = {row["fact_id"] for row in rows}
        self.assertEqual(ids, {self.ids["a1"], self.ids["a2"]})
        rows = self.index.search(OTHER_SCOPE, self.embedding.vector("小红在杭州工作"), limit=10)
        self.assertEqual({row["fact_id"] for row in rows}, {self.ids["b1"]})
        # scope／subject 过滤契约仍在索引侧生效
        only_u8 = self.index.search(
            OTHER_SCOPE, self.embedding.vector("小红在杭州工作"), limit=10, subject_id="u:8"
        )
        self.assertEqual([row["fact_id"] for row in only_u8], [self.ids["b1"]])
        self.assertEqual(
            self.index.search(OTHER_SCOPE, self.embedding.vector("小红在杭州工作"), limit=10, subject_id="u:7"),
            [],
        )

    def test_rebuild_is_idempotent_and_survives_process_reopen(self) -> None:
        first = self.rebuild()
        second = self.rebuild()
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        self.assertEqual(first["eligible_facts"], second["eligible_facts"])
        self.assertEqual(first["written"], second["written"])
        self.assertEqual(first["probe"]["hits"], second["probe"]["hits"])
        self.assertNotEqual(first["active_version"], second["active_version"])

        index = self.reopen()
        index.ensure_model(FINGERPRINT, DIM)
        hits = mt.probe_hits(index, self.probes(), self.embedding)
        self.assertEqual(hits["hits"], hits["checked"])
        self.assertEqual(hits["errors"], [])
        self.assertEqual(index.active_collection, second["active_version"])

    def test_rebuild_failure_keeps_old_generation_serving(self) -> None:
        previous = self.index.active_collection
        before_state = state_bytes(self.data)
        self.embedding.fail_on_call = 2  # 第二批嵌入失败：必须在切换前中止
        with self.assertRaises(EmbeddingError):
            self.rebuild(batch_size=2)
        self.embedding.fail_on_call = None
        self.assertEqual(self.index.active_collection, previous)
        self.assertEqual(state_bytes(self.data), before_state)
        hits = mt.probe_hits(self.index, self.probes(), self.embedding)
        self.assertEqual(hits["hits"], hits["checked"])
        self.assertEqual(generation_dirs(self.data), [previous])  # 没有留下影子代

    def test_rebuild_shadow_failure_keeps_old_generation_and_cleans_shadow(self) -> None:
        previous = self.index.active_collection
        original = FactIndex._shadow_update  # noqa: SLF001 - 测试注入原生失败

        def exploding_update(generation, batch) -> None:  # type: ignore[no-untyped-def]
            raise OSError("injected native rebuild failure")

        FactIndex._shadow_update = staticmethod(exploding_update)  # type: ignore[assignment]
        try:
            with self.assertRaises(Exception) as ctx:
                self.rebuild(batch_size=1)
        finally:
            FactIndex._shadow_update = staticmethod(original)  # type: ignore[assignment]
        self.assertIn("injected native rebuild failure", str(ctx.exception))
        self.assertEqual(self.index.active_collection, previous)
        self.assertEqual(generation_dirs(self.data), [previous])

    def test_rebuild_recovers_from_untrusted_state(self) -> None:
        self.index.close()
        (self.data / "index_state.json").write_bytes(b"{}")
        index = FactIndex(self.data)
        self.index = index
        with self.assertRaises(IndexStateError):
            index.ensure_model(FINGERPRINT, DIM)

        report = self.rebuild()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "switched")
        index.ensure_model(FINGERPRINT, DIM)  # 恢复后指纹可用
        hits = mt.probe_hits(index, self.probes(), self.embedding)
        self.assertEqual(hits["hits"], hits["checked"])
        self.assertEqual(report["written"], 3)
        # 旧代没在重建里被删（切换后仍留在磁盘上，等下次可信启动回收）
        self.assertEqual(report["previous_version"], "")
        self.assertTrue(report["previous_on_disk"])
        self.assertTrue(set(report["previous_on_disk"]) <= set(generation_dirs(self.data)))

    def test_rebuild_refuses_when_source_integrity_is_broken(self) -> None:
        before_state = state_bytes(self.data)
        previous = self.index.active_collection
        # 把合格事实的来源删掉：权威库视图被破坏，重建必须拒绝而不是写残缺索引
        conn = sqlite3.connect(str(self.store.path))
        try:
            conn.execute("DELETE FROM fact_sources WHERE fact_id = ?", (self.ids["a1"],))
            conn.commit()
        finally:
            conn.close()
        report = self.rebuild()
        self.assertFalse(report["ok"], report)
        self.assertEqual(report["status"], "refused")
        self.assertEqual(report["reason"], "source_integrity")
        self.assertIn(self.ids["a1"], report["broken_sources"])
        self.assertEqual(self.index.active_collection, previous)
        self.assertEqual(state_bytes(self.data), before_state)

    def test_rebuild_refuses_truncated_eligible_set_instead_of_partial_index(self) -> None:
        before_state = state_bytes(self.data)
        previous = self.index.active_collection
        report = self.rebuild(eligible_limit=2)  # 夹具 3 条合格事实：命中上限必须拒绝
        self.assertFalse(report["ok"], report)
        self.assertEqual(report["status"], "refused")
        self.assertEqual(report["reason"], "eligible_limit")
        self.assertTrue(report["eligible_capped"])
        self.assertEqual(report["written"], 0)
        self.assertEqual(self.index.active_collection, previous)
        self.assertEqual(state_bytes(self.data), before_state)

    def test_rebuild_dry_run_reports_plan_without_writing(self) -> None:
        before_state = state_bytes(self.data)
        previous = self.index.active_collection
        report = self.rebuild(dry_run=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "planned")
        self.assertEqual(report["would_write"], 3)
        self.assertEqual(self.index.active_collection, previous)
        self.assertEqual(state_bytes(self.data), before_state)
        self.assertEqual(generation_dirs(self.data), [previous])

    def test_reads_keep_serving_while_rebuild_shadow_is_paused(self) -> None:
        old_rows = self.index.search(SCOPE, self.embedding.vector("阿明喜欢冰美式"), limit=5)
        self.assertEqual({row["fact_id"] for row in old_rows}, {self.ids["a1"], self.ids["a2"]})
        paused = threading.Event()
        release = threading.Event()
        original = FactIndex._shadow_update  # noqa: SLF001 - 暂停影子写，观察读取契约

        def slow_update(generation, batch) -> None:  # type: ignore[no-untyped-def]
            paused.set()
            release.wait(10.0)
            original(generation, batch)

        FactIndex._shadow_update = staticmethod(slow_update)  # type: ignore[assignment]
        failures: list[BaseException] = []

        def run() -> None:
            try:
                self.rebuild()
            except BaseException as exc:  # noqa: BLE001 - 线程内异常带回主线程
                failures.append(exc)

        worker = threading.Thread(target=run, daemon=True)
        try:
            worker.start()
            self.assertTrue(paused.wait(10.0))
            during = self.index.search(SCOPE, self.embedding.vector("阿明喜欢冰美式"), limit=5)
            self.assertEqual({row["fact_id"] for row in during}, {row["fact_id"] for row in old_rows})
        finally:
            release.set()
            worker.join(30.0)
            FactIndex._shadow_update = staticmethod(original)  # type: ignore[assignment]
        self.assertEqual(failures, [])


# --------------------------------------------------------------------------- #
# 4. 服务／管理／命令行入口
# --------------------------------------------------------------------------- #
class ServiceInterfaceTests(MaintenanceCase):
    def setUp(self) -> None:
        super().setUp()
        # 服务用 model_fingerprint(model_name, dim) 作为期望指纹：夹具必须同口径。
        self.fingerprint = model_fingerprint("test-model", DIM)
        self.index.close()
        shutil.rmtree(self.data, ignore_errors=True)
        self.index = FactIndex(self.data)
        prime_index(self.index, self.store, self.embedding, fingerprint=self.fingerprint)

    def service(self) -> MemoryService:
        config = MemoryServiceConfig(
            enabled=True,
            data_dir=self.data,
            model_name="test-model",
            model_dim=DIM,
            admin_enabled=False,
            recovery_timeout=0.2,
        )
        return MemoryService(
            config, store=self.store, index=self.index, embedding=self.embedding
        )

    def test_maintain_runs_off_the_event_loop_and_returns_real_report(self) -> None:
        service = self.service()
        import asyncio

        loop_thread = threading.get_ident()
        seen: dict[str, int] = {}
        original = mt.inspect_index

        def recording(*args: Any, **kwargs: Any) -> dict[str, Any]:
            seen["thread"] = threading.get_ident()
            return original(*args, **kwargs)

        mt.inspect_index = recording  # type: ignore[assignment]

        async def scenario() -> dict[str, Any]:
            await service.start()
            try:
                return await service.maintain("inspect")
            finally:
                await service.stop()

        try:
            report = asyncio.run(scenario())
        finally:
            mt.inspect_index = original  # type: ignore[assignment]
        self.assertEqual(report["status"], "healthy", report)
        self.assertNotEqual(seen.get("thread"), loop_thread)  # 走写队列工作线程

    def test_maintain_rejects_unknown_op_and_unstarted_service(self) -> None:
        import asyncio

        service = self.service()
        with self.assertRaises(MemoryServiceError):
            asyncio.run(service.maintain("inspect"))

        async def scenario() -> None:
            await service.start()
            try:
                with self.assertRaises(ValueError):
                    await service.maintain("vacuum")
            finally:
                await service.stop()

        asyncio.run(scenario())

    def test_service_dry_run_backup_and_rebuild_write_nothing(self) -> None:
        import asyncio

        service = self.service()
        before_state = state_bytes(self.data)
        previous = self.index.active_collection

        async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
            await service.start()
            try:
                backup = await service.maintain("backup", dry_run=True)
                rebuild = await service.maintain("rebuild", dry_run=True)
                return backup, rebuild
            finally:
                await service.stop()

        backup, rebuild = asyncio.run(scenario())
        self.assertTrue(backup["dry_run"])
        self.assertTrue(rebuild["dry_run"])
        self.assertFalse((self.data / "backups").exists())
        self.assertEqual(state_bytes(self.data), before_state)
        self.assertEqual(self.index.active_collection, previous)

    def test_service_backup_and_rebuild_return_real_results(self) -> None:
        import asyncio

        service = self.service()
        previous = self.index.active_collection

        async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
            await service.start()
            try:
                backup = await service.maintain("backup", label="service")
                rebuild = await service.maintain("rebuild")
                return backup, rebuild
            finally:
                await service.stop()

        backup, rebuild = asyncio.run(scenario())
        # 备份成功以副本重新打开实测为准，而不是“函数返回了”
        self.assertTrue(backup["ok"], backup)
        self.assertEqual(backup["database"]["quick_check"], "ok")
        self.assertTrue(backup["index"]["verified"])
        self.assertEqual(backup["index"]["backup_points"], 3)
        self.assertTrue(Path(backup["root"]).is_dir())
        self.assertTrue(str(backup["root"]).startswith(str(self.data / "backups")))
        # 重建走同一条写队列，返回计数与探针都是真跑出来的
        self.assertTrue(rebuild["ok"], rebuild)
        self.assertEqual(rebuild["written"], 3)
        self.assertNotEqual(rebuild["active_version"], previous)
        self.assertEqual(rebuild["probe"]["hits"], rebuild["probe"]["checked"])
        self.assertEqual(self.index.active_collection, rebuild["active_version"])

    def test_service_backup_surfaces_failure_instead_of_fake_ok(self) -> None:
        import asyncio

        self.index.close()
        (self.data / "index_state.json").write_bytes(b"{broken")
        self.index = FactIndex(self.data)
        service = self.service()  # 服务必须拿到重新打开后的（不可信）索引实例

        async def scenario() -> None:
            await service.start()
            try:
                await service.maintain("backup")
            finally:
                await service.stop()

        with self.assertRaises(mt.MaintenanceError) as ctx:
            asyncio.run(scenario())
        self.assertIn("trustworthy", str(ctx.exception))
        self.assertEqual(
            list((self.data / "backups").iterdir()) if (self.data / "backups").exists() else [], []
        )

    def test_cli_maintain_parser_and_confirmation_boundary(self) -> None:
        parser = memory_cli.build_parser()
        args = parser.parse_args(["maintain", "--op", "inspect"])
        self.assertEqual(args.op, "inspect")
        self.assertFalse(args.dry_run)
        dry = parser.parse_args(["maintain", "--op", "rebuild", "--dry-run"])
        self.assertTrue(dry.dry_run)
        # 非 dry-run 的 backup/rebuild 必须在发出任何请求前被确认机制挡住
        with self.assertRaises(memory_cli.ConfirmationRefused):
            memory_cli._dispatch(  # noqa: SLF001 - 确认边界在发请求之前
                parser.parse_args(["maintain", "--op", "backup"]), Path("/nonexistent.sock")
            )
        rendered = memory_cli._emit(  # noqa: SLF001 - 渲染契约
            "maintain",
            {
                "op": "inspect",
                "status": "healthy",
                "ok": True,
                "generation": {"active": "facts_0002"},
                "coverage": {"eligible_facts": 3, "points": 3, "missing": 0},
            },
            as_json=False,
        )
        self.assertIsNone(rendered)

    def test_offline_script_preserves_argparse_exit_codes(self):
        from contextlib import redirect_stderr
        from scripts import memory_maintenance as script

        with redirect_stdout(io.StringIO()) as help_output, redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(script.main(['--help']), 0)
            self.assertEqual(script.main(['--invalid']), 2)
        self.assertIn('usage:', help_output.getvalue())
        self.assertIn('usage:', errors.getvalue())

    def test_offline_script_dry_run_and_inspect(self) -> None:
        from scripts import memory_maintenance as script

        before_state = state_bytes(self.data)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = script.main(
                [
                    "--data-dir",
                    str(self.data),
                    "--op",
                    "rebuild",
                    "--dry-run",
                ],
                store=self.store,
                index=self.index,
                embedding=self.embedding,
            )
        self.assertEqual(code, 0)
        report = json.loads(buffer.getvalue())
        self.assertEqual(report["status"], "planned")
        self.assertEqual(report["would_write"], 3)
        self.assertEqual(state_bytes(self.data), before_state)

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = script.main(
                [
                    "--data-dir",
                    str(self.data),
                    "--op",
                    "inspect",
                    "--model",
                    "test-model",
                    "--model-dim",
                    str(DIM),
                ],
                store=self.store,
                index=self.index,
                embedding=self.embedding,
            )
        self.assertEqual(code, 0)
        report = json.loads(buffer.getvalue())
        self.assertEqual(report["status"], "healthy", report)
        self.assertEqual(report["vectors"]["hits"], report["vectors"]["checked"])


class StoreExtensionTests(unittest.TestCase):
    """``MemoryStore.indexable_facts`` 的行为反例：superseded 行不能白占 LIMIT。"""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name) / "facts.db")
        self.ids = seed(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_limit_applies_after_eligibility_filter_not_before(self) -> None:
        # 夹具顺序：a1(active) → a2_old(superseded) → b1(active) → … → a2(active)
        legacy = [
            fact
            for fact in self.store.iter_facts(status=FactStatus.ACTIVE, limit=2)
            if not fact.superseded_by
        ]
        self.assertEqual(len(legacy), 1)  # 旧路径：superseded 行占掉了名额
        indexable = self.store.indexable_facts(limit=2)
        self.assertEqual(len(indexable), 2)  # SQL 先过滤：上限是否截断才可信
        self.assertEqual([fact.fact_id for fact in indexable], [self.ids["a1"], self.ids["b1"]])
        self.assertEqual(
            [fact.fact_id for fact in self.store.indexable_facts(limit=10)],
            [self.ids["a1"], self.ids["b1"], self.ids["a2"]],
        )


@unittest.skipUnless(_HAS_EDGE, NEED_EDGE)
class RealEmbeddingMaintenanceTests(MaintenanceCase):
    """真实 BGE × 维护闭环：重建可召回，向量区真损坏可检出。"""

    @_NEED_REAL
    def test_real_bge_rebuild_then_real_vector_damage_is_detected(self) -> None:
        import asyncio
        from importlib import import_module

        embedding_module = import_module("nonebot_plugin_harness_acp.memory.embedding")
        cache = _REAL_CACHE_PATH
        assert cache is not None
        saved = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "HF_HOME")}
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("HF_HOME", str(cache / "hf"))
        backend = embedding_module.FastEmbedBackend(
            model_name=embedding_module.DEFAULT_MODEL_NAME, cache_dir=str(cache / "fastembed")
        )
        worker = embedding_module.EmbeddingWorker(backend, timeout_seconds=30.0, dim=512)
        fingerprint = model_fingerprint(embedding_module.DEFAULT_MODEL_NAME, 512)
        try:
            report = mt.rebuild_from_store(
                self.store, self.index, worker, fingerprint=fingerprint, vector_size=512
            )
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["written"], 3)
            self.assertEqual(report["probe"]["hits"], report["probe"]["checked"])
            probes = mt.probe_facts(self.store, limit=3)
            live = mt.probe_hits(self.index, probes, worker)
            self.assertEqual(live["hits"], live["checked"], live)

            active = self.index.active_collection
            chunk = vector_chunk(self.data, active)
            self.index.close()
            damage = damage_vector_region(chunk)
            self.assertNotEqual(damage["before"], damage["after"])
            index = FactIndex(self.data)
            self.index = index
            # damage_effective：真实模型向量下，原反例确实造成检索降质或原生错误
            damaged = mt.probe_hits(index, probes, worker)
            self.assertTrue(
                damaged["errors"] or damaged["hits"] < damaged["checked"],
                f"damage_effective 未成立：{damaged}",
            )
            inspection = mt.inspect_index(
                index,
                probes=probes,
                embedding=worker,
                expected_fingerprint=fingerprint,
                expected_vector_size=512,
                eligible_facts=len(eligible(self.store)),
            )
            self.assertEqual(inspection["status"], "corrupt", inspection)
            self.assertIn("self_query", inspection["reason"])
        finally:
            try:
                asyncio.run(worker.close(timeout=10.0))
            except Exception:  # noqa: BLE001 - 关闭失败不影响断言
                pass
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class AdminRouteTests(unittest.TestCase):
    """管理面 ``/v1/maintenance`` 路由契约（环境缺 starlette/uvicorn 时跳过）。"""

    def _app(self) -> Any:
        import importlib.util

        try:
            from starlette.testclient import TestClient
        except Exception as exc:  # noqa: BLE001 - 与既有 admin 套件同一环境限制
            self.skipTest(f"管理面依赖不可用：{type(exc).__name__}")
        spec = importlib.util.spec_from_file_location(
            "agent_admin_maintenance", ROOT / "nonebot_plugin_harness_acp" / "memory" / "admin.py"
        )
        if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
            self.skipTest("无法加载 memory/admin.py")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"管理面依赖不可用：{type(exc).__name__}")

        class _Service:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def maintain(self, op: str, *, dry_run: bool = False, label: str = "") -> dict[str, Any]:
                self.calls.append({"op": op, "dry_run": dry_run, "label": label})
                return {"op": op, "status": "planned", "ok": True, "dry_run": dry_run}

        service = _Service()
        return module.build_app(service), service

    def test_unknown_op_is_rejected_and_backup_needs_confirmation(self) -> None:
        try:
            from starlette.testclient import TestClient
        except Exception as exc:  # noqa: BLE001 - 环境缺管理面依赖时跳过
            self.skipTest(f"管理面依赖不可用：{type(exc).__name__}")

        app, service = self._app()
        with TestClient(app) as client:
            bad = client.post("/v1/maintenance", json={"op": "vacuum"})
            self.assertEqual(bad.status_code, 400, bad.text)
            needs_confirm = client.post("/v1/maintenance", json={"op": "backup"})
            self.assertEqual(needs_confirm.status_code, 400, needs_confirm.text)
            self.assertEqual(needs_confirm.json()["error"]["code"], "confirmation_required")
            ok = client.post(
                "/v1/maintenance", json={"op": "backup", "dry_run": True}
            )
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertEqual(ok.json()["data"]["status"], "planned")
        self.assertEqual(service.calls[0]["op"], "backup")
        self.assertTrue(service.calls[0]["dry_run"])


@unittest.skipUnless(_HAS_EDGE, NEED_EDGE)
class IndexExtensionTests(unittest.TestCase):
    """既有内核扩展的行为反例：扩展必须只读，且失败关闭。"""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.index = FactIndex(self.root)

    def tearDown(self) -> None:
        self.index.close()
        self._tmp.cleanup()

    def test_snapshot_metadata_on_uninitialised_dir_creates_nothing(self) -> None:
        meta = self.index.snapshot_metadata()
        self.assertFalse(meta["state"]["present"])
        self.assertFalse(meta["state"]["trusted"])
        self.assertEqual(meta["generation"]["on_disk"], [])
        self.assertIsNone(meta["generation"]["active"])
        self.assertFalse((self.root / "index_state.json").exists())

    def test_snapshot_metadata_is_readonly_on_corrupt_state(self) -> None:
        self.index.ensure_model(FINGERPRINT, 3)
        self.index.upsert(
            {
                "fact_id": "f1",
                "scope": SCOPE,
                "subject_id": "u:7",
                "status": "active",
                "valid_from": 1,
                "valid_to": None,
                "content_sha256": "h1",
            },
            [1.0, 0.0, 0.0],
        )
        self.index.close()
        (self.root / "index_state.json").write_bytes(b"{broken")
        index = FactIndex(self.root)
        self.index = index
        generations = generation_dirs(self.root)
        before = state_bytes(self.root)

        meta = index.snapshot_metadata()
        self.assertFalse(meta["state"]["trusted"])
        self.assertTrue(meta["state"]["problem"])
        self.assertIsNone(meta["manifest"])
        self.assertEqual(generation_dirs(self.root), generations)
        self.assertEqual(state_bytes(self.root), before)

    def test_flush_is_fail_closed_without_a_generation(self) -> None:
        with self.assertRaises(IndexStateError):
            self.index.flush()
        self.assertFalse((self.root / "index_state.json").exists())


if __name__ == "__main__":
    unittest.main()
