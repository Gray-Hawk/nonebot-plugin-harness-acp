"""FactIndex × Qdrant Edge 0.9.0 原生回归：exact 门、generation 影子重建、flush、错误映射。

本文件只跑**真实** ``qdrant_edge``（0.9.0），不用 mock 冒充原生实现；没有该可选依赖时
整类跳过。

设计要点：

* 每一次向量查询都必须显式带 ``SearchParams(exact=True)``，不得落回默认 HNSW；
  用 ``RecordingIndex`` 在 ``_run_search`` 处录制真实下发的 ``QueryRequest``。
* scope／subject_id 走 Edge 原生 payload filter（录制 request.filter 检查下推）。
* 重建用 generation 目录做影子索引，``index_state.json`` 事后原子切换；旧 generation
  必须等读者全部离开才清理。
* 写入后按 Edge 原生语义 flush；close 可重复调用。
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import threading
import time
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from nonebot_plugin_harness_acp.memory.index import FactIndex, FactIndexError, IndexFingerprintMismatch, IndexStateError

try:  # 真实 Edge 是可选依赖：宿主 venv 没有它时跳过，不污染主套件
    import qdrant_edge  # noqa: F401
    from importlib.metadata import version as _pkg_version

    _EDGE_VERSION = _pkg_version("qdrant-edge-py")
    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _EDGE_VERSION = ""
    _HAS_EDGE = False


SCOPE = "qqtpc+group+1"


def fact(fid, scope=SCOPE, subject="42", **overrides):
    row = {
        "fact_id": fid,
        "scope": scope,
        "subject_id": subject,
        "status": "active",
        "valid_from": 1,
        "valid_to": None,
        "content_sha256": "hash-" + fid,
        "text": "事实 " + fid,
    }
    row.update(overrides)
    return row


class RecordingIndex(FactIndex):
    """在真实查询／flush 之外只多记一笔，方便断言“门确实生效”。"""

    def __init__(self, data_dir):
        super().__init__(data_dir)
        self.requests = []
        self.flushes = []
        self.pause_after_enter = None  # threading.Event | None
        self.entered = threading.Event()

    def _run_search(self, generation, request):
        self.requests.append(request)
        if self.pause_after_enter is not None:
            self.entered.set()
            self.pause_after_enter.wait(10.0)
        return super()._run_search(generation, request)

    def _flush(self, generation):
        self.flushes.append(generation.name)
        return super()._flush(generation)


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请在工作树 .venv-memory 下运行本文件")
class EdgeKernelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.index = RecordingIndex(self.root)

    def tearDown(self):
        self.index.close()
        self.tmp.cleanup()

    # ----------------------------------------------------------- exact 门
    def test_every_vector_query_sends_explicit_exact_true(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
        self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3, subject_id="42")

        self.assertEqual(len(self.index.requests), 2)
        for request in self.index.requests:
            params = request.params
            self.assertIsNotNone(params, "查询必须显式传 SearchParams，不能吃默认（HNSW）路径")
            self.assertIs(params.exact, True, f"必须 exact=True，实际 {params!r}")
            self.assertIsNone(params.hnsw_ef, "exact 查询不应再调 hnsw_ef")

    def test_scope_and_subject_stay_native_filters(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("mine", subject="42"), [1.0, 0.0, 0.0])
        self.index.upsert(fact("other", subject="43"), [1.0, 0.0, 0.0])

        rows = self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=5, subject_id="42")
        self.assertEqual([row["fact_id"] for row in rows], ["mine"])

        request = self.index.requests[-1]
        conditions = {cond.key: cond.match.value for cond in request.filter.must}
        self.assertEqual(conditions, {"scope": SCOPE, "subject_id": "42"})

    def test_exact_self_query_returns_every_duplicate_and_never_misses_its_own_point(self):
        """真实 Edge 回归：精确自查询不丢项（同分重复项全回，逐点自查询都排第一）。"""
        self.index.ensure_model("test-v1", 8)
        rng = random.Random(20261201)
        dup_total = 48
        for i in range(dup_total):
            self.index.upsert(fact(f"dup{i}"), [1.0] + [0.0] * 7)

        noisy = {}
        for i in range(24):
            vector = [1.0] + [rng.uniform(0.0, 0.5) for _ in range(7)]
            noisy[f"near{i}"] = vector
            self.index.upsert(fact(f"near{i}"), vector)

        rows = self.index.search(SCOPE, [1.0] + [0.0] * 7, limit=dup_total)
        self.assertEqual(len(rows), dup_total)
        self.assertEqual({row["fact_id"] for row in rows}, {f"dup{i}" for i in range(dup_total)})
        for row in rows:
            self.assertAlmostEqual(row["score"], 1.0, places=6)

        for fid, vector in noisy.items():
            hits = self.index.search(SCOPE, vector, limit=3)
            self.assertTrue(hits, f"{fid} 的自查询没有任何结果")
            self.assertEqual(hits[0]["fact_id"], fid, f"{fid} 自查询没有排第一：{hits}")
            self.assertAlmostEqual(hits[0]["score"], 1.0, places=5)

    # ------------------------------------------------------------ 语义保持
    def test_min_score_and_cosine_score_semantics(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("same"), [1.0, 0.0, 0.0])
        self.index.upsert(fact("diag"), [0.6, 0.8, 0.0])
        self.index.upsert(fact("ortho"), [0.0, 1.0, 0.0])
        self.index.upsert(fact("opposite"), [-1.0, 0.0, 0.0])

        query = [1.0, 0.0, 0.0]
        rows = self.index.search(SCOPE, query, limit=10, min_score=0.0)
        self.assertEqual({row["fact_id"] for row in rows}, {"same", "diag"})
        scores = {row["fact_id"]: row["score"] for row in rows}
        self.assertAlmostEqual(scores["same"], 1.0, places=6)
        self.assertAlmostEqual(scores["diag"], 0.6, places=6)

        strict = self.index.search(SCOPE, query, limit=10, min_score=0.99)
        self.assertEqual([row["fact_id"] for row in strict], ["same"])

        everything = self.index.search(SCOPE, query, limit=10, min_score=-2.0)
        self.assertEqual(len(everything), 4, everything)
        negative = {row["fact_id"]: row["score"] for row in everything}
        self.assertAlmostEqual(negative["opposite"], -1.0, places=6)

    def test_empty_scope_and_dimension_errors_stay_fail_closed(self):
        with self.assertRaises(IndexStateError):
            self.index.search(SCOPE, [1.0, 0.0, 0.0])
        self.index.ensure_model("test-v1", 3)
        with self.assertRaises(IndexStateError):
            self.index.search("", [1.0, 0.0, 0.0])
        with self.assertRaises(IndexStateError):
            self.index.search("   ", [1.0, 0.0, 0.0])
        with self.assertRaises(IndexStateError):
            self.index.search(SCOPE, [1.0, 0.0])
        with self.assertRaises(ValueError):
            self.index.upsert(fact("bad"), [1.0, 0.0])
        self.assertEqual(self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=0), [])

    # --------------------------------------------------------------- 写入
    def test_every_write_flushes_and_survives_reopen(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index.upsert(fact("f2"), [0.0, 1.0, 0.0])
        self.index.delete("f2")
        self.assertEqual(
            self.index.flushes[:3], ["facts_0001"] * 3, "每次 upsert／delete 都要落一次原生 flush"
        )

        self.index.rebuild([(fact("f3"), [0.0, 0.0, 1.0])], fingerprint="test-v2", vector_size=3)
        active = self.index.active_collection
        self.assertIn(active, self.index.flushes, "重建后必须 flush 新 generation")

        self.index.close()
        reopened = FactIndex(self.root)
        try:
            reopened.ensure_model("test-v2", 3)
            rows = reopened.search(SCOPE, [0.0, 0.0, 1.0], limit=5)
            self.assertEqual([row["fact_id"] for row in rows], ["f3"])
            self.assertEqual(reopened.active_collection, active)
            with self.assertRaises(IndexFingerprintMismatch):
                reopened.ensure_model("test-v3", 3)
            with self.assertRaises(IndexFingerprintMismatch):
                reopened.ensure_model("test-v2", 4)
        finally:
            reopened.close()

    def test_close_is_idempotent(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index.close()
        self.index.close()
        rows = self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
        self.assertEqual([row["fact_id"] for row in rows], ["f1"])
        self.index.close()
        self.index.close()

    # ------------------------------------------------------ generation 生命周期
    def test_rebuild_writes_new_generation_dir_and_switches_state(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        self.assertEqual(self.index.active_collection, "facts_0001")
        self.assertTrue((self.root / "facts_0001").is_dir())

        self.index.rebuild([(fact("new"), [0.0, 1.0, 0.0])], fingerprint="test-v2", vector_size=3)
        self.assertEqual(self.index.active_collection, "facts_0002")
        state = json.loads((self.root / "index_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["collection"], "facts_0002")
        self.assertEqual(state["generation"], 2)
        self.assertEqual(state["fingerprint"], "test-v2")
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
            ["new"],
        )

        self.index.rebuild([(fact("newer"), [0.0, 0.0, 1.0])], fingerprint="test-v2", vector_size=3)
        self.assertEqual(self.index.active_collection, "facts_0003")
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [0.0, 0.0, 1.0], limit=3)],
            ["newer"],
        )

    def test_rebuild_failure_keeps_old_generation_and_leaves_no_shadow(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        before = self.index.active_collection

        def producer():
            yield fact("half", text="半截"), [0.0, 1.0, 0.0]
            raise RuntimeError("producer exploded")

        with self.assertRaises(RuntimeError):
            self.index.rebuild(producer(), fingerprint="test-v2", vector_size=3)
        self.assertEqual(self.index.active_collection, before)
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3)],
            ["old"],
            "重建失败后旧索引必须继续只读服务",
        )
        self.assertFalse(
            (self.root / "facts_0002").exists(), "失败的重建必须清掉影子 generation"
        )

        # 原生错误（payload 无法序列化）也必须映射成 FactIndexError，且旧索引不动
        with self.assertRaises(FactIndexError):
            self.index.rebuild(
                [(fact("bad", valid_from=object()), [0.0, 1.0, 0.0])],
                fingerprint="test-v2",
                vector_size=3,
            )
        self.assertEqual(self.index.active_collection, before)
        self.assertFalse((self.root / "facts_0003").exists())
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3)],
            ["old"],
        )

        self.index.close()  # Edge 对 generation 目录持有 WAL 独占锁：重开前必须先关
        reopened = FactIndex(self.root)
        try:
            reopened.ensure_model("test-v1", 3)
            self.assertEqual(
                [row["fact_id"] for row in reopened.search(SCOPE, [1.0, 0.0, 0.0], limit=3)],
                ["old"],
            )
        finally:
            reopened.close()

    def test_retired_generation_serves_readers_until_they_finish(self):
        """切换后旧 generation 仍可读；只有读者全部离开才允许清理目录。"""
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        old_dir = self.root / self.index.active_collection

        pause = threading.Event()
        self.index.pause_after_enter = pause
        results: list[list[dict]] = []
        failures: list[BaseException] = []

        def reader():
            try:
                results.append(self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3))
            except BaseException as exc:  # noqa: BLE001 - 线程内异常带回主线程
                failures.append(exc)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        try:
            self.assertTrue(self.index.entered.wait(10.0), "读线程没有进入查询")
            # 读者暂停在查询内部时完成一次重建：不能被读锁挡住
            begin = time.monotonic()
            self.index.rebuild(
                [(fact("new"), [0.0, 1.0, 0.0])], fingerprint="test-v2", vector_size=3
            )
            elapsed = time.monotonic() - begin
            self.assertLess(elapsed, 5.0, "影子重建不应等待暂停中的读者")
            self.assertEqual(self.index.active_collection, "facts_0002")
            self.assertTrue(old_dir.is_dir(), "读者未离开前不得删除旧 generation")
            new_rows = self.index.search(SCOPE, [0.0, 1.0, 0.0], limit=3)
            self.assertEqual([row["fact_id"] for row in new_rows], ["new"])
        finally:
            self.index.pause_after_enter = None
            pause.set()
            thread.join(30.0)

        self.assertFalse(failures, f"读线程失败：{failures}")
        self.assertFalse(thread.is_alive(), "读线程没有结束")
        self.assertEqual([row["fact_id"] for row in results[0]], ["old"], "读者应拿到旧索引快照")
        self.assertFalse(old_dir.exists(), "读者离开后必须回收旧 generation")

    # ---------------------------------------------------------- 迁移与自举
    def test_rebuild_bootstraps_over_missing_generation_after_engine_switch(self):
        """旧引擎留下的 state 指向不存在的 generation：ensure_model 关闭式失败，
        但 rebuild 必须能自举出新 generation（引擎切换／索引丢失后的迁移路径）。"""
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        self.index.close()
        shutil.rmtree(self.root / "facts_0001")  # 目录没了，state 还在

        broken = FactIndex(self.root)
        try:
            with self.assertRaises(IndexStateError):
                broken.ensure_model("test-v1", 3)
            written = broken.rebuild(
                [(fact("fresh"), [0.0, 1.0, 0.0])], fingerprint="test-v1", vector_size=3
            )
            self.assertEqual(written, 1)
            self.assertEqual(broken.active_collection, "facts_0002")
            self.assertEqual(
                [row["fact_id"] for row in broken.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
                ["fresh"],
            )
        finally:
            broken.close()

    def test_rebuild_without_prior_ensure_model_bootstraps_index(self):
        """与旧内核一致：还没 ensure_model 时也能直接 rebuild 建出第一代。"""
        written = self.index.rebuild(
            [(fact("first"), [0.0, 1.0, 0.0])], fingerprint="test-v1", vector_size=3
        )
        self.assertEqual(written, 1)
        self.assertEqual(self.index.active_collection, "facts_0001")
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
            ["first"],
        )
        self.index.ensure_model("test-v1", 3)  # 指纹一致：不重建、只绑定
        self.assertEqual(
            [row["fact_id"] for row in self.index.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
            ["first"],
        )

    # ------------------------------------------------- 状态不可信：不得删代／自举
    def _seed_generation(self, fid="keep"):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact(fid), [1.0, 0.0, 0.0])
        self.index.close()
        generation = self.root / "facts_0001"
        self.assertTrue(generation.is_dir())
        return generation

    def test_corrupt_state_file_keeps_generations_and_fails_closed(self):
        """状态文件损坏时：不删任何 generation、不新建空索引冒充可用，只能 rebuild 恢复。"""
        generation = self._seed_generation()
        state_path = self.root / "index_state.json"
        state_path.write_text("{broken", encoding="utf-8")

        reopened = FactIndex(self.root)
        try:
            self.assertTrue(
                generation.is_dir(), "损坏的 state 不能成为批量删除 generation 的依据"
            )
            self.assertEqual(
                state_path.read_text(encoding="utf-8"), "{broken", "损坏的 state 必须原样保留"
            )

            with self.assertRaises(IndexStateError) as caught:
                reopened.ensure_model("test-v1", 3)
            self.assertIn("index state file", str(caught.exception))
            self.assertTrue(generation.is_dir(), "ensure_model 失败后旧 generation 必须仍在")
            self.assertFalse(
                (self.root / "facts_0002").exists(), "不得凭空新建空代冒充可用索引"
            )

            with self.assertRaises(IndexStateError):
                reopened.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
            self.assertFalse((self.root / "facts_0002").exists())
            with self.assertRaises(IndexStateError):
                reopened.active_collection
            with self.assertRaises(IndexStateError):
                reopened.upsert(fact("late"), [1.0, 0.0, 0.0])
        finally:
            reopened.close()

        # 显式 rebuild 是恢复入口；成功切换后才允许后续可信启动回收旧代
        recovered = FactIndex(self.root)
        try:
            written = recovered.rebuild(
                [(fact("fresh"), [0.0, 1.0, 0.0])], fingerprint="test-v1", vector_size=3
            )
            self.assertEqual(written, 1)
            self.assertEqual(recovered.active_collection, "facts_0002")
            self.assertEqual(
                [row["fact_id"] for row in recovered.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
                ["fresh"],
            )
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["collection"], "facts_0002")
            self.assertTrue(generation.is_dir(), "切换瞬间不得销毁本进程未持有的旧代")
        finally:
            recovered.close()

        restarted = FactIndex(self.root)
        try:
            restarted.ensure_model("test-v1", 3)
            self.assertEqual(
                [row["fact_id"] for row in restarted.search(SCOPE, [0.0, 1.0, 0.0], limit=3)],
                ["fresh"],
            )
            self.assertFalse(
                generation.exists(), "只有可信、有效的 state 才允许判定并回收孤儿 generation"
            )
        finally:
            restarted.close()

    def test_state_file_without_collection_is_treated_as_corrupt(self):
        generation = self._seed_generation()
        state_path = self.root / "index_state.json"
        # 旧内核可能留下的结构残缺 state：缺 collection／缺 vector_size 都不足以描述可用代
        for payload in (
            {"vector_size": 3, "fingerprint": "test-v1"},
            {"collection": "facts_0001", "fingerprint": "test-v1"},
        ):
            state_path.write_text(json.dumps(payload), encoding="utf-8")
            reopened = FactIndex(self.root)
            try:
                self.assertTrue(generation.is_dir(), f"畸形 state 不得删代：{payload}")
                with self.assertRaises(IndexStateError):
                    reopened.ensure_model("test-v1", 3)
                with self.assertRaises(IndexStateError):
                    reopened.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
                self.assertFalse((self.root / "facts_0002").exists())
            finally:
                reopened.close()

    def test_missing_state_file_with_existing_generation_fails_closed(self):
        """状态文件缺失但磁盘仍有 generation：既不静默删除，也不新建空索引冒充满足。"""
        generation = self._seed_generation()
        (self.root / "index_state.json").unlink()

        reopened = FactIndex(self.root)
        try:
            self.assertTrue(generation.is_dir(), "state 缺失不得成为删除 generation 的依据")
            with self.assertRaises(IndexStateError) as caught:
                reopened.ensure_model("test-v1", 3)
            self.assertIn("index state file is missing", str(caught.exception))
            with self.assertRaises(IndexStateError):
                reopened.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
            self.assertFalse(
                (self.root / "facts_0002").exists(), "不得静默新建空索引冒充可用"
            )
        finally:
            reopened.close()

        # 真正空目录的首次 ensure_model 仍必须能自举
        fresh = FactIndex(self.root / "empty-fresh")
        try:
            fresh.ensure_model("test-v1", 3)
            self.assertEqual(fresh.active_collection, "facts_0001")
        finally:
            fresh.close()

    def test_failed_recovery_rebuild_keeps_corrupt_state_and_old_generation(self):
        """恢复型 rebuild 失败：state 原样保留、旧 generation 不动、影子清掉、仍关闭式失败。"""
        generation = self._seed_generation()
        state_path = self.root / "index_state.json"
        state_path.write_text("{broken", encoding="utf-8")

        reopened = FactIndex(self.root)
        try:
            def producer():
                yield fact("half"), [0.0, 1.0, 0.0]
                raise RuntimeError("producer exploded")

            with self.assertRaises(RuntimeError):
                reopened.rebuild(producer(), fingerprint="test-v1", vector_size=3)

            self.assertEqual(state_path.read_text(encoding="utf-8"), "{broken")
            self.assertTrue(generation.is_dir(), "失败必须保留旧索引现场")
            self.assertFalse((self.root / "facts_0002").exists(), "失败必须清掉影子代")
            with self.assertRaises(IndexStateError):
                reopened.ensure_model("test-v1", 3)
            with self.assertRaises(IndexStateError):
                reopened.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
        finally:
            reopened.close()

    # ------------------------------------------------------------ 错误映射
    def test_native_query_failure_maps_to_index_state_error(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index._active_generation().shard.close()  # 原生 shard 被外部关闭
        with self.assertRaises(IndexStateError) as caught:
            self.index.search(SCOPE, [1.0, 0.0, 0.0], limit=3)
        self.assertIn("qdrant_edge", str(caught.exception))

    def test_native_upsert_failure_maps_to_fact_index_error(self):
        self.index.ensure_model("test-v1", 3)
        with self.assertRaises(FactIndexError):
            self.index.upsert(fact("bad", valid_from=object()), [1.0, 0.0, 0.0])

    def test_missing_edge_dependency_is_reported_clearly(self):
        from nonebot_plugin_harness_acp.memory import index as index_module

        with mock.patch.object(index_module, "_EDGE_MODULE", None), mock.patch.dict(
            sys.modules, {"qdrant_edge": None}
        ):
            broken = FactIndex(self.root / "no-edge")
            with self.assertRaises(IndexStateError) as caught:
                broken.ensure_model("test-v1", 3)
            self.assertIn("qdrant-edge-py", str(caught.exception))
            broken.close()


class MemoryExtraDependencyTests(unittest.TestCase):
    """pyproject 的 memory extra：要 Edge，不要再要 qdrant-client。"""

    def test_memory_extra_pins_edge_and_drops_qdrant_client(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        extra = data["project"]["optional-dependencies"]["memory"]
        self.assertIn("qdrant-edge-py>=0.9.0,<1", extra)
        self.assertFalse(
            [item for item in extra if item.replace("_", "-").startswith("qdrant-client")],
            f"memory extra 不应再要求 qdrant-client：{extra}",
        )
        self.assertTrue(
            [item for item in extra if item.startswith("fastembed")], f"fastembed 必须保留：{extra}"
        )


if __name__ == "__main__":
    unittest.main()
