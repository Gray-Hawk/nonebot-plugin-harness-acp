import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nonebot_plugin_harness_acp.memory.index import FactIndex, IndexFingerprintMismatch, IndexStateError

try:  # 真实 Qdrant Edge 是可选依赖：宿主 venv 没有它时跳过，不污染主套件
    import qdrant_edge  # noqa: F401

    _HAS_EDGE = True
except Exception:  # noqa: BLE001
    _HAS_EDGE = False


def fact(fid, scope="qqtpc+group+1", text="事实", subject="42"):
    return {
        "fact_id": fid,
        "scope": scope,
        "subject_id": subject,
        "status": "active",
        "valid_from": 1,
        "valid_to": None,
        "content_sha256": "hash-" + fid,
        "text": text,
    }


@unittest.skipUnless(_HAS_EDGE, "qdrant-edge-py 未安装：请安装 [memory] 可选依赖后运行")
class FactIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.index = FactIndex(Path(self.tmp.name))

    def tearDown(self):
        self.index.close()
        self.tmp.cleanup()

    def test_embedded_upsert_search_scope_delete(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index.upsert(fact("f2", scope="qqtpc+group+2"), [0.0, 1.0, 0.0])
        rows = self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5)
        self.assertEqual([r["fact_id"] for r in rows], ["f1"])
        self.assertAlmostEqual(rows[0]["score"], 1.0, places=5)
        self.index.delete("f1")
        self.assertEqual(self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5), [])

    def test_search_before_model_and_fingerprint_mismatch_fail_closed(self):
        with self.assertRaises(IndexStateError):
            self.index.search("s", [1.0, 0.0, 0.0])
        self.index.ensure_model("test-v1", 3)
        with self.assertRaises(IndexFingerprintMismatch):
            self.index.ensure_model("test-v2", 3)

    def test_shadow_rebuild_switches_only_after_success(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        old_collection = self.index.active_collection
        self.index.rebuild(
            [(fact("new", text="新事实"), [0.0, 1.0, 0.0])],
            fingerprint="test-v2",
            vector_size=3,
        )
        self.assertNotEqual(self.index.active_collection, old_collection)
        rows = self.index.search("qqtpc+group+1", [0.0, 1.0, 0.0], limit=5)
        self.assertEqual([r["fact_id"] for r in rows], ["new"])
        self.assertEqual(self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5), [])

    def test_rebuild_failure_keeps_old_index_active(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])
        active = self.index.active_collection
        with self.assertRaises(ValueError):
            self.index.rebuild(
                [(fact("bad"), [1.0, 0.0])], fingerprint="test-v2", vector_size=3
            )
        self.assertEqual(self.index.active_collection, active)
        self.assertEqual(
            [r["fact_id"] for r in self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0])],
            ["old"],
        )

    def test_search_filters_by_subject(self):
        """人物过滤必须下推到索引查询，而不是只在 FTS 侧生效。"""
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("mine", subject="42"), [1.0, 0.0, 0.0])
        self.index.upsert(fact("other", subject="43"), [1.0, 0.0, 0.0])

        both = self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5)
        self.assertEqual({row["fact_id"] for row in both}, {"mine", "other"})

        only_mine = self.index.search(
            "qqtpc+group+1", [1.0, 0.0, 0.0], limit=5, subject_id="42"
        )
        self.assertEqual([row["fact_id"] for row in only_mine], ["mine"])

    def test_search_serves_old_index_while_rebuild_producer_is_paused(self):
        """设计 §7：新索引就绪前，旧索引继续服务只读召回。"""
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("old"), [1.0, 0.0, 0.0])

        producer_started = threading.Event()
        release_producer = threading.Event()

        def points():
            producer_started.set()
            release_producer.wait(10.0)
            yield fact("new", text="新事实"), [0.0, 1.0, 0.0]

        failures: list[BaseException] = []

        def run_rebuild():
            try:
                self.index.rebuild(points(), fingerprint="test-v2", vector_size=3)
            except BaseException as exc:  # noqa: BLE001 - 线程内异常要带回主线程
                failures.append(exc)

        worker = threading.Thread(target=run_rebuild, daemon=True)
        worker.start()
        try:
            self.assertTrue(producer_started.wait(10.0), "重建没有开始")
            begin = time.monotonic()
            rows = self.index.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5)
            elapsed = time.monotonic() - begin
            self.assertEqual([row["fact_id"] for row in rows], ["old"])
            self.assertLess(
                elapsed, 2.0, "影子重建期间旧索引必须继续服务只读查询，不得被重建锁阻塞"
            )
        finally:
            release_producer.set()
            worker.join(30.0)

        self.assertFalse(failures, f"重建失败: {failures}")
        self.assertFalse(worker.is_alive(), "重建没有结束")
        rows = self.index.search("qqtpc+group+1", [0.0, 1.0, 0.0], limit=5)
        self.assertEqual([row["fact_id"] for row in rows], ["new"])

    def test_state_survives_reopen_and_still_guards_fingerprint(self):
        self.index.ensure_model("test-v1", 3)
        self.index.upsert(fact("f1"), [1.0, 0.0, 0.0])
        self.index.close()

        reopened = FactIndex(Path(self.tmp.name))
        try:
            reopened.ensure_model("test-v1", 3)
            rows = reopened.search("qqtpc+group+1", [1.0, 0.0, 0.0], limit=5)
            self.assertEqual([r["fact_id"] for r in rows], ["f1"])
            with self.assertRaises(IndexFingerprintMismatch):
                reopened.ensure_model("test-v2", 3)
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
