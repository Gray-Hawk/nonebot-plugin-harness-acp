"""只读 QQ 历史 ``SummarySource``：窗口几何、归属收口、媒体标记与幂等回采。

全部使用合成 SQLite（权限、号码、正文都是假的），不连生产库、不打印真实数据。

覆盖任务卡的硬约束：
- 按 ``(adapter, private_owner_id, group_id IS NULL)`` 收口；跨 adapter 同域合并，
  跨 owner／群聊／归属未知的行绝不混入；
- 按 id 升序切窗，边界确定；同一快照重跑得到逐字节一致的 content；
- 每行保留真实 m:id、human／bot、真实 sender 与正文；媒体只追加真实 idx 与 m:id；
- 源库以 ``mode=ro`` + ``PRAGMA query_only=ON`` 打开，只读不写；
- 复用既有 ``MemoryIngestor``／游标／``record_summary`` 唯一键，重放幂等。
"""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.ingest import (  # noqa: E402
    IngestError,
    MemoryIngestor,
    SummaryPageItem,
)
from nonebot_plugin_harness_acp.memory.qq_history import (  # noqa: E402
    DEFAULT_WINDOW_CHARS,
    DEFAULT_WINDOW_ROWS,
    QqHistoryReader,
    QqHistorySource,
    history_session_id,
)
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

OWNER = "9001"
OTHER_OWNER = "9002"

LEDGER_SCHEMA = """
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    adapter TEXT NOT NULL,
    group_id TEXT,
    user_id TEXT NOT NULL,
    nickname TEXT NOT NULL,
    content TEXT NOT NULL,
    is_bot INTEGER NOT NULL,
    reply_to_ts INTEGER,
    qq_message_id TEXT,
    private_owner_id TEXT,
    at_ids TEXT,
    reply_to_msg_id INTEGER,
    quote_prefix_len INTEGER
);
CREATE TABLE message_images (
    message_id INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    url TEXT NOT NULL,
    sha256 TEXT,
    mime_type TEXT,
    kind TEXT NOT NULL DEFAULT 'image',
    PRIMARY KEY (message_id, idx)
);
"""

#: (id, adapter, group_id, user_id, is_bot, private_owner_id, content)
ROWS = [
    (10, "onebotv11", None, "9001", 0, OWNER, "第一条：早上好"),
    (11, "milky", None, "5555", 1, OWNER, "自动回复：早上好呀"),
    (12, "onebotv11", "77", "9001", 0, None, "群里的消息"),
    (13, "onebotv11", None, "9002", 0, OTHER_OWNER, "别人的私聊"),
    (14, "milky", None, "9003", 0, None, "归属未知的私聊"),
    (15, "milky", None, "9001", 0, OWNER, "中文🙂\n第二行还在同一条消息里"),
    (16, "onebotv12", None, "9001", 1, OWNER, "另一驱动的 bot 行"),
]

#: (message_id, idx, kind)
IMAGES = [(10, 0, "image"), (10, 1, "sticker")]


def build_ledger(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.executescript(LEDGER_SCHEMA)
        con.executemany(
            "INSERT INTO messages(id, ts, adapter, group_id, user_id, nickname, content, "
            "is_bot, private_owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (mid, 1_700_000_000_000 + mid, adapter, group_id, user_id, "nick", content,
                 is_bot, owner)
                for mid, adapter, group_id, user_id, is_bot, owner, content in ROWS
            ],
        )
        con.executemany(
            "INSERT INTO message_images(message_id, idx, url, sha256, mime_type, kind) "
            "VALUES (?, ?, ?, NULL, 'image/jpeg', ?)",
            [(mid, idx, f"https://example.invalid/{mid}/{idx}", kind) for mid, idx, kind in IMAGES],
        )
        con.commit()
    finally:
        con.close()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(128 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_source(path: Path, **kwargs) -> QqHistorySource:
    reader = QqHistoryReader(path)
    return QqHistorySource(reader, owner=OWNER, **kwargs)


def drain(source: QqHistorySource, *, limit: int = 64) -> list:
    """把来源按 ``fetch`` 协议全部走完（不经过 MemoryIngestor）。"""

    async def run() -> list:
        pages = []
        after = 0
        for _ in range(1000):
            page = await source.fetch(
                session_key=source.session_id, after_id=after, limit=limit
            )
            pages.append(page)
            if not page.items:
                break
            after = page.next_after_id
            if not page.has_more:
                break
        return pages

    return asyncio.run(run())


class ReaderTests(unittest.TestCase):
    def test_reader_is_read_only_and_never_writes_the_source(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            before = file_sha256(path)
            reader = QqHistoryReader(path)
            try:
                self.assertTrue(reader.query_only)
                self.assertIsNotNone(reader.get_content(10))
                self.assertEqual(reader.get_message_targets([10, 12])[10][2], OWNER)
                self.assertNotIn(14, reader.get_message_targets([14]))  # 归属未知不参与
            finally:
                reader.close()
            self.assertEqual(file_sha256(path), before)
            self.assertFalse((Path(tmp) / "messages.db-wal").exists())

    def test_missing_ledger_fails_with_a_machine_readable_code(self) -> None:
        with self.assertRaises(Exception) as caught:
            QqHistoryReader(Path("/nonexistent/definitely-not-here.db"))
        self.assertEqual(getattr(caught.exception, "code", ""), "ledger_unavailable")


class WindowGeometryTests(unittest.TestCase):
    def test_only_target_owner_private_rows_appear_in_id_order(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=1, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                pages = drain(source)
                items = [item for page in pages for item in page.items]
                self.assertEqual([item.row_id for item in items], [10, 11, 15, 16])
                body = "\n".join(item.content for item in items)
                self.assertNotIn("群里的消息", body)
                self.assertNotIn("别人的私聊", body)
                self.assertNotIn("归属未知的私聊", body)
            finally:
                source.close()

    def test_row_cap_splits_windows_and_reports_has_more(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                pages = drain(source)
                self.assertEqual([len(page.items) for page in pages], [1, 1])
                self.assertIn("m:10 ", pages[0].items[0].content)
                self.assertIn("m:11 ", pages[0].items[0].content)
                self.assertIn("m:15 ", pages[1].items[0].content)
                self.assertIn("m:16 ", pages[1].items[0].content)
                self.assertEqual([page.has_more for page in pages], [True, False])
                self.assertEqual(pages[0].next_after_id, 11)
                self.assertEqual(pages[1].next_after_id, 16)
                self.assertEqual(pages[1].items[0].row_id, 16)
            finally:
                source.close()

    def test_char_cap_splits_windows_and_a_single_long_message_still_fits(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=64, max_chars=30)
            try:
                pages = [page for page in drain(source) if page.items]
                self.assertEqual(len(pages), 4)  # 每条都超 30 字符 → 一条一窗
                self.assertTrue(all(len(page.items) == 1 for page in pages))
            finally:
                source.close()

    def test_replay_of_the_same_snapshot_is_byte_identical(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            first = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            second = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                one = [(item.row_id, item.content.encode()) for page in drain(first)
                       for item in page.items]
                two = [(item.row_id, item.content.encode()) for page in drain(second)
                       for item in page.items]
                self.assertEqual(one, two)
                self.assertEqual(first.session_id, second.session_id)
            finally:
                first.close()
                second.close()

    def test_defaults_match_the_task_card_geometry(self) -> None:
        self.assertEqual(DEFAULT_WINDOW_CHARS, 6000)
        self.assertEqual(DEFAULT_WINDOW_ROWS, 64)

    def test_cross_adapter_rows_share_one_namespace(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            for adapter in ("onebotv11", "milky", "onebotv12"):
                reader = QqHistoryReader(path)
                source = QqHistorySource(reader, owner=OWNER, adapters=(adapter,))
                try:
                    self.assertEqual(source.session_id, history_session_id(source.logical_scope))
                finally:
                    source.close()
            reader = QqHistoryReader(path)
            source = QqHistorySource(reader, owner=OWNER)
            try:
                # QQTPC 四个 transport 同属 qqtpc:private:<owner>，命名空间不随 adapter 变
                self.assertNotIn(OWNER, source.session_id)
                self.assertEqual(source.logical_scope, "qqtpc:private:" + OWNER)
                ids = [item.row_id for page in drain(source, limit=1) for item in page.items]
                self.assertEqual(ids, [10, 11, 15, 16])
            finally:
                source.close()

    def test_unknown_owner_yields_an_empty_page(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            reader = QqHistoryReader(path)
            source = QqHistorySource(reader, owner="0000")
            try:
                page = asyncio.run(
                    source.fetch(session_key=source.session_id, after_id=0, limit=64)
                )
                self.assertEqual(page.items, ())
                self.assertFalse(page.has_more)
                self.assertEqual(page.next_after_id, 0)
            finally:
                source.close()

    def test_foreign_session_key_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path)
            try:
                with self.assertRaises(IngestError) as caught:
                    asyncio.run(source.fetch(session_key="other-ns", after_id=0, limit=64))
                self.assertEqual(caught.exception.code, "source_mismatch")
            finally:
                source.close()


class ContentTests(unittest.TestCase):
    def test_each_line_keeps_real_mid_role_sender_and_body(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=1)
            try:
                lines = [item.content for page in drain(source) for item in page.items]
                self.assertEqual(
                    lines[0],
                    "m:10 human u:9001: 第一条：早上好 [图 m:10#0] [表情包 m:10#1]",
                )
                self.assertEqual(lines[1], "m:11 bot u:5555: 自动回复：早上好呀")
                self.assertEqual(lines[2], "m:15 human u:9001: 中文🙂\n第二行还在同一条消息里")
                self.assertEqual(lines[3], "m:16 bot u:9001: 另一驱动的 bot 行")
            finally:
                source.close()

    def test_media_marks_follow_idx_order_and_invent_nothing_without_media(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path)
            try:
                text = "\n".join(item.content for page in drain(source) for item in page.items)
                self.assertIn("[图 m:10#0] [表情包 m:10#1]", text)
                self.assertNotIn("#2", text)
                without = [line for line in text.splitlines() if line.startswith("m:11 ")]
                self.assertEqual(len(without), 1)
                self.assertNotIn("[", without[0])
            finally:
                source.close()

    def test_timestamp_comes_from_the_last_row_of_the_window(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                pages = [page for page in drain(source) if page.items]
                self.assertAlmostEqual(pages[0].items[0].timestamp, (1_700_000_000_000 + 11) / 1000.0)
            finally:
                source.close()


class IngestReuseTests(unittest.TestCase):
    """复用既有 ingestor／游标／唯一键：不新增表、不另造任务。"""

    def _ingestor(self, store, source, **kwargs) -> MemoryIngestor:
        return MemoryIngestor(
            store,
            session_id=source.session_id,
            logical_scope=source.logical_scope,
            source=source,
            page_limit=kwargs.pop("page_limit", 64),
            **kwargs,
        )

    def test_pull_creates_summaries_and_advances_the_existing_cursor(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            store = MemoryStore(Path(tmp) / "facts.db")
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                report = asyncio.run(self._ingestor(store, source).pull())
                self.assertEqual(report.pulled, 2)
                self.assertEqual(report.created, 2)
                self.assertEqual(report.job_created, 2)
                self.assertEqual(report.after_id, 16)
                cursor = store.get_cursor(source.session_id)
                self.assertIsNotNone(cursor)
                self.assertEqual(cursor.last_row_id, 16)
                self.assertEqual(cursor.logical_scope, "qqtpc:private:" + OWNER)
            finally:
                source.close()
                store.close()

    def test_replay_is_idempotent_and_does_not_reset_jobs(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            store = MemoryStore(Path(tmp) / "facts.db")
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                ingestor = self._ingestor(store, source)
                asyncio.run(ingestor.pull())
                jobs_before = len(store.list_jobs())
                again = asyncio.run(ingestor.pull())
                self.assertEqual(again.pulled, 0)
                replay = asyncio.run(ingestor.pull(since_row_id=0))
                self.assertEqual(replay.created, 0)
                self.assertEqual(replay.duplicates, 2)
                self.assertEqual(replay.job_created, 0)
                self.assertEqual(len(store.list_jobs()), jobs_before)
                self.assertEqual(store.get_cursor(source.session_id).last_row_id, 16)
            finally:
                source.close()
                store.close()

    def test_resume_across_processes_starts_from_the_persisted_cursor(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            db = Path(tmp) / "facts.db"
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            store = MemoryStore(db)
            try:
                first = self._ingestor(store, source, max_pages=1)
                report = asyncio.run(first.pull())
                self.assertEqual(report.pulled, 1)
                self.assertEqual(store.get_cursor(source.session_id).last_row_id, 11)
            finally:
                source.close()
                store.close()

            reopened = MemoryStore(db)
            source2 = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                report = asyncio.run(self._ingestor(reopened, source2).pull())
                self.assertEqual(report.pulled, 1)
                self.assertEqual(report.outcomes[0].row_id, 16)
                self.assertEqual(reopened.get_cursor(source2.session_id).last_row_id, 16)
            finally:
                source2.close()
                reopened.close()

    def test_body_change_rewrites_the_same_summary_without_moving_scope(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            store = MemoryStore(Path(tmp) / "facts.db")
            source = make_source(path, max_rows=1, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                asyncio.run(self._ingestor(store, source, max_pages=1).pull())
                before = store.get_cursor(source.session_id)
                con = sqlite3.connect(path)
                con.execute(
                    "UPDATE messages SET content = ? WHERE id = 10", ("第一条：改过的正文",)
                )
                con.commit()
                con.close()
                source.close()

                fresh = make_source(path, max_rows=1, max_chars=DEFAULT_WINDOW_CHARS)
                report = asyncio.run(self._ingestor(store, fresh, max_pages=1).pull(since_row_id=0))
                self.assertEqual(report.rewritten, 1)
                summary = store.get_summary_by_target(f"{fresh.session_id}#10")
                self.assertIn("改过的正文", summary.content)
                after = store.get_cursor(fresh.session_id)
                self.assertEqual(after.logical_scope, before.logical_scope)
                self.assertEqual(after.last_row_id, 10)
                fresh.close()
            finally:
                store.close()


class ScanTests(unittest.TestCase):
    """dry-run 计数：窗口数／行数／字符数／媒体数，全部不含正文。"""

    def test_scan_reports_counts_and_cursor_without_content(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                report = source.scan()
                self.assertEqual(report["windows"], 2)
                self.assertEqual(report["rows"], 4)
                self.assertEqual(report["media_refs"], 2)
                self.assertEqual(report["by_adapter"], {"milky": 2, "onebotv11": 1, "onebotv12": 1})
                self.assertEqual(report["by_role"], {"human": 2, "bot": 2})
                self.assertEqual(report["first_window_row_id"], 10)
                self.assertEqual(report["last_window_row_id"], 16)
                self.assertGreater(report["chars"], 0)
                self.assertNotIn("正文", str(sorted(report)))
            finally:
                source.close()

    def test_scan_from_a_cursor_only_covers_the_remaining_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            source = make_source(path, max_rows=2, max_chars=DEFAULT_WINDOW_CHARS)
            try:
                report = source.scan(since_row_id=11)
                self.assertEqual(report["rows"], 2)
                self.assertEqual(report["windows"], 1)
                self.assertEqual(report["first_window_row_id"], 15)
            finally:
                source.close()


class SourceCatalogTests(unittest.TestCase):
    """来源目录必须能验证窗内每个 m:id，并隔离跨 scope 引用。"""

    def test_catalog_accepts_window_ids_and_isolates_foreign_scopes(self) -> None:
        from nonebot_plugin_harness_acp.memory.acp_sources import source_catalog

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.db"
            build_ledger(path)
            reader = QqHistoryReader(path)
            source = QqHistorySource(reader, owner=OWNER)
            try:
                window = asyncio.run(
                    source.fetch(session_key=source.session_id, after_id=0, limit=64)
                ).items[0].content
                refs = [part for part in ("m:10", "m:11", "m:15", "m:16") if part in window]
                catalog = source_catalog(
                    reader,
                    [*refs, "m:12", "m:13", "m:14", "m:999"],
                    source.logical_scope,
                )
                self.assertEqual(sorted(catalog), sorted(refs))
                for ref in refs:
                    self.assertEqual(catalog[ref].scope, source.logical_scope)
            finally:
                source.close()


if __name__ == "__main__":
    unittest.main()
