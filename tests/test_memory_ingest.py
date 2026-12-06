"""摘要回采：幂等入库、游标、结构过滤与重启恢复（C 段）。

直接使用记忆模块，只碰 SQLite 权威库与注入的摘要来源；不打开 Qdrant、
不加载嵌入模型。
"""

from __future__ import annotations

import asyncio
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
    SummaryPage,
    SummaryPageItem,
    filter_dry_run,
    structural_filter,
)
from nonebot_plugin_harness_acp.memory.models import JobKind, JobStatus  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

SCOPE = "qqtpc:group:1001"
SESSION = "acp-sess-1"


class FakeSource:
    """按 after_id 分页的假摘要来源，记录每次请求。"""

    def __init__(self, items, *, has_more_after: int | None = None) -> None:
        self.items = list(items)
        self.requests: list[tuple[int, int]] = []
        self.fail_with: BaseException | None = None

    async def fetch(self, *, session_key: str, after_id: int, limit: int) -> SummaryPage:
        self.requests.append((after_id, limit))
        if self.fail_with is not None:
            raise self.fail_with
        rows = [item for item in self.items if item.row_id > after_id]
        page = rows[:limit]
        has_more = len(rows) > len(page)
        next_after = page[-1].row_id if page else after_id
        return SummaryPage(
            items=tuple(page), has_more=has_more, next_after_id=next_after
        )


def item(row_id: int, content: str, *, ts: float | None = 1_700_000_000.0) -> SummaryPageItem:
    return SummaryPageItem(
        row_id=row_id, session_id=SESSION, content=content, timestamp=ts,
        content_sha256=None,
    )


class IngestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MemoryStore(self.root / "facts.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_invalid_page_does_not_store_valid_prefix_or_advance_cursor(self):
        class BadPage:
            async def fetch(self, **kwargs):
                return SummaryPage((item(1, 'first'), item(2, 'tampered',)), True, 99)

        with self.assertRaises(IngestError):
            asyncio.run(self.ingestor(BadPage()).pull())
        self.assertIsNone(self.store.get_cursor(SESSION))

    def test_existing_cursor_cannot_be_used_by_another_scope(self):
        source = FakeSource([item(1, 'first')])
        asyncio.run(self.ingestor(source).pull())
        other = MemoryIngestor(self.store, session_id=SESSION, logical_scope='qqtpc:group:other', source=source)
        with self.assertRaises(IngestError):
            asyncio.run(other.pull())
        self.assertEqual(source.requests, [(0, 20)])

    def ingestor(self, source, **kwargs) -> MemoryIngestor:
        return MemoryIngestor(
            self.store,
            session_id=SESSION,
            logical_scope=SCOPE,
            source=source,
            **kwargs,
        )


class IdempotencyTests(IngestCase):
    def test_duplicate_summary_notification_is_idempotent(self) -> None:
        """同一摘要重复通知：只入库一次、只建一个抽取任务、游标不倒退。"""
        source = FakeSource([item(7, "阿明说他喜欢冰美式，每天一杯。")])
        ingestor = self.ingestor(source)

        first = asyncio.run(ingestor.pull())
        # 重复通知/补偿重放：从上一行之前重抓同一段，权威库必须仍按唯一键收敛。
        second = asyncio.run(ingestor.pull(since_row_id=6))

        self.assertEqual(first.created, 1)
        self.assertEqual(first.job_created, 1)
        self.assertEqual(second.created, 0)
        self.assertEqual(second.duplicates, 1)
        self.assertEqual(second.job_created, 0)
        self.assertEqual(self.store.list_jobs(kind=JobKind.EXTRACT).__len__(), 1)
        summary = self.store.get_summary(SESSION, 7)
        self.assertIsNotNone(summary)
        cursor = self.store.get_cursor(SESSION)
        self.assertEqual(cursor.last_row_id, 7)
        self.assertEqual(cursor.logical_scope, SCOPE)
        self.assertEqual(len(self.store.list_summaries(SESSION).items), 1)

    def test_rewritten_summary_replaces_text_and_requeues_extraction(self) -> None:
        """同来源正文被重写：替换正文、重新登记抽取任务；再交付同文不再建任务。"""
        source = FakeSource([item(7, "第一版摘要：阿明喝美式。")])
        ingestor = self.ingestor(source)
        asyncio.run(ingestor.pull())

        source.items = [item(7, "第二版摘要：阿明改喝拿铁。")]
        rewritten = asyncio.run(ingestor.pull(since_row_id=6))
        self.assertEqual(rewritten.rewritten, 1)
        self.assertEqual(rewritten.job_created, 1)
        summary = self.store.get_summary(SESSION, 7)
        self.assertIn("拿铁", summary.content)
        self.assertEqual(len(self.store.list_jobs(kind=JobKind.EXTRACT)), 2)

        replay = asyncio.run(ingestor.pull(since_row_id=6))
        self.assertEqual(replay.duplicates, 1)
        self.assertEqual(replay.job_created, 0)
        self.assertEqual(len(self.store.list_jobs(kind=JobKind.EXTRACT)), 2)

    def test_catch_up_paginates_in_bounded_pages(self) -> None:
        """追上历史：按页有界推进，停在真实交付的最后一行。"""
        source = FakeSource([item(i, f"第 {i} 段摘要：群活动记录。") for i in range(1, 6)])
        ingestor = self.ingestor(source, page_limit=2)
        report = asyncio.run(ingestor.pull())
        self.assertEqual(report.pages, 3)
        self.assertEqual(report.pulled, 5)
        self.assertEqual(report.after_id, 5)
        self.assertEqual([after for after, _ in source.requests], [0, 2, 4])
        self.assertEqual(self.store.get_cursor(SESSION).last_row_id, 5)

    def test_source_failure_keeps_cursor_and_reports_error_code(self) -> None:
        """来源失败：游标不前进、零入库，只留错误码。"""
        source = FakeSource([item(7, "阿明喜欢冰美式。")])
        source.fail_with = RuntimeError("gateway down")
        report = asyncio.run(self.ingestor(source).pull())
        self.assertEqual(report.pulled, 0)
        self.assertEqual(report.errors, ("source_failed:RuntimeError",))
        self.assertIsNone(self.store.get_cursor(SESSION))
        self.assertEqual(self.store.list_summaries(SESSION).items, ())

    def test_restart_recovers_pending_task_without_reingesting(self) -> None:
        """重启恢复：running 任务回到 pending，游标不重放，恢复入口补齐缺失任务。"""
        source = FakeSource([item(7, "阿明喜欢冰美式。")])
        asyncio.run(self.ingestor(source).pull())
        claimed = self.store.claim_jobs(limit=1)
        self.assertEqual(len(claimed), 1)
        self.assertEqual(claimed[0].status, JobStatus.RUNNING)

        # 进程崩溃：同一数据库重新打开（构造即把 running 恢复成 pending）。
        db_path = self.store.path
        self.store.close()
        self.store = MemoryStore(db_path)
        jobs = self.store.list_jobs(kind=JobKind.EXTRACT)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].status, JobStatus.PENDING)
        self.assertEqual(jobs[0].attempts, 1)

        restarted = self.ingestor(FakeSource([item(7, "阿明喜欢冰美式。")]))
        self.assertEqual(restarted.recover(), 0)  # 任务已在，不重复登记
        report = asyncio.run(restarted.pull())
        self.assertEqual(report.pulled, 0)
        self.assertEqual(self.store.get_cursor(SESSION).last_row_id, 7)

    def test_recover_requeues_a_dead_extraction_task(self) -> None:
        """任务耗尽重试变 dead：恢复入口按摘要重新登记（稳定事件键，幂等）。"""
        source = FakeSource([item(9, "小圆决定周五去杭州。")])
        asyncio.run(self.ingestor(source).pull())
        now = 1000.0
        job = self.store.claim_jobs(limit=1, now=now)[0]
        for _ in range(6):
            job = self.store.fail_job(job.job_id, error_code="extract_failed", now=now)
            if job.status is JobStatus.DEAD:
                break
            now += 400.0  # 越过指数退避窗口
            job = self.store.claim_jobs(limit=1, now=now)[0]
        self.assertEqual(job.status, JobStatus.DEAD)

        restarted = self.ingestor(source)
        self.assertEqual(restarted.recover(), 1)
        live = [
            item
            for item in self.store.list_jobs(kind=JobKind.EXTRACT)
            if item.status is JobStatus.PENDING
        ]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0].target_id, f"{SESSION}#9")
        # 再恢复一次不会重复登记（事件键稳定）。
        self.assertEqual(restarted.recover(), 0)


class FilterTests(unittest.TestCase):
    def test_filter_removes_wrappers_but_keeps_real_content(self) -> None:
        """结构过滤只删协议包装/工具日志，真实聊天结论逐字保留。"""
        content = (
            "<系统通知区域起始>\n"
            "后台任务完成于 12:00\n"
            "<系统通知区域结束>\n"
            "[tool] read_file ok\n"
            "阿明说他喜欢冰美式，每天一杯。\n"
            "好的。\n"
            "小圆决定周五去杭州出差，住两晚。\n"
            "好的。\n"
        )
        result = structural_filter(content)
        self.assertIn("阿明说他喜欢冰美式，每天一杯。", result.text)
        self.assertIn("小圆决定周五去杭州出差，住两晚。", result.text)
        self.assertNotIn("后台任务完成于 12:00", result.text)
        self.assertNotIn("<系统通知区域", result.text)
        self.assertNotIn("[tool]", result.text)
        self.assertEqual(result.removed_lines, 6)

    def test_filter_keeps_content_lines_that_look_like_filler(self) -> None:
        """过滤误伤反例：正文里出现“好的”“收到”不能整行删掉。"""
        content = "好的，我明天把报价单发你。\n收到，那周四见。\n"
        result = structural_filter(content)
        self.assertIn("好的，我明天把报价单发你。", result.text)
        self.assertIn("收到，那周四见。", result.text)
        self.assertEqual(result.removed_lines, 0)

    def test_dry_run_reports_without_side_effects(self) -> None:
        """dry-run 只出报告，不改动任何状态。"""
        report = filter_dry_run("<系统通知区域起始>\nx\n<系统通知区域结束>\n结论：换到 3 号会议室。\n")
        self.assertEqual(report["removed_lines"], 3)
        self.assertEqual(report["original_chars"], len("<系统通知区域起始>\nx\n<系统通知区域结束>\n结论：换到 3 号会议室。\n"))
        self.assertIn("kept_chars", report)
        self.assertNotIn("x\n", report["text"] if "text" in report else "")


if __name__ == "__main__":
    unittest.main()
