"""长期记忆权威库（SQLite＋FTS5）的行为契约。

只用临时目录里的真实 SQLite 验证：幂等、状态、来源、scope 隔离、有效期、
修订、撤下／删除、任务唯一键与重启恢复、游标分页和 trigram 中文检索。
不触碰 qdrant／嵌入模型，也绝不把正文写进日志。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tests import _bootstrap  # noqa: F401

from nonebot import logger
from nonebot_plugin_harness_acp.memory import (
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    JobKind,
    JobStatus,
    MemoryStore,
    MemoryStoreError,
    SummaryStatus,
    normalize_text,
    sha256_raw_text,
)

SCOPE_A = "qqtpc:group:1001"
SCOPE_B = "qqtpc:group:2002"


def source(
    message_id: str = "m:1",
    *,
    scope: str = SCOPE_A,
    session_id: str = "sess-1",
    quoted_text: str = "原话片段",
    speaker_id: str | None = "u:7",
    source_ts: float = 1_700_000_000.0,
) -> FactSource:
    return FactSource(
        message_id=message_id,
        session_id=session_id,
        scope=scope,
        source_ts=source_ts,
        quoted_text=quoted_text,
        speaker_id=speaker_id,
    )


def draft(
    text: str,
    *,
    scope: str = SCOPE_A,
    subject_id: str | None = "u:7",
    kind: str = FactKind.PERSON,
    sources: tuple[FactSource, ...] | None = None,
    valid_from: Any = None,
    valid_to: Any = None,
) -> FactDraft:
    return FactDraft(
        scope=scope,
        kind=kind,
        text=text,
        subject_id=subject_id,
        confidence=0.8,
        sources=(source(scope=scope),) if sources is None else sources,
        valid_from=valid_from,
        valid_to=valid_to,
    )


class MemoryStoreTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "long_term" / "facts.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def active_fact(self, text: str, **kwargs):
        result = self.store.add_fact(draft(text, **kwargs))
        self.assertEqual(result.fact.status, FactStatus.ACTIVE, result.fact.status_reason)
        self.store.mark_indexed(result.fact.fact_id)
        return result.fact


class SummaryIngestTests(MemoryStoreTestBase):
    def test_future_schema_is_refused_without_schema_or_job_mutation(self):
        path = self.db_path.with_name('future.db')
        with sqlite3.connect(path) as conn:
            conn.executescript("CREATE TABLE schema_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                               "INSERT INTO schema_meta VALUES ('schema_version','999');")
        conn.close()
        before = path.read_bytes()
        with self.assertRaisesRegex(MemoryStoreError, 'schema_version.*999'):
            MemoryStore(path)
        self.assertEqual(path.read_bytes(), before)

    def test_summary_ingest_is_idempotent_per_row(self) -> None:
        first = self.store.record_summary(
            "sess-1", 7, logical_scope=SCOPE_A, content="第三轮：主人说周末要搬家"
        )
        self.assertTrue(first.created)
        self.assertTrue(first.job_created)
        self.assertFalse(first.rewritten)
        self.assertEqual(first.summary.extract_status, SummaryStatus.PENDING)
        self.assertEqual(first.job.kind, JobKind.EXTRACT)
        self.assertEqual(
            first.summary.content_sha256,
            sha256_raw_text("第三轮：主人说周末要搬家"),
            "摘要哈希必须与 A 出口一致：按交出去的原文哈希，不折叠空白",
        )
        self.assertEqual(first.job.target_id, "sess-1#7")

        second = self.store.record_summary(
            "sess-1", 7, logical_scope=SCOPE_A, content="第三轮：主人说周末要搬家"
        )
        self.assertFalse(second.created)
        self.assertFalse(second.job_created)
        self.assertEqual(second.summary.summary_row_id, 7)

        summaries = self.store.list_summaries("sess-1")
        self.assertEqual([item.summary_row_id for item in summaries.items], [7])
        self.assertEqual(self.store.job_counts().get(JobStatus.PENDING, 0), 1)
        cursor = self.store.get_cursor("sess-1")
        self.assertIsNotNone(cursor)
        self.assertEqual(cursor.last_row_id, 7)
        self.assertEqual(cursor.logical_scope, SCOPE_A)

    def test_duplicate_notification_does_not_reset_job_progress(self) -> None:
        first = self.store.record_summary("sess-1", 3, logical_scope=SCOPE_A, content="内容甲")
        claimed = self.store.claim_jobs(limit=5)
        self.assertEqual([job.job_id for job in claimed], [first.job.job_id])
        self.assertEqual(claimed[0].status, JobStatus.RUNNING)
        self.assertEqual(claimed[0].attempts, 1)

        again = self.store.record_summary("sess-1", 3, logical_scope=SCOPE_A, content="内容甲")
        self.assertFalse(again.job_created)
        job = self.store.get_job(first.job.job_id)
        self.assertEqual(job.status, JobStatus.RUNNING)
        self.assertEqual(job.attempts, 1)

    def test_rewritten_summary_requeues_extraction(self) -> None:
        self.store.record_summary("sess-1", 4, logical_scope=SCOPE_A, content="旧正文")
        self.store.mark_summary("sess-1", 4, SummaryStatus.DONE)

        rewritten = self.store.record_summary(
            "sess-1", 4, logical_scope=SCOPE_A, content="后来重写了同一行"
        )
        self.assertFalse(rewritten.created)
        self.assertTrue(rewritten.rewritten)
        self.assertTrue(rewritten.job_created)
        self.assertEqual(rewritten.summary.extract_status, SummaryStatus.PENDING)
        self.assertEqual(rewritten.summary.content_sha256, sha256_raw_text("后来重写了同一行"))
        self.assertEqual(
            self.store.job_counts().get(JobStatus.PENDING, 0),
            2,
            "重写后应有新的抽取任务，且完成状态不得被静默复用",
        )

    def test_cursor_pagination_is_monotonic(self) -> None:
        for row_id in (3, 9, 12, 20, 21):
            self.store.record_summary(
                "sess-1", row_id, logical_scope=SCOPE_A, content=f"第 {row_id} 行"
            )

        page = self.store.list_summaries("sess-1", limit=2)
        self.assertEqual([item.summary_row_id for item in page.items], [3, 9])
        self.assertTrue(page.has_more)
        self.assertEqual(page.next_row_id, 9)

        page = self.store.list_summaries("sess-1", after_row_id=page.next_row_id, limit=2)
        self.assertEqual([item.summary_row_id for item in page.items], [12, 20])
        self.assertTrue(page.has_more)

        page = self.store.list_summaries("sess-1", after_row_id=page.next_row_id, limit=2)
        self.assertEqual([item.summary_row_id for item in page.items], [21])
        self.assertFalse(page.has_more)
        self.assertEqual(page.next_row_id, 21)

        cursor = self.store.advance_cursor("sess-1", logical_scope=SCOPE_A, last_row_id=5)
        self.assertEqual(cursor.last_row_id, 21, "游标只前进，不因重启或乱序回退")

    def test_summary_target_roundtrip(self) -> None:
        self.store.record_summary("sess-1", 11, logical_scope=SCOPE_A, content="目标解析")
        found = self.store.get_summary_by_target("sess-1#11")
        self.assertIsNotNone(found)
        self.assertEqual(found.summary_row_id, 11)
        self.assertIsNone(self.store.get_summary_by_target("sess-1#999"))


class FactStatusTests(MemoryStoreTestBase):
    def test_fact_without_sources_stays_quarantined(self) -> None:
        result = self.store.add_fact(draft("主人讨厌香菜", sources=()))
        self.assertEqual(result.fact.status, FactStatus.QUARANTINED)
        self.assertIn("no_sources", result.fact.status_reason or "")
        self.store.mark_indexed(result.fact.fact_id)

        self.assertEqual(self.store.search("香菜", scope=SCOPE_A), [])
        with self.assertRaises(MemoryStoreError):
            self.store.activate_fact(result.fact.fact_id)

    def test_cross_scope_source_quarantines_fact(self) -> None:
        bad = source("m:9", scope=SCOPE_B)
        result = self.store.add_fact(draft("主人在这条消息里说要退群", sources=(bad,)))
        self.assertEqual(result.fact.status, FactStatus.QUARANTINED)
        self.assertIn("scope_mismatch", result.fact.status_reason or "")
        self.assertEqual(self.store.search("退群", scope=SCOPE_A), [])

    def test_single_and_multiple_sources(self) -> None:
        single = self.store.add_fact(draft("主人上周买了新键盘", sources=(source("m:11"),)))
        self.assertEqual(single.fact.status, FactStatus.ACTIVE)
        self.assertEqual([item.message_id for item in self.store.sources_for(single.fact.fact_id)], ["m:11"])

        multi = self.store.add_fact(
            draft(
                "主人养了一只叫团子的橘猫",
                sources=(source("m:21"), source("m:22", quoted_text="团子又胖了")),
            )
        )
        sources = self.store.sources_for(multi.fact.fact_id)
        self.assertEqual([item.message_id for item in sources], ["m:21", "m:22"])
        self.assertEqual(sources[1].quoted_text, "团子又胖了")

    def test_duplicate_source_ids_are_collapsed(self) -> None:
        result = self.store.add_fact(
            draft("主人爱喝无糖乌龙", sources=(source("m:31"), source("m:31")))
        )
        self.assertEqual(len(self.store.sources_for(result.fact.fact_id)), 1)

    def test_quarantined_can_be_activated_after_sources_arrive(self) -> None:
        pending = self.store.add_fact(draft("主人换了新工作", sources=()))
        self.assertEqual(pending.fact.status, FactStatus.QUARANTINED)

        fixed = self.store.add_fact(
            draft("主人换了新工作", sources=(source("m:41"),))
        )
        self.assertTrue(fixed.created, "隔离记录不能吞掉后续来源齐全的同文事实")
        self.assertEqual(fixed.fact.status, FactStatus.ACTIVE)

    def test_retract_keeps_history_but_exits_recall(self) -> None:
        fact = self.active_fact("主人说过想学吉他")
        self.assertEqual(len(self.store.search("吉他", scope=SCOPE_A)), 1)

        retracted = self.store.retract_fact(fact.fact_id, reason="本人否认")
        self.assertEqual(retracted.status, FactStatus.RETRACTED)
        self.assertEqual(retracted.status_reason, "本人否认")
        self.assertEqual(self.store.get_fact(fact.fact_id).status, FactStatus.RETRACTED)
        self.assertEqual(self.store.search("吉他", scope=SCOPE_A), [])
        self.assertTrue(self.store.sources_for(fact.fact_id))

        jobs = self.store.list_jobs(kind=JobKind.DELETE)
        self.assertEqual([job.target_id for job in jobs], [fact.fact_id])

    def test_delete_removes_authority_sources_and_index_row(self) -> None:
        fact = self.active_fact("主人明天请假一天")
        self.assertEqual(len(self.store.search("请假", scope=SCOPE_A)), 1)

        self.assertTrue(self.store.delete_fact(fact.fact_id))
        self.assertIsNone(self.store.get_fact(fact.fact_id))
        self.assertEqual(self.store.sources_for(fact.fact_id), [])
        self.assertEqual(self.store.search("请假", scope=SCOPE_A), [])
        self.assertFalse(self.store.delete_fact(fact.fact_id))
        self.assertEqual(
            [job.target_id for job in self.store.list_jobs(kind=JobKind.DELETE)],
            [fact.fact_id],
        )

    def test_exact_duplicate_merges_new_sources(self) -> None:
        first = self.store.add_fact(draft("主人对花生过敏", sources=(source("m:51"),)))
        again = self.store.add_fact(draft("主人对花生过敏", sources=(source("m:52"),)))
        self.assertFalse(again.created)
        self.assertEqual(again.fact.fact_id, first.fact.fact_id)
        self.assertEqual(
            [item.message_id for item in self.store.sources_for(first.fact.fact_id)],
            ["m:51", "m:52"],
        )


class RecallFilterTests(MemoryStoreTestBase):
    def test_scope_isolation(self) -> None:
        self.active_fact("主人喜欢冰美式", scope=SCOPE_A)
        self.active_fact("主人喜欢冰美式", scope=SCOPE_B)

        hits_a = self.store.search("冰美式", scope=SCOPE_A)
        self.assertEqual([hit.scope for hit in hits_a], [SCOPE_A])
        hits_b = self.store.search("冰美式", scope=SCOPE_B)
        self.assertEqual([hit.scope for hit in hits_b], [SCOPE_B])
        self.assertEqual(self.store.search("冰美式", scope="qqtpc:group:9999"), [])

    def test_subject_filter_keeps_group_level_facts_separate(self) -> None:
        self.active_fact("主人喜欢下雨天", subject_id="u:7")
        self.active_fact("群主喜欢下雨天", subject_id="u:8")
        self.active_fact("群里讨论过下雨天的通勤", subject_id=None, kind=FactKind.GROUP_EVENT)

        mine = self.store.search("下雨天", scope=SCOPE_A, subject_id="u:7")
        self.assertEqual({hit.subject_id for hit in mine}, {"u:7"})
        everyone = self.store.search("下雨天", scope=SCOPE_A)
        self.assertEqual(len(everyone), 3)

    def test_validity_window(self) -> None:
        now = 1_800_000_000.0
        self.active_fact("主人这周在杭州出差", valid_to=now - 60)
        self.active_fact("主人下周去成都", valid_from=now + 60)
        self.active_fact("主人今天在公司", valid_from=now - 60, valid_to=now + 60)

        hits = self.store.search("主人", scope=SCOPE_A, now=now, limit=10)
        self.assertEqual([hit.text for hit in hits], ["主人今天在公司"])

    def test_unindexed_fact_is_not_recalled(self) -> None:
        result = self.store.add_fact(draft("主人刚换了头像"))
        self.assertEqual(result.fact.status, FactStatus.ACTIVE)
        self.assertEqual(self.store.search("头像", scope=SCOPE_A), [])

        self.store.mark_indexed(result.fact.fact_id, embedding_fingerprint="fp-1")
        hits = self.store.search("头像", scope=SCOPE_A)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].embedding_fingerprint, "fp-1")
        self.assertIsNotNone(hits[0].indexed_at)

    def test_correction_creates_revision_and_immediately_drops_old(self) -> None:
        old = self.active_fact("主人最喜欢的饮料是冰美式")
        self.assertEqual(old.revision, 1)

        revised = self.store.revise_fact(
            old.fact_id,
            text="主人戒掉了咖啡因饮品",
            sources=(source("m:61", quoted_text="我已经不喝咖啡了"),),
        )
        self.assertFalse(revised.created)
        new = revised.fact
        self.assertEqual(new.revision, 2)
        self.assertEqual(new.replaces_fact_id, old.fact_id)
        self.assertEqual(self.store.get_fact(old.fact_id).superseded_by, new.fact_id)

        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [], "旧 revision 立即退出召回")
        self.assertEqual(self.store.search("咖啡因", scope=SCOPE_A), [], "新 revision 未索引时宁可空缺")

        self.store.mark_indexed(new.fact_id)
        self.assertEqual([hit.fact_id for hit in self.store.search("咖啡因", scope=SCOPE_A)], [new.fact_id])
        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [])

    def test_retracted_fact_cannot_be_revised(self) -> None:
        fact = self.active_fact("主人提过要养狗")
        self.store.retract_fact(fact.fact_id)
        with self.assertRaises(MemoryStoreError):
            self.store.revise_fact(fact.fact_id, text="主人要养猫")

    def test_fts_trigram_matches_two_char_and_longer_chinese(self) -> None:
        self.active_fact("主人最近焦虑得睡不着，凌晨三点还在改代码")
        self.active_fact("今天群里讨论了新番更新")

        self.assertEqual(len(self.store.search("焦虑", scope=SCOPE_A)), 1, "中文二字词必须可查")
        self.assertEqual(len(self.store.search("睡不着", scope=SCOPE_A)), 1, "更长子串必须可查")
        self.assertEqual(len(self.store.search("改代码", scope=SCOPE_A)), 1)
        self.assertEqual(len(self.store.search("新番", scope=SCOPE_A)), 1)
        self.assertEqual(self.store.search("完全不存在的词", scope=SCOPE_A), [])
        self.assertEqual(self.store.search("100%", scope=SCOPE_A), [])

    def test_search_respects_limit(self) -> None:
        for index in range(5):
            self.active_fact(f"主人的第 {index} 条测试事实")
        hits = self.store.search("测试事实", scope=SCOPE_A, limit=2)
        self.assertEqual(len(hits), 2)

    def test_stats_and_integrity(self) -> None:
        self.active_fact("主人爱看纪录片")
        self.store.add_fact(draft("主人怕高", sources=()))
        self.store.record_summary("sess-1", 1, logical_scope=SCOPE_A, content="摘要")

        stats = self.store.stats()
        self.assertEqual(stats.active, 1)
        self.assertEqual(stats.quarantined, 1)
        self.assertEqual(stats.retracted, 0)
        self.assertEqual(stats.indexed, 1)
        # active 事实新建时在同一事务登记 1 个 EMBED，加 1 个摘要抽取任务。
        # 隔离事实不会发嵌入任务（它本来就不该进召回）。
        self.assertEqual(stats.pending_jobs, 2)
        self.assertEqual(
            sorted(job.kind.value for job in self.store.list_jobs()),
            ["embed", "extract"],
        )
        self.assertEqual(stats.summaries, 1)
        self.assertEqual(stats.cursors, 1)
        self.assertTrue(self.store.integrity_check())


class CandidateEligibilityTests(MemoryStoreTestBase):
    """FTS 候选必须在截断之前完成 scope／人物／召回资格约束（复审第 2 轮 #1）。"""

    QUERY_LONG = "花生过敏"
    QUERY_SHORT = "花生 过敏"

    def seed_target(self, text: str):
        return self.active_fact(text)

    def crowd(self, text: str, *, scope: str, subject_id: str, mid_base: int) -> None:
        for index in range(30):
            self.active_fact(
                text.format(index=index),
                scope=scope,
                subject_id=subject_id,
                sources=(source(f"m:{mid_base + index}", scope=scope),),
            )

    def ids(self, query: str, **kwargs) -> list[str]:
        return [hit.fact_id for hit in self.store.search(query, limit=5, **kwargs)]

    def assert_target_survives(
        self,
        *,
        query: str,
        target_text: str,
        crowd_text: str,
        scope: str,
        subject_id: str,
    ) -> None:
        target = self.seed_target(target_text)
        self.assertEqual(self.ids(query, scope=SCOPE_A, subject_id="u:7"), [target.fact_id])
        self.crowd(crowd_text, scope=scope, subject_id=subject_id, mid_base=40)
        self.assertEqual(
            len(self.ids(query, scope=scope, subject_id=subject_id)),
            5,
            "干扰事实在自己的范围内必须照常返回",
        )
        self.assertEqual(
            self.ids(query, scope=SCOPE_A, subject_id="u:7"),
            [target.fact_id],
            "其他范围/人物的高排名候选不得挤掉本域目标",
        )

    # MATCH+bm25 分支：更短的正文排名更高，30 条足以挤占 max(limit*4,16) 的候选池。
    def test_three_char_match_branch_keeps_target_across_scopes(self) -> None:
        self.assert_target_survives(
            query=self.QUERY_LONG,
            target_text="今天的聚会提醒是：小七花生过敏，请单独准备不含坚果的餐食。",
            crowd_text=f"{self.QUERY_LONG}{{index:02d}}",
            scope=SCOPE_B,
            subject_id="u:7",
        )

    def test_three_char_match_branch_keeps_target_across_subjects(self) -> None:
        self.assert_target_survives(
            query=self.QUERY_LONG,
            target_text="今天的聚会提醒是：小七花生过敏，请单独准备不含坚果的餐食。",
            crowd_text=f"{self.QUERY_LONG}{{index:02d}}",
            scope=SCOPE_A,
            subject_id="u:8",
        )

    # 二字词回退分支：词面命中比例决定排序，干扰事实命中两个词（1.0）必然挤掉只命中一个词的目标。
    def test_two_char_like_branch_keeps_target_across_scopes(self) -> None:
        self.assert_target_survives(
            query=self.QUERY_SHORT,
            target_text="今天的聚会提醒是：小七对坚果过敏，请单独准备不含坚果的餐食。",
            crowd_text="花生过敏{index:02d}",
            scope=SCOPE_B,
            subject_id="u:7",
        )

    def test_two_char_like_branch_keeps_target_across_subjects(self) -> None:
        self.assert_target_survives(
            query=self.QUERY_SHORT,
            target_text="今天的聚会提醒是：小七对坚果过敏，请单独准备不含坚果的餐食。",
            crowd_text="花生过敏{index:02d}",
            scope=SCOPE_A,
            subject_id="u:8",
        )

    def test_two_char_like_branch_treats_sql_wildcards_as_literal(self) -> None:
        """回退分支用 LIKE：查询里的 % 和 _ 必须按字面匹配，不能当通配符。"""
        self.active_fact("主人说进度只有 50 别催")
        self.assertEqual(self.store.search("5%", scope=SCOPE_A), [], "百分号不得当通配符")
        self.assertEqual(self.store.search("5_", scope=SCOPE_A), [], "下划线不得当通配符")

        self.active_fact("主人说进度只有 5% 别催")
        self.assertEqual(len(self.store.search("5%", scope=SCOPE_A)), 1)


class WriteJobTests(MemoryStoreTestBase):
    def test_enqueue_is_unique_per_event_key(self) -> None:
        first = self.store.enqueue_job(JobKind.EMBED, "fact-1")
        self.assertTrue(first.created)
        self.assertEqual(first.job.event_key, "embed:fact-1")

        second = self.store.enqueue_job(JobKind.EMBED, "fact-1")
        self.assertFalse(second.created)
        self.assertEqual(second.job.job_id, first.job.job_id)

        explicit = self.store.enqueue_job(
            JobKind.EMBED, "fact-1", event_key="embed:fact-1:fp-2"
        )
        self.assertTrue(explicit.created)
        self.assertNotEqual(explicit.job.job_id, first.job.job_id)

    def test_claim_complete_and_retry_backoff(self) -> None:
        enqueued = self.store.enqueue_job(JobKind.EXTRACT, "sess-1#1")
        jobs = self.store.claim_jobs(limit=5, now=1_000.0)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].attempts, 1)
        self.assertEqual(self.store.claim_jobs(limit=5, now=1_000.0), [])

        failed = self.store.fail_job(jobs[0].job_id, error_code="E_TIMEOUT", now=1_000.0)
        self.assertEqual(failed.status, JobStatus.PENDING)
        self.assertEqual(failed.last_error_code, "E_TIMEOUT")
        self.assertGreater(failed.next_attempt_at, 1_000.0)

        self.store.complete_job(enqueued.job.job_id)
        self.assertEqual(self.store.get_job(enqueued.job.job_id).status, JobStatus.DONE)

    def test_job_dies_after_max_attempts(self) -> None:
        job = self.store.enqueue_job(JobKind.EXTRACT, "sess-1#2").job
        for attempt in range(2):
            claimed = self.store.claim_jobs(limit=1, now=float(attempt))[0]
            self.store.fail_job(
                claimed.job_id, error_code="E_BAD", now=float(attempt), max_attempts=2
            )
        dead = self.store.get_job(job.job_id)
        self.assertEqual(dead.status, JobStatus.DEAD)
        self.assertEqual(dead.attempts, 2)

    def test_restart_recovers_running_jobs_and_keeps_cursor(self) -> None:
        ingested = self.store.record_summary(
            "sess-1", 5, logical_scope=SCOPE_A, content="重启前的摘要"
        )
        self.store.claim_jobs(limit=5)

        self.store.close()
        self.store = MemoryStore(self.db_path)

        recovered = self.store.get_job(ingested.job.job_id)
        self.assertEqual(recovered.status, JobStatus.PENDING)
        self.assertEqual(recovered.attempts, 1, "重启恢复不能丢掉已消耗的尝试次数")
        self.assertEqual(
            [job.job_id for job in self.store.claim_jobs(limit=5)],
            [ingested.job.job_id],
        )
        cursor = self.store.get_cursor("sess-1")
        self.assertEqual(cursor.last_row_id, 5)
        self.assertEqual(self.store.get_summary("sess-1", 5).content_sha256, ingested.summary.content_sha256)


class SummaryRewriteContractTests(MemoryStoreTestBase):
    """摘要重写按原文识别，且不得改绑同源摘要／游标归属（复审第 1 轮 #3）。"""

    def test_whitespace_only_rewrite_is_detected(self) -> None:
        first = self.store.record_summary(
            "sess-1", 8, logical_scope=SCOPE_A, content="甲\n乙", compacted_at=100.0
        )
        self.assertFalse(first.rewritten)

        rewritten = self.store.record_summary(
            "sess-1", 8, logical_scope=SCOPE_A, content="甲 乙", compacted_at=200.0
        )
        self.assertTrue(rewritten.rewritten, "A 出口按原文哈希：空白差异就是重写")
        self.assertEqual(rewritten.summary.content, "甲 乙")
        self.assertEqual(rewritten.summary.content_sha256, sha256_raw_text("甲 乙"))
        self.assertEqual(rewritten.summary.compacted_at, 200.0, "重写必须保存新的压实时间")

        stored = self.store.get_summary("sess-1", 8)
        self.assertEqual(stored.content, "甲 乙", "重写必须真正保存新正文")

    def test_rewrite_keeps_summary_and_cursor_scope(self) -> None:
        self.store.record_summary("sess-1", 9, logical_scope=SCOPE_A, content="第一版")
        rewritten = self.store.record_summary(
            "sess-1", 9, logical_scope=SCOPE_B, content="完全不同的第二版"
        )
        self.assertTrue(rewritten.rewritten)
        self.assertEqual(rewritten.summary.logical_scope, SCOPE_A, "同源摘要归属不得被改绑")

        cursor = self.store.get_cursor("sess-1")
        self.assertEqual(cursor.logical_scope, SCOPE_A, "游标归属不得被改绑")
        self.assertEqual(cursor.last_row_id, 9)

    def test_identical_notification_stays_idempotent(self) -> None:
        first = self.store.record_summary("sess-1", 10, logical_scope=SCOPE_A, content="同一正文")
        again = self.store.record_summary("sess-1", 10, logical_scope=SCOPE_A, content="同一正文")
        self.assertFalse(again.rewritten)
        self.assertFalse(again.job_created)
        self.assertEqual(again.summary.content_sha256, first.summary.content_sha256)


class AuthoritativeInputTests(MemoryStoreTestBase):
    """来源校验与有效期必须与输入顺序／表示无关（复审第 1 轮 #3）。"""

    def test_source_scope_validation_is_order_independent(self) -> None:
        same_scope = source("m:95", scope=SCOPE_A)
        cross_scope = source("m:95", scope=SCOPE_B)
        for order, sources in enumerate(((same_scope, cross_scope), (cross_scope, same_scope))):
            result = self.store.add_fact(
                draft(f"主人被拉进别的群{order}", sources=sources)
            )
            self.assertEqual(
                result.fact.status,
                FactStatus.QUARANTINED,
                "同一 m:id 含跨域来源时，结论不得随输入顺序翻转",
            )
            self.assertEqual(result.fact.status_reason, "source_scope_mismatch")

    def test_iso_validity_is_stored_as_utc_epoch(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
        result = self.store.add_fact(
            draft("主人冬天去哈尔滨出差", valid_from="2025-12-01", valid_to="2026-02-01")
        )
        fact = result.fact
        self.assertIsInstance(fact.valid_from, float, "有效期必须统一成 UTC epoch")
        self.assertIsInstance(fact.valid_to, float)
        self.assertEqual(
            fact.valid_from, datetime(2025, 12, 1, tzinfo=timezone.utc).timestamp()
        )
        self.assertEqual(
            fact.valid_to,
            datetime(2026, 2, 1, 23, 59, 59, 999999, tzinfo=timezone.utc).timestamp(),
            "只给日期的 valid_to 含当天整天",
        )

        self.store.mark_indexed(fact.fact_id)
        hits = self.store.search("哈尔滨", scope=SCOPE_A, now=now)
        self.assertEqual([hit.fact_id for hit in hits], [fact.fact_id])

    def test_expired_iso_window_is_not_returned(self) -> None:
        now = datetime(2026, 3, 1, tzinfo=timezone.utc).timestamp()
        result = self.store.add_fact(
            draft("主人去年冬天去哈尔滨出差", valid_from="2025-12-01", valid_to="2026-02-01")
        )
        self.store.mark_indexed(result.fact.fact_id)
        self.assertEqual(self.store.search("哈尔滨", scope=SCOPE_A, now=now), [])

    def test_datetime_validity_matches_iso_form(self) -> None:
        moment = datetime(2026, 5, 1, 8, 30, tzinfo=timezone.utc)
        from_iso = FactDraft(
            scope=SCOPE_A,
            kind=FactKind.PERSON,
            text="主人五一去露营",
            sources=(source("m:96"),),
            valid_from="2026-05-01T08:30:00+00:00",
        )
        from_dt = FactDraft(
            scope=SCOPE_A,
            kind=FactKind.PERSON,
            text="主人五一去露营",
            sources=(source("m:97"),),
            valid_from=moment,
        )
        self.assertEqual(from_iso.valid_from, from_dt.valid_from)
        self.assertEqual(from_iso.valid_from, moment.timestamp())


class ReplayProtectionTests(MemoryStoreTestBase):
    """旧来源重放不得恢复已纠正事实（复审第 1 轮 #2）。"""

    def test_replayed_old_source_cannot_restore_corrected_fact(self) -> None:
        old = self.active_fact("主人最喜欢的饮料是冰美式")
        revised = self.store.revise_fact(
            old.fact_id,
            text="主人戒掉了咖啡因饮品",
            sources=(source("m:91", quoted_text="我已经不喝了"),),
        )
        self.store.mark_indexed(revised.fact.fact_id)
        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [])

        replay = self.store.add_fact(
            draft("主人最喜欢的饮料是冰美式", sources=(source("m:1"),))
        )
        self.assertFalse(replay.created, "同一来源的旧事实重放不得生成新 active 事实")
        self.assertIsNotNone(replay.fact.superseded_by, "重放只能拿回已被替代的旧行")

        self.store.mark_indexed(replay.fact.fact_id)
        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [], "旧内容不得重新进入召回")

    def test_retracted_fact_replay_with_same_source_is_blocked(self) -> None:
        fact = self.active_fact("主人在戒烟")
        self.store.retract_fact(fact.fact_id, reason="本人否认")
        replay = self.store.add_fact(draft("主人在戒烟", sources=(source("m:1"),)))
        self.assertFalse(replay.created)
        self.assertEqual(self.store.get_fact(replay.fact.fact_id).status, FactStatus.RETRACTED)

    def test_new_evidence_allows_independent_restatement(self) -> None:
        old = self.active_fact("主人最喜欢的饮料是冰美式")
        self.store.revise_fact(
            old.fact_id,
            text="主人戒掉了咖啡因饮品",
            sources=(source("m:92"),),
        )
        fresh = self.store.add_fact(
            draft("主人最喜欢的饮料是冰美式", sources=(source("m:93", quoted_text="又喝上了"),))
        )
        self.assertTrue(fresh.created, "带新证据的独立事实不得被重放保护误拦")
        self.assertEqual(fresh.fact.status, FactStatus.ACTIVE)
        self.assertNotEqual(fresh.fact.fact_id, old.fact_id)


    def test_replay_guard_survives_later_restatement_and_second_correction(self) -> None:
        """另一条同正文历史项不得替原始来源洗白重放（复审第 2 轮 #2）。"""
        original = self.active_fact("主人最喜欢的饮料是冰美式")
        self.store.revise_fact(
            original.fact_id,
            text="第一次更正：主人戒掉了咖啡因饮品",
            sources=(source("m:101"),),
        )

        # 新证据 m:102 带来的独立重述是合法事实（正向对照）。
        restated = self.active_fact(
            "主人最喜欢的饮料是冰美式", sources=(source("m:102"),)
        )
        self.assertNotEqual(restated.fact_id, original.fact_id)
        self.store.revise_fact(
            restated.fact_id,
            text="第二次更正：主人其实没有喝冰美式的习惯",
            sources=(source("m:103"),),
        )
        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [])

        replay = self.store.add_fact(
            draft("主人最喜欢的饮料是冰美式", sources=(source("m:1"),))
        )
        self.assertFalse(replay.created, "原始来源 m:1 的重放不得因后续重述而放行")
        self.assertIsNotNone(
            self.store.get_fact(original.fact_id).superseded_by, "原始事实仍保持已替代"
        )

        self.store.mark_indexed(replay.fact.fact_id)
        self.assertEqual(self.store.search("冰美式", scope=SCOPE_A), [], "旧内容不得重新进入召回")


class EmbedJobRegistrationTests(MemoryStoreTestBase):
    """权威事务必须原子登记嵌入任务（复审第 1 轮 #2）。"""

    def embed_jobs(self):
        return self.store.list_jobs(kind=JobKind.EMBED)

    def test_active_fact_registers_embed_job_in_same_transaction(self) -> None:
        result = self.store.add_fact(draft("主人对花生过敏", sources=(source("m:81"),)))
        self.assertEqual(result.fact.status, FactStatus.ACTIVE)
        jobs = self.embed_jobs()
        self.assertEqual([job.target_id for job in jobs], [result.fact.fact_id])
        self.assertEqual(jobs[0].status, JobStatus.PENDING)

        # 关库重开：登记与事实同事务落盘，重启后仍可 claim。
        self.store.close()
        self.store = MemoryStore(self.db_path)
        claimed = [job for job in self.store.claim_jobs(limit=10) if job.kind is JobKind.EMBED]
        self.assertEqual([job.target_id for job in claimed], [result.fact.fact_id])

    def test_duplicate_submission_does_not_queue_a_second_embed(self) -> None:
        self.store.add_fact(draft("主人对花生过敏", sources=(source("m:82"),)))
        before = len(self.embed_jobs())
        again = self.store.add_fact(draft("主人对花生过敏", sources=(source("m:83"),)))
        self.assertFalse(again.created)
        self.assertEqual(len(self.embed_jobs()), before, "重复提交不得多排嵌入任务")

    def test_revision_registers_embed_and_retires_old_vector(self) -> None:
        old = self.store.add_fact(draft("主人喜欢冰美式", sources=(source("m:84"),))).fact
        for job in self.store.claim_jobs(limit=10):
            self.store.complete_job(job.job_id)

        revised = self.store.revise_fact(
            old.fact_id, text="主人改喝无咖啡因茶", sources=(source("m:85"),)
        ).fact
        pending = self.store.list_jobs(kind=JobKind.EMBED, status=JobStatus.PENDING)
        self.assertEqual([job.target_id for job in pending], [revised.fact_id])
        self.assertEqual(
            [job.target_id for job in self.store.list_jobs(kind=JobKind.DELETE)],
            [old.fact_id],
            "旧 revision 的派生索引必须被删除",
        )

        self.store.close()
        self.store = MemoryStore(self.db_path)
        claimed = {job.target_id for job in self.store.claim_jobs(limit=10)}
        self.assertIn(revised.fact_id, claimed, "重启后新 revision 仍可恢复嵌入")

    def test_quarantined_fact_gets_no_embed_job(self) -> None:
        self.store.add_fact(draft("主人怕高", sources=()))
        self.assertEqual(self.embed_jobs(), [])


class ModelTests(unittest.TestCase):
    def test_draft_normalizes_and_validates(self) -> None:
        normalized = draft("  主人   喜欢  \n 安静 ")
        self.assertEqual(normalized.text, "主人 喜欢 安静")
        self.assertEqual(normalize_text("  a  b "), "a b")
        with self.assertRaises(ValueError):
            FactDraft(scope=SCOPE_A, kind=FactKind.PERSON, text="   ")
        with self.assertRaises(ValueError):
            FactDraft(scope=SCOPE_A, kind="unknown_kind", text="任意")
        with self.assertRaises(ValueError):
            FactDraft(scope="", kind=FactKind.PERSON, text="任意")

    def test_status_strings_are_stable(self) -> None:
        self.assertEqual({status.value for status in FactStatus}, {"active", "quarantined", "retracted"})
        self.assertEqual(
            {kind.value for kind in FactKind},
            {"person", "preference", "group_event", "decision", "quote"},
        )


class LogHygieneTests(MemoryStoreTestBase):
    def test_bodies_never_reach_logs(self) -> None:
        secret_fact = "虚构私密事实：样本甲的存放口令是 pretend-cabinet-pin"
        secret_summary = "虚构私密摘要：样本乙的联系记号是 pretend-contact-tag"

        records: list[str] = []
        sink_id = logger.add(lambda message: records.append(str(message)), level="DEBUG")
        try:
            self.store.add_fact(draft(secret_fact, sources=()))
            self.store.record_summary("sess-1", 1, logical_scope=SCOPE_A, content=secret_summary)
            self.store.add_fact(draft("主人正在准备考试", sources=(source("m:71"),)))
            job = self.store.enqueue_job(
                JobKind.EXTRACT, "sess-1#9", payload={"text": secret_fact}
            ).job
            self.store.claim_jobs(limit=10)
            self.store.fail_job(job.job_id, error_code="E_MODEL_DOWN")
        finally:
            logger.remove(sink_id)

        joined = "\n".join(records)
        self.assertNotIn("654321", joined)
        self.assertNotIn("pretend-cabinet-pin", joined)
        self.assertNotIn("pretend-contact-tag", joined)
        self.assertTrue(
            any("quarantined" in record for record in records),
            "隔离必须留痕，但只留 ID／原因／长度",
        )


if __name__ == "__main__":
    unittest.main()
