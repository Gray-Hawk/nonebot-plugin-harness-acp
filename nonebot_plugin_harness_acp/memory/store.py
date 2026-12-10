"""SQLite 权威库：摘要、事实、来源、任务与游标，以及 FTS5(trigram) 派生索引。

设计要点：

* 摘要按 ``session_id + summary_row_id`` 幂等，正文哈希只用于识别同源重写；
* 只有 ``active``、来源完整、未过期且已索引的事实能进入检索；
* 来源缺失／跨 scope 一律隔离，绝不静默降级为 active；
* 任务用唯一事件键收敛，重启把 running 恢复成 pending 但保留尝试次数；
* 日志只记 ID、原因、长度和数量，绝不记正文。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # 权威库本身不依赖 NoneBot：测试与独立工具也要能直接用真实 SQLite
    from nonebot import logger
except Exception:  # noqa: BLE001 - 无 NoneBot 时退化为标准日志
    import logging

    logger = logging.getLogger("memory.store")

from .models import (
    REASON_NO_SOURCES,
    REASON_SOURCE_INCOMPLETE,
    REASON_SOURCE_SCOPE,
    SCHEMA_VERSION,
    AddResult,
    Cursor,
    EnqueueResult,
    Fact,
    FactDraft,
    FactKind,
    FactSource,
    FactStatus,
    Job,
    JobKind,
    JobStatus,
    MemoryStoreError,
    SearchHit,
    Stats,
    SummaryIngestResult,
    SummaryPage,
    SummaryRecord,
    SummaryStatus,
    normalize_text,
    sha256_raw_text,
)

from .query import fts_match_expression, fts_terms

__all__ = ["MemoryStore"]

DEFAULT_MAX_ATTEMPTS = 5
_RETRY_BASE_SECONDS = 0.5
_RETRY_CAP_SECONDS = 300.0

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS compaction_summaries (
        session_id TEXT NOT NULL,
        summary_row_id INTEGER NOT NULL,
        logical_scope TEXT NOT NULL,
        content TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        compacted_at REAL,  -- 来源声明时间，保留给导出；回采顺序使用 captured_at。
        captured_at REAL NOT NULL,
        extract_status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error_code TEXT,
        PRIMARY KEY (session_id, summary_row_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS facts (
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
        replaces_fact_id TEXT,  -- 保留修订的反向链；当前生效性由 superseded_by 判定。
        revision INTEGER NOT NULL DEFAULT 1,
        content_sha256 TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        indexed_at REAL,
        schema_version INTEGER NOT NULL,  -- 行的来源版本；库版本由 schema_meta 决定。
        embedding_fingerprint TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS facts_scope_dedupe
        ON facts (scope, content_sha256)
    """,
    """
    CREATE TABLE IF NOT EXISTS fact_sources (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        fact_id TEXT NOT NULL,
        message_id TEXT NOT NULL,
        session_id TEXT,
        scope TEXT NOT NULL,
        source_ts REAL,
        speaker_id TEXT,
        quoted_text TEXT,
        source_kind TEXT NOT NULL DEFAULT 'message',
        UNIQUE (fact_id, message_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS write_jobs (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT NOT NULL UNIQUE,
        event_key TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL,
        target_id TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at REAL,
        last_error_code TEXT,
        payload TEXT,  -- 预留任务元数据；执行只依赖 kind 和 target_id。
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS write_jobs_status
        ON write_jobs (status, next_attempt_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS ingestion_cursors (
        session_id TEXT PRIMARY KEY,
        logical_scope TEXT NOT NULL,
        last_row_id INTEGER NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
        fact_id UNINDEXED,
        scope UNINDEXED,
        text,
        tokenize = 'trigram'
    )
    """,
)


def _raw_value(value: Any) -> Any:
    """枚举成员取其稳定字符串值；避免 str(JobKind.EXTRACT) 变成 'JobKind.EXTRACT'。"""
    return getattr(value, "value", value)


class MemoryStore:
    """一个数据目录一个权威库。所有写操作在进程内串行，读可并发。"""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(self._path), check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        try:
            if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'").fetchone():
                row = self._conn.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()
                if row is not None and row[0] != str(SCHEMA_VERSION):
                    raise MemoryStoreError(f'incompatible schema_version {row[0]!r}; expected {SCHEMA_VERSION}')
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            with self._lock, self._conn:
                for statement in _SCHEMA:
                    self._conn.execute(statement)
                self._conn.execute(
                    "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
                self._recover_jobs()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------- plumbing
    @property
    def path(self) -> Path:
        return self._path

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise MemoryStoreError("store is closed")
        return self._conn

    def _recover_jobs(self) -> None:
        """重启后把 running 任务恢复成 pending，保留已消耗的尝试次数。"""
        conn = self._db()
        cursor = conn.execute(
            "UPDATE write_jobs SET status = ?, updated_at = ? WHERE status = ?",
            (JobStatus.PENDING.value, time.time(), JobStatus.RUNNING.value),
        )
        if cursor.rowcount:
            logger.info("memory: recovered {} running jobs", cursor.rowcount)

    def close(self) -> None:
        with self._lock:
            conn = self._conn
            self._conn = None
        if conn is not None:
            try:
                conn.commit()
            except sqlite3.Error:
                pass
            conn.close()

    def integrity_check(self) -> bool:
        with self._lock:
            row = self._db().execute("PRAGMA quick_check").fetchone()
        return bool(row) and str(row[0]).lower() == "ok"

    # ---------------------------------------------------------- summaries
    def record_summary(
        self,
        session_id: str,
        row_id: int,
        *,
        logical_scope: str,
        content: str,
        compacted_at: float | None = None,
        now: float | None = None,
    ) -> SummaryIngestResult:
        session = str(session_id or "").strip()
        if not session:
            raise ValueError("session_id is required")
        scope = str(logical_scope or "").strip()
        if not scope:
            raise ValueError("logical_scope is required")
        body = str(content or "")
        # 与摘要来源出口（如网关摘要分页接口）同一口径：对交出去的原文哈希（不折叠空白），
        # 否则“甲\n乙”改成“甲 乙”会被误判为未重写。
        digest = sha256_raw_text(body)
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            existing = self._get_summary_row(conn, session, int(row_id))
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO compaction_summaries(
                        session_id, summary_row_id, logical_scope, content, content_sha256,
                        compacted_at, captured_at, extract_status, attempts, last_error_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL)
                    """,
                    (
                        session,
                        int(row_id),
                        scope,
                        body,
                        digest,
                        None if compacted_at is None else float(compacted_at),
                        stamp,
                        SummaryStatus.PENDING.value,
                    ),
                )
                job = self._enqueue(
                    conn,
                    JobKind.EXTRACT,
                    f"{session}#{int(row_id)}",
                    event_key=f"extract:{session}#{int(row_id)}:{digest}",
                    now=stamp,
                )
                self._advance_cursor(conn, session, scope, int(row_id), stamp)
                summary = self._require_summary(conn, session, int(row_id))
                logger.info(
                    "memory: summary captured session={} row={} len={}",
                    session,
                    int(row_id),
                    len(body),
                )
                return SummaryIngestResult(
                    created=True, rewritten=False, job_created=job.created, summary=summary, job=job.job
                )

            if str(existing["content_sha256"]) == digest:
                # 同一通知重复到达：不改正文、不重置任务进度、不改归属。
                self._advance_cursor(
                    conn, session, str(existing["logical_scope"]), int(row_id), stamp
                )
                summary = self._row_to_summary(existing)
                return SummaryIngestResult(
                    created=False, rewritten=False, job_created=False, summary=summary, job=None
                )

            # 重写：正文按原文替换，压实时刻刷新；摘要与游标的 scope 归属保持不变，
            # 否则同一行摘要换了个 scope 就会把同源摘要和游标改绑到别的逻辑域。
            compacted = float(compacted_at) if compacted_at is not None else stamp
            conn.execute(
                """
                UPDATE compaction_summaries
                   SET content = ?, content_sha256 = ?, compacted_at = ?, captured_at = ?,
                       extract_status = ?, attempts = 0, last_error_code = NULL
                 WHERE session_id = ? AND summary_row_id = ?
                """,
                (
                    body,
                    digest,
                    compacted,
                    stamp,
                    SummaryStatus.PENDING.value,
                    session,
                    int(row_id),
                ),
            )
            job = self._enqueue(
                conn,
                JobKind.EXTRACT,
                f"{session}#{int(row_id)}",
                event_key=f"extract:{session}#{int(row_id)}:{digest}",
                now=stamp,
            )
            self._advance_cursor(
                conn, session, str(existing["logical_scope"]), int(row_id), stamp
            )
            summary = self._require_summary(conn, session, int(row_id))
            logger.info(
                "memory: summary rewritten session={} row={} len={}",
                session,
                int(row_id),
                len(body),
            )
            return SummaryIngestResult(
                created=False, rewritten=True, job_created=job.created, summary=summary, job=job.job
            )

    def _get_summary_row(
        self, conn: sqlite3.Connection, session_id: str, row_id: int
    ) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT * FROM compaction_summaries
             WHERE session_id = ? AND summary_row_id = ?
            """,
            (session_id, row_id),
        ).fetchone()

    def _row_to_summary(self, row: Any) -> SummaryRecord:
        return SummaryRecord(
            session_id=str(row["session_id"]),
            summary_row_id=int(row["summary_row_id"]),
            logical_scope=str(row["logical_scope"]),
            content=str(row["content"]),
            content_sha256=str(row["content_sha256"]),
            compacted_at=None if row["compacted_at"] is None else float(row["compacted_at"]),
            captured_at=float(row["captured_at"]),
            extract_status=SummaryStatus(str(row["extract_status"])),
            attempts=int(row["attempts"] or 0),
            last_error_code=row["last_error_code"],
        )

    def _require_summary(
        self, conn: sqlite3.Connection, session_id: str, row_id: int
    ) -> SummaryRecord:
        row = self._get_summary_row(conn, session_id, int(row_id))
        if row is None:
            raise MemoryStoreError("summary row vanished after write")
        return self._row_to_summary(row)

    def get_summary(self, session_id: str, row_id: int) -> SummaryRecord | None:
        with self._lock:
            row = self._get_summary_row(self._db(), str(session_id), int(row_id))
        return None if row is None else self._row_to_summary(row)

    def get_summary_by_target(self, target_id: str) -> SummaryRecord | None:
        target = str(target_id or "").strip()
        if "#" not in target:
            return None
        session, _, raw_row = target.rpartition("#")
        if not session or not raw_row.isdigit():
            return None
        return self.get_summary(session, int(raw_row))

    def list_summaries(
        self, session_id: str, *, after_row_id: int | None = None, limit: int = 50
    ) -> SummaryPage:
        size = max(1, int(limit))
        after = -1 if after_row_id is None else int(after_row_id)
        with self._lock:
            rows = self._db().execute(
                """
                SELECT * FROM compaction_summaries
                 WHERE session_id = ? AND summary_row_id > ?
                 ORDER BY summary_row_id ASC
                 LIMIT ?
                """,
                (str(session_id), after, size + 1),
            ).fetchall()
        items = tuple(self._row_to_summary(row) for row in rows[:size])
        has_more = len(rows) > size
        next_row_id = items[-1].summary_row_id if items else (None if after_row_id is None else after)
        return SummaryPage(items=items, has_more=has_more, next_row_id=next_row_id)

    def pending_summaries(self, *, limit: int = 200) -> list[SummaryRecord]:
        """未完成抽取的摘要（追加的只读查询，供回采恢复与 backfill 使用）。

        只按 ``extract_status`` 取数，不改任何状态、不重排任务；``failed`` 包含在
        内是因为失败行仍需重试或人工 backfill，是否重试由任务层决定。
        """
        size = max(1, int(limit))
        with self._lock:
            rows = self._db().execute(
                """
                SELECT * FROM compaction_summaries
                 WHERE extract_status IN (?, ?)
                 ORDER BY captured_at ASC, session_id ASC, summary_row_id ASC
                 LIMIT ?
                """,
                (SummaryStatus.PENDING.value, SummaryStatus.FAILED.value, size),
            ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def mark_summary(
        self,
        session_id: str,
        row_id: int,
        status: SummaryStatus | str,
        *,
        error_code: str | None = None,
        increment_attempts: bool = False,
        now: float | None = None,
    ) -> SummaryRecord | None:
        state = SummaryStatus(str(_raw_value(status)))
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            conn.execute(
                """
                UPDATE compaction_summaries
                   SET extract_status = ?, last_error_code = ?,
                       attempts = attempts + ?
                 WHERE session_id = ? AND summary_row_id = ?
                """,
                (
                    state.value,
                    error_code,
                    1 if increment_attempts else 0,
                    str(session_id),
                    int(row_id),
                ),
            )
            row = self._get_summary_row(conn, str(session_id), int(row_id))
        return None if row is None else self._row_to_summary(row)

    # -------------------------------------------------------------- cursors
    def _advance_cursor(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        logical_scope: str,
        row_id: int,
        stamp: float,
    ) -> None:
        conn.execute(
            """
            INSERT INTO ingestion_cursors(session_id, logical_scope, last_row_id, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                logical_scope = COALESCE(excluded.logical_scope, ingestion_cursors.logical_scope),
                last_row_id = MAX(ingestion_cursors.last_row_id, excluded.last_row_id),
                updated_at = excluded.updated_at
            """,
            (session_id, logical_scope, int(row_id), stamp),
        )

    def advance_cursor(
        self,
        session_id: str,
        *,
        logical_scope: str,
        last_row_id: int,
        now: float | None = None,
    ) -> Cursor:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            self._advance_cursor(conn, str(session_id), str(logical_scope), int(last_row_id), stamp)
        cursor = self.get_cursor(session_id)
        assert cursor is not None
        return cursor

    def get_cursor(self, session_id: str) -> Cursor | None:
        with self._lock:
            row = self._db().execute(
                "SELECT * FROM ingestion_cursors WHERE session_id = ?", (str(session_id),)
            ).fetchone()
        if row is None:
            return None
        return Cursor(
            session_id=str(row["session_id"]),
            logical_scope=str(row["logical_scope"]),
            last_row_id=int(row["last_row_id"]),
            updated_at=float(row["updated_at"]),
        )

    def max_scope_cursor(self, logical_scope: str, *, prefix: str = "nb-transcript:") -> int | None:
        """读取同一业务域跨世代已提交的最大回采游标 row_id；无记录返回 None。"""
        with self._lock:
            row = self._db().execute(
                "SELECT MAX(last_row_id) AS m FROM ingestion_cursors "
                "WHERE logical_scope = ? AND session_id LIKE ?",
                (str(logical_scope), f"{prefix}%"),
            ).fetchone()
        if row is None or row["m"] is None:
            return None
        return int(row["m"])

    # ---------------------------------------------------------------- facts
    def _row_to_fact(self, row: Any) -> Fact:
        return Fact(
            fact_id=str(row["fact_id"]),
            scope=str(row["scope"]),
            kind=FactKind(str(row["kind"])),
            text=str(row["text"]),
            subject_id=row["subject_id"],
            confidence=float(row["confidence"]),
            status=FactStatus(str(row["status"])),
            status_reason=row["status_reason"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            superseded_by=row["superseded_by"],
            replaces_fact_id=row["replaces_fact_id"],
            revision=int(row["revision"]),
            content_sha256=str(row["content_sha256"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            indexed_at=None if row["indexed_at"] is None else float(row["indexed_at"]),
            schema_version=int(row["schema_version"]),
            embedding_fingerprint=row["embedding_fingerprint"],
        )

    def _evaluate_sources(
        self, scope: str, sources: Sequence[FactSource]
    ) -> tuple[FactStatus, str | None]:
        if not sources:
            return FactStatus.QUARANTINED, REASON_NO_SOURCES
        for source in sources:
            if not source.message_id:
                return FactStatus.QUARANTINED, REASON_SOURCE_INCOMPLETE
        for source in sources:
            if source.scope != scope:
                return FactStatus.QUARANTINED, REASON_SOURCE_SCOPE
        return FactStatus.ACTIVE, None

    def _dedupe_sources(self, sources: Sequence[FactSource]) -> list[FactSource]:
        seen: set[str] = set()
        unique: list[FactSource] = []
        for source in sources:
            key = source.message_id
            if key in seen:
                continue
            seen.add(key)
            unique.append(source)
        return unique

    def _insert_sources(
        self, conn: sqlite3.Connection, fact_id: str, sources: Sequence[FactSource]
    ) -> list[str]:
        added: list[str] = []
        for source in sources:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO fact_sources(
                    fact_id, message_id, session_id, scope, source_ts, speaker_id,
                    quoted_text, source_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id,
                    source.message_id,
                    source.session_id,
                    source.scope,
                    source.source_ts,
                    source.speaker_id,
                    source.quoted_text,
                    source.source_kind,
                ),
            )
            if cursor.rowcount:
                added.append(source.message_id)
        return added

    def sources_for(self, fact_id: str) -> list[FactSource]:
        with self._lock:
            rows = self._db().execute(
                "SELECT * FROM fact_sources WHERE fact_id = ? ORDER BY seq ASC",
                (str(fact_id),),
            ).fetchall()
        return [
            FactSource(
                message_id=str(row["message_id"]),
                scope=str(row["scope"]),
                session_id=row["session_id"],
                source_ts=row["source_ts"],
                speaker_id=row["speaker_id"],
                quoted_text=row["quoted_text"],
                source_kind=str(row["source_kind"]),
            )
            for row in rows
        ]

    def _find_active_duplicate(
        self, conn: sqlite3.Connection, draft: FactDraft
    ) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT * FROM facts
             WHERE scope = ?
               AND IFNULL(subject_id, '') = ?
               AND content_sha256 = ?
               AND status = ?
               AND superseded_by IS NULL
             ORDER BY seq ASC
             LIMIT 1
            """,
            (
                draft.scope,
                draft.subject_id or "",
                draft.content_sha256,
                FactStatus.ACTIVE.value,
            ),
        ).fetchone()

    def _find_replayed_source_row(
        self,
        conn: sqlite3.Connection,
        draft: FactDraft,
        sources: Sequence[FactSource],
    ) -> sqlite3.Row | None:
        """同一来源被重投、而对应事实已失效时，返回那条旧行。

        场景：收到纠正后，上游按旧摘要重放原草案。若新草案的 m:id 全都已经挂在
        被替代／撤下的旧行上，就没有任何新证据，不得再生成新的 active 事实。
        反之，只要带来一条没见过的来源，就当作独立事实放行。

        必须检查**全部**同正文的历史行而不只是最新那一条：先纠正、再被新证据独立
        重述、再纠正之后，最新的失效行只挂着新来源，若只看它就会替原始来源的重放
        放行，把已纠正的正文复活。
        """
        rows = conn.execute(
            """
            SELECT * FROM facts
             WHERE scope = ?
               AND IFNULL(subject_id, '') = ?
               AND content_sha256 = ?
               AND (status <> ? OR superseded_by IS NOT NULL)
             ORDER BY seq ASC
            """,
            (
                draft.scope,
                draft.subject_id or "",
                draft.content_sha256,
                FactStatus.ACTIVE.value,
            ),
        ).fetchall()
        if not rows:
            return None
        incoming = {source.message_id for source in sources if source.message_id}
        if not incoming:
            return None
        for row in rows:
            known = {
                str(item[0])
                for item in conn.execute(
                    "SELECT message_id FROM fact_sources WHERE fact_id = ?",
                    (str(row["fact_id"]),),
                ).fetchall()
            }
            if incoming <= known:
                return row
        return None

    def add_fact(
        self, draft: FactDraft, *, now: float | None = None, dedupe: bool = True
    ) -> AddResult:
        if not isinstance(draft, FactDraft):
            raise ValueError("draft must be a FactDraft")
        stamp = float(now if now is not None else time.time())
        # 先校验全部来源再去重：否则同一 m:id 一个同域一个跨域时，结论会随输入顺序翻转。
        status, reason = self._evaluate_sources(draft.scope, draft.sources)
        sources = self._dedupe_sources(draft.sources)
        with self._lock, self._db() as conn:
            if dedupe and status is FactStatus.ACTIVE:
                existing = self._find_active_duplicate(conn, draft)
                if existing is not None:
                    fact_id = str(existing["fact_id"])
                    added = self._insert_sources(conn, fact_id, sources)
                    if added:
                        conn.execute(
                            "UPDATE facts SET updated_at = ? WHERE fact_id = ?", (stamp, fact_id)
                        )
                    refreshed = conn.execute(
                        "SELECT * FROM facts WHERE fact_id = ?", (fact_id,)
                    ).fetchone()
                    return AddResult(
                        created=False,
                        fact=self._row_to_fact(refreshed),
                        merged_sources=tuple(added),
                    )
                replayed = self._find_replayed_source_row(conn, draft, sources)
                if replayed is not None:
                    logger.info(
                        "memory: replayed source blocked fact_id={} reason=superseded_source_replay",
                        replayed["fact_id"],
                    )
                    return AddResult(created=False, fact=self._row_to_fact(replayed))
            fact = self._insert_fact(
                conn,
                draft,
                sources,
                status=status,
                reason=reason,
                revision=1,
                replaces_fact_id=None,
                stamp=stamp,
            )
        if reason is not None:
            logger.info(
                "memory: fact quarantined fact_id={} reason={} len={}",
                fact.fact_id,
                reason,
                len(draft.text),
            )
        return AddResult(created=True, fact=fact)

    def _insert_fact(
        self,
        conn: sqlite3.Connection,
        draft: FactDraft,
        sources: Sequence[FactSource],
        *,
        status: FactStatus,
        reason: str | None,
        revision: int,
        replaces_fact_id: str | None,
        stamp: float,
    ) -> Fact:
        fact_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO facts(
                fact_id, scope, subject_id, kind, text, confidence, status, status_reason,
                valid_from, valid_to, superseded_by, replaces_fact_id, revision,
                content_sha256, created_at, updated_at, indexed_at, schema_version,
                embedding_fingerprint
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, NULL, ?, NULL)
            """,
            (
                fact_id,
                draft.scope,
                draft.subject_id,
                draft.kind.value,
                draft.text,
                draft.confidence,
                status.value,
                reason,
                draft.valid_from,
                draft.valid_to,
                replaces_fact_id,
                int(revision),
                draft.content_sha256,
                stamp,
                stamp,
                int(draft.schema_version or SCHEMA_VERSION),
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(fact_id, scope, text) VALUES (?, ?, ?)",
            (fact_id, draft.scope, draft.text),
        )
        self._insert_sources(conn, fact_id, sources)
        if status is FactStatus.ACTIVE:
            # 权威写入与嵌入任务必须同事务提交：否则入库后崩溃就再没有任务可恢复。
            self._enqueue(
                conn, JobKind.EMBED, fact_id, event_key=f"embed:{fact_id}", now=stamp
            )
        row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (fact_id,)).fetchone()
        return self._row_to_fact(row)

    def get_fact(self, fact_id: str) -> Fact | None:
        with self._lock:
            row = self._db().execute(
                "SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)
            ).fetchone()
        return None if row is None else self._row_to_fact(row)

    def mark_indexed(
        self,
        fact_id: str,
        *,
        embedding_fingerprint: str | None = None,
        now: float | None = None,
    ) -> Fact:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            cursor = conn.execute(
                """
                UPDATE facts
                   SET indexed_at = ?, updated_at = ?,
                       embedding_fingerprint = COALESCE(?, embedding_fingerprint)
                 WHERE fact_id = ?
                """,
                (stamp, stamp, embedding_fingerprint, str(fact_id)),
            )
            if not cursor.rowcount:
                raise MemoryStoreError(f"unknown fact: {fact_id}")
            row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)).fetchone()
        return self._row_to_fact(row)

    def activate_fact(self, fact_id: str, *, now: float | None = None) -> Fact:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)).fetchone()
            if row is None:
                raise MemoryStoreError(f"unknown fact: {fact_id}")
            fact = self._row_to_fact(row)
            if fact.status is FactStatus.RETRACTED:
                raise MemoryStoreError("retracted fact cannot be activated")
            sources = [
                FactSource(
                    message_id=str(item["message_id"]),
                    scope=str(item["scope"]),
                )
                for item in conn.execute(
                    "SELECT message_id, scope FROM fact_sources WHERE fact_id = ?", (fact.fact_id,)
                ).fetchall()
            ]
            status, reason = self._evaluate_sources(fact.scope, sources)
            if status is not FactStatus.ACTIVE:
                raise MemoryStoreError(f"fact cannot be activated: {reason}")
            conn.execute(
                "UPDATE facts SET status = ?, status_reason = NULL, updated_at = ? WHERE fact_id = ?",
                (FactStatus.ACTIVE.value, stamp, fact.fact_id),
            )
            if fact.indexed_at is None:
                # 隔离时没有登记过嵌入任务；转为 active 时补上（event_key 幂等）。
                self._enqueue(
                    conn,
                    JobKind.EMBED,
                    fact.fact_id,
                    event_key=f"embed:{fact.fact_id}",
                    now=stamp,
                )
            updated = conn.execute(
                "SELECT * FROM facts WHERE fact_id = ?", (fact.fact_id,)
            ).fetchone()
        return self._row_to_fact(updated)

    def retract_fact(
        self,
        fact_id: str,
        *,
        reason: Any = None,
        now: float | None = None,
    ) -> Fact:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)).fetchone()
            if row is None:
                raise MemoryStoreError(f"unknown fact: {fact_id}")
            if str(row["status"]) == FactStatus.RETRACTED.value:
                raise MemoryStoreError("fact is already retracted")
            conn.execute(
                "UPDATE facts SET status = ?, status_reason = ?, updated_at = ? WHERE fact_id = ?",
                (
                    FactStatus.RETRACTED.value,
                    None if reason is None else str(reason),
                    stamp,
                    str(fact_id),
                ),
            )
            self._enqueue(conn, JobKind.DELETE, str(fact_id), now=stamp)
            updated = conn.execute(
                "SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)
            ).fetchone()
        logger.info("memory: fact retracted fact_id={}", fact_id)
        return self._row_to_fact(updated)

    def delete_fact(self, fact_id: str, *, now: float | None = None) -> bool:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT fact_id FROM facts WHERE fact_id = ?", (str(fact_id),)).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM fact_sources WHERE fact_id = ?", (str(fact_id),))
            conn.execute("DELETE FROM facts_fts WHERE fact_id = ?", (str(fact_id),))
            conn.execute("DELETE FROM facts WHERE fact_id = ?", (str(fact_id),))
            self._enqueue(conn, JobKind.DELETE, str(fact_id), now=stamp)
        logger.info("memory: fact deleted fact_id={}", fact_id)
        return True

    def revise_fact(
        self,
        fact_id: str,
        *,
        text: str,
        sources: Sequence[FactSource] = (),
        subject_id: str | None = None,
        kind: FactKind | str | None = None,
        confidence: float | None = None,
        valid_from: Any = None,
        valid_to: Any = None,
        now: float | None = None,
    ) -> AddResult:
        """纠正：生成新 revision 并立即让旧 revision 退出召回。"""
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (str(fact_id),)).fetchone()
            if row is None:
                raise MemoryStoreError(f"unknown fact: {fact_id}")
            old = self._row_to_fact(row)
            if old.status is FactStatus.RETRACTED:
                raise MemoryStoreError("retracted fact cannot be revised")
            if old.superseded_by:
                raise MemoryStoreError("fact is already superseded")
            draft = FactDraft(
                scope=old.scope,
                kind=old.kind if kind is None else kind,
                text=text,
                subject_id=old.subject_id if subject_id is None else subject_id,
                confidence=old.confidence if confidence is None else confidence,
                sources=tuple(sources) or (),
                valid_from=old.valid_from if valid_from is None else valid_from,
                valid_to=old.valid_to if valid_to is None else valid_to,
            )
            normalized = self._dedupe_sources(draft.sources)
            status, reason = self._evaluate_sources(draft.scope, draft.sources)
            new_fact = self._insert_fact(
                conn,
                draft,
                normalized,
                status=status,
                reason=reason,
                revision=old.revision + 1,
                replaces_fact_id=old.fact_id,
                stamp=stamp,
            )
            conn.execute(
                "UPDATE facts SET superseded_by = ?, updated_at = ? WHERE fact_id = ?",
                (new_fact.fact_id, stamp, old.fact_id),
            )
            # 旧 revision 的向量必须退出索引，否则它会挤占候选名额直到过期。
            self._enqueue(conn, JobKind.DELETE, old.fact_id, now=stamp)
        logger.info(
            "memory: fact revised old_id={} new_id={} revision={}",
            fact_id,
            new_fact.fact_id,
            new_fact.revision,
        )
        return AddResult(created=False, fact=new_fact)

    # -------------------------------------------------------------- search
    def search(
        self,
        query: str,
        *,
        scope: str,
        subject_id: str | None = None,
        now: float | None = None,
        limit: int = 8,
    ) -> list[SearchHit]:
        """FTS5 trigram 检索，返回带真实相关性分数的权威回读结果。

        命中契约（与 :class:`SearchHit` 一致）：``score`` 是本次查询里归一化到
        (0, 1] 的相关性，1.0 表示本查询最佳命中；``fact_id`` 回读后仍要由调用方
        送入召回层做状态过滤。排序按相关性，绝不按写入顺序 ``seq``。

        查询构造走 ``memory/query.py`` 的唯一共享路径（评测基线同一条）：无空格
        中文整句按 3 字片段 OR，不再当完整短语；不足 3 字的词（``MC``）走 LIKE
        回退并与 MATCH 候选合并。候选池在截断之前就按 scope、人物、状态、有效期
        和来源完整性收窄，其他群／其他人的高排名事实挤不掉本域答案。
        """
        match_terms, like_terms = fts_terms(query)
        domain = str(scope or "").strip()
        if (not match_terms and not like_terms) or not domain or int(limit) <= 0:
            return []
        ceiling = float(now if now is not None else time.time())
        with self._lock:
            try:
                return self._search_locked(
                    self._db(), match_terms, like_terms, domain, subject_id, ceiling, int(limit)
                )
            except sqlite3.Error:
                logger.warning(
                    "memory: fts query failed scope={} terms={}/{}",
                    domain,
                    len(match_terms),
                    len(like_terms),
                )
                return []

    def _search_locked(
        self,
        conn: sqlite3.Connection,
        match_terms: Sequence[str],
        like_terms: Sequence[str],
        domain: str,
        subject_id: str | None,
        ceiling: float,
        limit: int,
    ) -> list[SearchHit]:
        ordered, raw_scores = self._fts_candidates(
            conn, match_terms, like_terms, domain, subject_id, ceiling, limit
        )
        if not ordered:
            return []

        clause, clause_params = self._eligibility_clause(domain, subject_id, ceiling)
        params: list[Any] = list(clause_params)
        sql = f"""
            SELECT f.fact_id, f.scope, f.subject_id, f.kind, f.text, f.status,
                   f.valid_from, f.valid_to, f.superseded_by, f.revision,
                   f.indexed_at, f.embedding_fingerprint
              FROM facts f
             WHERE {clause}
        """
        sql += " AND f.fact_id IN (" + ",".join("?" for _ in ordered) + ")"
        params.extend(ordered)

        rows = conn.execute(sql, params).fetchall()
        by_id = {str(row["fact_id"]): row for row in rows}
        survivors = [(fact_id, raw_scores[fact_id]) for fact_id in ordered if fact_id in by_id]
        if not survivors:
            return []
        survivors = survivors[:limit]
        scale = max(score for _, score in survivors)
        if scale <= 0:
            scale = 1.0
        hits: list[SearchHit] = []
        for fact_id, raw in survivors:
            row = by_id[fact_id]
            hits.append(
                SearchHit(
                    fact_id=fact_id,
                    scope=str(row["scope"]),
                    subject_id=row["subject_id"],
                    kind=FactKind(str(row["kind"])),
                    text=str(row["text"]),
                    status=FactStatus(str(row["status"])),
                    valid_from=row["valid_from"],
                    valid_to=row["valid_to"],
                    superseded_by=row["superseded_by"],
                    revision=int(row["revision"]),
                    indexed_at=None if row["indexed_at"] is None else float(row["indexed_at"]),
                    embedding_fingerprint=row["embedding_fingerprint"],
                    score=raw / scale,
                )
            )
        return hits

    def _eligibility_clause(
        self, domain: str, subject_id: str | None, ceiling: float
    ) -> tuple[str, list[Any]]:
        """召回资格谓词（scope／人物／状态／有效期／来源齐全），SQL 与参数同源。

        候选池与权威回读共用同一份谓词：候选截断必须发生在范围约束之后，否则
        其他群或其他人的高排名事实会挤掉本域正确答案。
        """
        params: list[Any] = [domain, ceiling, ceiling]
        parts = [
            "f.scope = ?",
            "f.status = 'active'",
            "f.superseded_by IS NULL",
            "f.indexed_at IS NOT NULL",
            "(f.valid_from IS NULL OR f.valid_from <= ?)",
            "(f.valid_to IS NULL OR f.valid_to >= ?)",
            "EXISTS (SELECT 1 FROM fact_sources s WHERE s.fact_id = f.fact_id)",
        ]
        if subject_id is not None:
            parts.append("IFNULL(f.subject_id, '') = ?")
            params.append(str(subject_id))
        return " AND ".join(parts), params

    def _fts_candidates(
        self,
        conn: sqlite3.Connection,
        match_terms: Sequence[str],
        like_terms: Sequence[str],
        domain: str,
        subject_id: str | None,
        ceiling: float,
        limit: int,
    ) -> tuple[list[str], dict[str, float]]:
        """派生索引侧：产出**本范围/本人物且合格**的候选 ID 与原始相关性。

        scope、人物、状态、有效期和来源完整性都在候选截断之前约束；权威判定仍由
        调用方回读 SQLite 做第二次复核。词项由 ``memory/query.py`` 统一构造：
        ≥3 字走 MATCH（3 字片段 OR，bm25 排序），<3 字走 LIKE 回退并与 MATCH
        候选合并（回退候选排在 MATCH 候选之后）。
        """
        depth = max(int(limit) * 4, 16)
        clause, clause_params = self._eligibility_clause(domain, subject_id, ceiling)
        ordered: list[str] = []
        raw_scores: dict[str, float] = {}

        if match_terms:
            expression = fts_match_expression(match_terms)
            rows = conn.execute(
                f"""
                SELECT facts_fts.fact_id AS fact_id, bm25(facts_fts) AS rank
                  FROM facts_fts
                  JOIN facts f ON f.fact_id = facts_fts.fact_id
                 WHERE facts_fts MATCH ?
                   AND {clause}
                 ORDER BY rank ASC
                 LIMIT ?
                """,
                (expression, *clause_params, depth),
            ).fetchall()
            # bm25 越负越相关；取反后与相关性强正相关。
            for row in rows:
                fact_id = str(row["fact_id"])
                ordered.append(fact_id)
                raw_scores[fact_id] = -float(row["rank"])

        if like_terms:
            # 二字词回退（trigram 不支持 <3 字 MATCH）：先按资格收窄，再按词面命中比例排序。
            patterns = [
                "%"
                + token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                + "%"
                for token in like_terms
            ]
            like = " OR ".join("facts_fts.text LIKE ? ESCAPE '\\'" for _ in patterns)
            rows = conn.execute(
                f"""
                SELECT facts_fts.fact_id AS fact_id, facts_fts.text AS text
                  FROM facts_fts
                  JOIN facts f ON f.fact_id = facts_fts.fact_id
                 WHERE ({like})
                   AND {clause}
                """,
                (*patterns, *clause_params),
            ).fetchall()
            matched: list[tuple[str, float]] = []
            for row in rows:
                fact_id = str(row["fact_id"])
                if fact_id in raw_scores:
                    continue
                haystack = str(row["text"]).lower()
                hits = sum(1 for token in like_terms if token.lower() in haystack)
                if hits:
                    matched.append((fact_id, hits / len(like_terms)))
            matched.sort(key=lambda item: (-item[1], item[0]))
            # 回退候选只补 MATCH 池的尾巴：多词命中优先，绝不插到 bm25 排序前面。
            for fact_id, ratio in matched[:depth]:
                ordered.append(fact_id)
                raw_scores[fact_id] = ratio

        return ordered, raw_scores

    # ----------------------------------------------------------------- jobs
    def _row_to_job(self, row: Mapping[str, Any]) -> Job:
        payload: Mapping[str, Any] | None = None
        if row["payload"]:
            try:
                decoded = json.loads(row["payload"])
                payload = decoded if isinstance(decoded, Mapping) else None
            except ValueError:
                payload = None
        return Job(
            job_id=str(row["job_id"]),
            event_key=str(row["event_key"]),
            kind=JobKind(str(row["kind"])),
            target_id=str(row["target_id"]),
            status=JobStatus(str(row["status"])),
            attempts=int(row["attempts"] or 0),
            next_attempt_at=None if row["next_attempt_at"] is None else float(row["next_attempt_at"]),
            last_error_code=row["last_error_code"],
            payload=payload,
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def _enqueue(
        self,
        conn: sqlite3.Connection,
        kind: JobKind,
        target_id: str,
        *,
        event_key: str | None = None,
        payload: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> EnqueueResult:
        stamp = float(now if now is not None else time.time())
        key = str(event_key or f"{kind.value}:{target_id}")
        existing = conn.execute(
            "SELECT * FROM write_jobs WHERE event_key = ?", (key,)
        ).fetchone()
        if existing is not None:
            return EnqueueResult(created=False, job=self._row_to_job(existing))
        job_id = str(uuid.uuid4())
        encoded = None if payload is None else json.dumps(dict(payload), ensure_ascii=False)
        conn.execute(
            """
            INSERT INTO write_jobs(
                job_id, event_key, kind, target_id, status, attempts,
                next_attempt_at, last_error_code, payload, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, ?, ?, ?)
            """,
            (
                job_id,
                key,
                kind.value,
                str(target_id),
                JobStatus.PENDING.value,
                encoded,
                stamp,
                stamp,
            ),
        )
        row = conn.execute("SELECT * FROM write_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return EnqueueResult(created=True, job=self._row_to_job(row))

    def enqueue_job(
        self,
        kind: JobKind | str,
        target_id: str,
        *,
        event_key: str | None = None,
        payload: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> EnqueueResult:
        job_kind = JobKind(str(_raw_value(kind)))
        with self._lock, self._db() as conn:
            return self._enqueue(
                conn, job_kind, target_id, event_key=event_key, payload=payload, now=now
            )

    def next_job_retry(self) -> float | None:
        with self._lock:
            return self._db().execute(
                'SELECT MIN(next_attempt_at) FROM write_jobs WHERE status=? AND next_attempt_at IS NOT NULL',
                (JobStatus.PENDING.value,),
            ).fetchone()[0]

    def claim_jobs(self, *, limit: int = 5, now: float | None = None) -> list[Job]:
        stamp = float(now if now is not None else time.time())
        size = max(1, int(limit))
        with self._lock, self._db() as conn:
            rows = conn.execute(
                """
                SELECT job_id FROM write_jobs
                 WHERE status = ?
                   AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
                 ORDER BY seq ASC
                 LIMIT ?
                """,
                (JobStatus.PENDING.value, stamp, size),
            ).fetchall()
            claimed: list[Job] = []
            for row in rows:
                conn.execute(
                    """
                    UPDATE write_jobs
                       SET status = ?, attempts = attempts + 1, updated_at = ?
                     WHERE job_id = ? AND status = ?
                    """,
                    (JobStatus.RUNNING.value, stamp, str(row["job_id"]), JobStatus.PENDING.value),
                )
                refreshed = conn.execute(
                    "SELECT * FROM write_jobs WHERE job_id = ?", (str(row["job_id"]),)
                ).fetchone()
                claimed.append(self._row_to_job(refreshed))
        return claimed

    def fail_job(
        self,
        job_id: str,
        *,
        error_code: Any,
        now: float | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> Job:
        stamp = float(now if now is not None else time.time())
        code = None if error_code is None else str(error_code)
        with self._lock, self._db() as conn:
            row = conn.execute(
                "SELECT * FROM write_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
            if row is None:
                raise MemoryStoreError(f"unknown job: {job_id}")
            attempts = int(row["attempts"] or 0)
            if attempts >= int(max_attempts):
                conn.execute(
                    """
                    UPDATE write_jobs
                       SET status = ?, last_error_code = ?, next_attempt_at = NULL, updated_at = ?
                     WHERE job_id = ?
                    """,
                    (JobStatus.DEAD.value, code, stamp, str(job_id)),
                )
            else:
                delay = min(_RETRY_CAP_SECONDS, _RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1)))
                conn.execute(
                    """
                    UPDATE write_jobs
                       SET status = ?, last_error_code = ?, next_attempt_at = ?, updated_at = ?
                     WHERE job_id = ?
                    """,
                    (JobStatus.PENDING.value, code, stamp + delay, stamp, str(job_id)),
                )
            updated = conn.execute(
                "SELECT * FROM write_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
        logger.info("memory: job failed job_id={} code={} attempts={}", job_id, code, attempts)
        return self._row_to_job(updated)

    def complete_job(self, job_id: str, *, now: float | None = None) -> Job:
        stamp = float(now if now is not None else time.time())
        with self._lock, self._db() as conn:
            cursor = conn.execute(
                """
                UPDATE write_jobs
                   SET status = ?, last_error_code = NULL, next_attempt_at = NULL, updated_at = ?
                 WHERE job_id = ?
                """,
                (JobStatus.DONE.value, stamp, str(job_id)),
            )
            if not cursor.rowcount:
                raise MemoryStoreError(f"unknown job: {job_id}")
            row = conn.execute(
                "SELECT * FROM write_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
        return self._row_to_job(row)

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._db().execute(
                "SELECT * FROM write_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
        return None if row is None else self._row_to_job(row)

    def list_jobs(
        self,
        *,
        kind: JobKind | str | None = None,
        status: JobStatus | str | None = None,
    ) -> list[Job]:
        sql = "SELECT * FROM write_jobs"
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(JobKind(str(_raw_value(kind))).value)
        if status is not None:
            clauses.append("status = ?")
            params.append(JobStatus(str(_raw_value(status))).value)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq ASC"
        with self._lock:
            rows = self._db().execute(sql, params).fetchall()
        return [self._row_to_job(row) for row in rows]

    def job_counts(self) -> dict[JobStatus, int]:
        with self._lock:
            rows = self._db().execute(
                "SELECT status, COUNT(*) AS total FROM write_jobs GROUP BY status"
            ).fetchall()
        return {JobStatus(str(row["status"])): int(row["total"]) for row in rows}

    def iter_facts(
        self, *, scope: str | None = None, status: FactStatus | str | None = FactStatus.ACTIVE,
        limit: int = 5000,
    ) -> list[Fact]:
        """按范围/状态列举事实（追加的只读查询，供索引重建使用）。"""
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(str(scope))
        if status is not None:
            clauses.append("status = ?")
            params.append(FactStatus(str(_raw_value(status))).value)
        sql = "SELECT * FROM facts"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY seq ASC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._db().execute(sql, params).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def indexable_facts(self, *, limit: int = 5000) -> list[Fact]:
        """重建／巡检口径的合格事实：``active`` 且未被替代，**过滤在 SQL 里**。

        ``iter_facts`` 的 ``LIMIT`` 先截断、再在 Python 侧剔掉 superseded 行，被替代的
        行会白占名额：上限命中时既数不准合格事实，也会让重建悄悄少写。这里把
        ``status``／``superseded_by`` 谓词放进 SQL，``len(rows) == limit`` 才真的代表
        “可能还有更多”，调用方可以据此 fail-closed。
        """
        sql = (
            "SELECT * FROM facts WHERE status = ? AND superseded_by IS NULL "
            "ORDER BY seq ASC LIMIT ?"
        )
        with self._lock:
            rows = self._db().execute(sql, (FactStatus.ACTIVE.value, max(1, int(limit)))).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def recall_records(
        self,
        fact_ids: Iterable[str],
        *,
        subject_names: Mapping[str, str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """把权威事实装配成召回层可直接消费的扁平结构（含全部来源）。

        召回只接受已回读的记录，ID 命中不足以证明状态；这里一次性带出
        status／有效期／索引可见性与来源，避免调用方各自拼装。
        """
        ids: list[str] = []
        for raw in fact_ids:
            name = str(raw or "").strip()
            if name and name not in ids:
                ids.append(name)
        if not ids:
            return {}
        names = subject_names or {}
        records: dict[str, dict[str, Any]] = {}
        with self._lock:
            conn = self._db()
            for fact_id in ids:
                row = conn.execute("SELECT * FROM facts WHERE fact_id = ?", (fact_id,)).fetchone()
                if row is None:
                    continue
                sources = conn.execute(
                    "SELECT * FROM fact_sources WHERE fact_id = ? ORDER BY seq ASC", (fact_id,)
                ).fetchall()
                subject_id = row["subject_id"]
                records[fact_id] = {
                    "fact_id": fact_id,
                    "scope": str(row["scope"]),
                    "subject_id": subject_id,
                    "subject_name": str(names.get(subject_id or "", "") or ""),
                    "kind": str(row["kind"]),
                    "text": str(row["text"]),
                    "status": str(row["status"]),
                    "valid_from": row["valid_from"],
                    "valid_to": row["valid_to"],
                    "indexed_at": row["indexed_at"],
                    "superseded_by": row["superseded_by"],
                    "revision": int(row["revision"]),
                    "sources": [
                        {
                            "message_id": str(item["message_id"]),
                            "scope": str(item["scope"]),
                            "source_ts": item["source_ts"],
                            "speaker_id": item["speaker_id"],
                            "quoted_text": item["quoted_text"],
                        }
                        for item in sources
                    ],
                }
        return records

    # ---------------------------------------------------------------- stats
    def stats(self) -> Stats:
        with self._lock:
            conn = self._db()

            def scalar(sql: str, params: Sequence[Any] = ()) -> int:
                row = conn.execute(sql, params).fetchone()
                return int(row[0] or 0) if row else 0

            return Stats(
                active=scalar("SELECT COUNT(*) FROM facts WHERE status = ?", (FactStatus.ACTIVE.value,)),
                quarantined=scalar(
                    "SELECT COUNT(*) FROM facts WHERE status = ?", (FactStatus.QUARANTINED.value,)
                ),
                retracted=scalar(
                    "SELECT COUNT(*) FROM facts WHERE status = ?", (FactStatus.RETRACTED.value,)
                ),
                indexed=scalar("SELECT COUNT(*) FROM facts WHERE indexed_at IS NOT NULL"),
                pending_jobs=scalar(
                    "SELECT COUNT(*) FROM write_jobs WHERE status = ?", (JobStatus.PENDING.value,)
                ),
                summaries=scalar("SELECT COUNT(*) FROM compaction_summaries"),
                cursors=scalar("SELECT COUNT(*) FROM ingestion_cursors"),
            )
