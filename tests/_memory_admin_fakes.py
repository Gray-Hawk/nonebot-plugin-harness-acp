"""管理接口测试用的 mock service。

只实现 ``memory/admin.py`` 文档化的契约：不打开 SQLite、不加载嵌入模型、
不碰 qdrant。真实 service 由集成测试验证，这里只验证管理面行为与接口边界。
"""

from __future__ import annotations

from typing import Any

DEFAULT_STATUS = {
    "facts": {"total": 3, "active": 2, "quarantined": 1, "retracted": 0},
    "jobs": {"pending": 1, "failed": 0},
    "cursor": {"session_id": "sess-1", "last_summary_row_id": 42},
    "model": {"fingerprint": "fp-abc", "ready": True},
    "index": {"state": "ready", "version": "v1"},
}

DEFAULT_SEARCH = [
    {
        "fact_id": "f-1",
        "text": "阿明喜欢冰美式",
        "subject_name": "阿明",
        "subject_id": "u:7",
        "scope": "qqtpc:group:1001",
        "happened_at": "2026-11-20",
        "source_refs": ["m:12345"],
        "fused_score": 0.031,
        "vector_similarity": 0.82,
        "fts_score": 0.4,
    }
]

DEFAULT_SHOW = {
    "fact": {
        "fact_id": "f-1",
        "text": "阿明喜欢冰美式",
        "scope": "qqtpc:group:1001",
        "subject_name": "阿明",
        "subject_id": "u:7",
        "kind": "person_fact",
        "confidence": 0.9,
        "status": "active",
        "revision": 2,
        "valid_from": "2026-11-20",
        "valid_to": None,
        "superseded_by": None,
        "indexed_at": "2026-11-20T10:05:00+08:00",
    },
    "sources": [
        {
            "message_id": "m:12345",
            "scope": "qqtpc:group:1001",
            "source_ts": 1_700_000_000.0,
            "speaker_id": "u:7",
            "quoted_text": "我一般喝冰美式",
            "source_kind": "message",
        }
    ],
    "index": {"state": "indexed", "version": "v1"},
}


class RecordingMemoryAdminService:
    """按契约记录每次调用的 mock service（async）。"""

    def __init__(
        self,
        *,
        status: Any = None,
        search: Any = None,
        show: Any = None,
        correct: Any = None,
        retract: Any = None,
        delete: Any = None,
        reindex: Any = None,
        backfill: Any = None,
        errors: dict[str, BaseException] | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._status = DEFAULT_STATUS if status is None else status
        self._search = DEFAULT_SEARCH if search is None else search
        self._show = DEFAULT_SHOW if show is None else show
        self._correct = correct or {
            "fact_id": "f-1",
            "revision": 3,
            "status": "active",
            "superseded": ["f-1"],
        }
        self._retract = retract or {"fact_id": "f-1", "status": "retracted"}
        self._delete = delete or {"fact_id": "f-1", "deleted": True, "index_deleted": True}
        self._reindex = reindex or {
            "state": "switched",
            "scope": None,
            "active_version": "v2",
            "previous_version": "v1",
        }
        self._backfill = backfill or {
            "dry_run": True,
            "scanned": 12,
            "accepted": 7,
            "excluded": 3,
            "quarantined": 2,
            "by_reason": {"protocol_wrapper": 2, "tool_log": 1},
        }
        self._errors = errors or {}

    def _record(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))

    def _maybe_raise(self, name: str) -> None:
        error = self._errors.get(name)
        if error is not None:
            raise error

    @property
    def call_names(self) -> list[str]:
        return [name for name, _ in self.calls]

    async def status(self) -> Any:
        self._record("status")
        self._maybe_raise("status")
        return self._status

    async def search(self, query: str, *, scope: str | None = None, limit: int = 5) -> Any:
        self._record("search", query=query, scope=scope, limit=limit)
        self._maybe_raise("search")
        return self._search

    async def show(self, fact_id: str) -> Any:
        self._record("show", fact_id=fact_id)
        self._maybe_raise("show")
        return self._show

    async def correct(
        self,
        fact_id: str,
        *,
        text: str,
        sources: list[dict[str, Any]],
        note: str | None = None,
    ) -> Any:
        self._record("correct", fact_id=fact_id, text=text, sources=sources, note=note)
        self._maybe_raise("correct")
        return self._correct

    async def retract(self, fact_id: str, *, reason: str | None = None) -> Any:
        self._record("retract", fact_id=fact_id, reason=reason)
        self._maybe_raise("retract")
        return self._retract

    async def delete(self, fact_id: str) -> Any:
        self._record("delete", fact_id=fact_id)
        self._maybe_raise("delete")
        return self._delete

    async def reindex(self) -> Any:
        self._record("reindex")
        self._maybe_raise("reindex")
        return self._reindex

    async def backfill(self, *, dry_run: bool = True) -> Any:
        self._record("backfill", dry_run=dry_run)
        self._maybe_raise("backfill")
        return self._backfill


class SyncRecordingService:
    """少数真实门面方法可能是同步加锁的：管理面必须同样接受。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def status(self) -> dict[str, Any]:
        self.calls.append("status")
        return {"facts": {"total": 1, "active": 1}}

    def retract(self, fact_id: str, *, reason: str | None = None) -> dict[str, Any]:
        self.calls.append("retract")
        return {"fact_id": fact_id, "status": "retracted"}
