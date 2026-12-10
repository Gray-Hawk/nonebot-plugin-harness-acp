"""只读 QQ 历史摘要来源：把权威消息账本切成确定性窗口，喂给现有 ingestor。

边界（任务卡 t_c9eb3040）：

* **只读**：以 SQLite ``mode=ro`` 打开，并再置 ``PRAGMA query_only=ON``；本模块
  没有任何写语句，dry-run 与 apply 都不会改动账本；
* **按业务域收口**：``(adapter, private_owner_id, group_id IS NULL)``。onebotv11／
  onebotv12／milky／icqq 是同一 QQTPC 私聊的不同驱动，归一到同一 logical scope；
  跨 owner、群聊、归属未知（``private_owner_id IS NULL``）的行一律不进入窗口；
* **窗口确定**：按 ``id`` 升序，先到 ``max_chars`` 或 ``max_rows`` 即切窗；单条超长
  消息自成窗口（至少一行）。同一快照重跑得到逐字节一致的 content；
* **可追溯**：每行保留真实 ``m:id``、human／bot、真实 sender 与正文；媒体只追加账本
  已有的 ``message_images.idx`` 与 ``m:<id>#<idx>`` 寻址标签，不重识别、不猜内容；
* **不新建存储**：窗口即 ``SummaryPageItem``，幂等、游标、任务全部沿用
  ``MemoryIngestor``／``record_summary``／``write_jobs`` 的既有语义。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Iterator, Sequence
from urllib.parse import quote

from ..core.message_buffer import media_label
from .ingest import IngestError, SummaryPage, SummaryPageItem
from .service import logical_scope

__all__ = [
    "DEFAULT_WINDOW_CHARS",
    "DEFAULT_WINDOW_ROWS",
    "LedgerRow",
    "QQTPC_ADAPTERS",
    "QqHistoryError",
    "QqHistoryReader",
    "QqHistorySource",
    "history_session_id",
    "render_line",
]

#: 缺省窗口：约 6000 字符或 64 条（先到者切窗）。
DEFAULT_WINDOW_CHARS = 6000
DEFAULT_WINDOW_ROWS = 64

#: QQTPC 私聊的四种驱动；同属一个业务域（见 ``core.session.SESSION_DOMAIN_QQTPC``）。
QQTPC_ADAPTERS: tuple[str, ...] = ("onebotv11", "onebotv12", "milky", "icqq")


class QqHistoryError(RuntimeError):
    """账本不可用等失败：错误码只含机器可读标签。"""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def history_session_id(logical_scope_key: str) -> str:
    """逻辑域 → 稳定**无名**命名空间。

    摘要表里的 ``session_id`` 是命名空间标识，不需要（也不应该）等于真实 QQ 号或
    会话标题：取 scope 的哈希前缀即可跨进程稳定，同时让一条历史摘要的来源只能按
    逻辑域校验，不能靠名字冒充别的会话。
    """
    scope = str(logical_scope_key or "").strip()
    if not scope:
        raise ValueError("logical_scope is required")
    return "qqhist:" + sha256(scope.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class LedgerRow:
    """账本里一行消息（只含渲染需要的真实列）。"""

    id: int
    ts: int
    adapter: str
    user_id: str
    content: str
    is_bot: bool


def render_line(row: LedgerRow, media: Sequence[tuple[int, str]] = ()) -> str:
    """一行消息 → 摘要正文。

    形如 ``m:10 human u:9001: 正文 [图 m:10#0] [表情包 m:10#1]``：真实 m:id 在行首，
    human／bot 与真实 sender 逐行给出，媒体按 ``message_images.idx`` 升序追加既有
    寻址标签（``m:<id>#<idx>``）。没有媒体时不追加任何编号，不造占位。
    """
    role = "bot" if row.is_bot else "human"
    body = "" if row.content is None else str(row.content)
    line = f"m:{int(row.id)} {role} u:{row.user_id}: {body}"
    for idx, kind in media:
        line = f"{line} {media_label(str(kind or 'image'), int(row.id), int(idx))}"
    return line


class QqHistoryReader:
    """账本只读视图；同时充当 ``source_catalog`` 需要的最小 store 契约。

    只实现 ``get_message_targets``／``get_content`` 两个窄方法（与
    ``core.storage.message_store.MessageStore`` 同名同义），因此来源校验可以原样
    复用 ``memory.acp_sources.source_catalog``，不需要打开第二个可写 MessageStore。
    """

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path).expanduser()
        if not path.is_file():
            raise QqHistoryError("ledger_unavailable")
        try:
            self._conn = sqlite3.connect(
                f"file:{quote(str(path))}?mode=ro", uri=True, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only=ON")
        except sqlite3.Error as exc:  # noqa: BLE001 - 统一收敛成错误码
            raise QqHistoryError("ledger_unavailable") from exc
        self._path = path
        self._closed = False

    # ------------------------------------------------------------- lifecycle
    @property
    def path(self) -> Path:
        return self._path

    @property
    def query_only(self) -> bool:
        """连接层真实生效的只读开关（不是调用方的意图声明）。"""
        row = self._conn.execute("PRAGMA query_only").fetchone()
        return bool(row and int(row[0]) == 1)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._conn.close()

    def __enter__(self) -> "QqHistoryReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------- store-compatible API
    def get_message_targets(self, message_ids: Iterable[int]) -> dict[int, tuple[str, str | None, str]]:
        """m:id → (adapter, group_id, 路由用户)。与 MessageStore 同义同口径。"""
        ids = [int(mid) for mid in message_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            "SELECT id, adapter, group_id, "
            "CASE WHEN group_id IS NULL THEN private_owner_id ELSE user_id END AS route_user_id "
            f"FROM messages WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        return {
            row["id"]: (row["adapter"], row["group_id"], row["route_user_id"])
            for row in rows
            if row["route_user_id"] is not None
        }

    def get_content(self, message_id: int) -> str | None:
        row = self._conn.execute(
            "SELECT content FROM messages WHERE id = ?", (int(message_id),)
        ).fetchone()
        return None if row is None else row["content"]

    # --------------------------------------------------------------- windows
    def window_rows(
        self, *, owner: str, adapters: Sequence[str], after_id: int, cap: int
    ) -> list[LedgerRow]:
        """按 id 升序取 ``id > after_id`` 的候选行（最多 ``cap`` 行）。"""
        placeholders = ",".join("?" for _ in adapters)
        rows = self._conn.execute(
            "SELECT id, ts, adapter, user_id, content, is_bot FROM messages "
            "WHERE group_id IS NULL AND private_owner_id = ? "
            f"AND adapter IN ({placeholders}) AND id > ? ORDER BY id LIMIT ?",
            [str(owner), *adapters, int(after_id), max(1, int(cap))],
        ).fetchall()
        return [
            LedgerRow(
                id=int(row["id"]),
                ts=int(row["ts"]),
                adapter=str(row["adapter"]),
                user_id=str(row["user_id"]),
                content="" if row["content"] is None else str(row["content"]),
                is_bot=bool(row["is_bot"]),
            )
            for row in rows
        ]

    def images_for(self, message_ids: Sequence[int]) -> dict[int, list[tuple[int, str]]]:
        """m:id → [(idx, kind)]，按 idx 升序；没有媒体的行不出现在结果里。"""
        ids = [int(mid) for mid in message_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            "SELECT message_id, idx, kind FROM message_images "
            f"WHERE message_id IN ({placeholders}) ORDER BY message_id, idx",
            ids,
        ).fetchall()
        images: dict[int, list[tuple[int, str]]] = {}
        for row in rows:
            images.setdefault(int(row["message_id"]), []).append(
                (int(row["idx"]), str(row["kind"] or "image"))
            )
        return images

    def exists_after(self, *, owner: str, adapters: Sequence[str], after_id: int) -> bool:
        placeholders = ",".join("?" for _ in adapters)
        row = self._conn.execute(
            "SELECT 1 FROM messages WHERE group_id IS NULL AND private_owner_id = ? "
            f"AND adapter IN ({placeholders}) AND id > ? LIMIT 1",
            [str(owner), *adapters, int(after_id)],
        ).fetchone()
        return row is not None


class QqHistorySource:
    """一个逻辑私聊域的历史摘要来源（有界分页，窗口几何由本类决定）。"""

    def __init__(
        self,
        reader: QqHistoryReader,
        *,
        owner: str,
        adapters: Sequence[str] = QQTPC_ADAPTERS,
        max_chars: int = DEFAULT_WINDOW_CHARS,
        max_rows: int = DEFAULT_WINDOW_ROWS,
    ) -> None:
        owner_key = str(owner or "").strip()
        if not owner_key:
            raise ValueError("owner is required")
        tags: list[str] = []
        for adapter in adapters:
            tag = str(adapter or "").strip().lower()
            if tag and tag not in tags:
                tags.append(tag)
        if not tags:
            raise ValueError("at least one adapter is required")
        scopes = {
            logical_scope(tag, is_private=True, user_id=owner_key, group_id=None)
            for tag in tags
        }
        if len(scopes) != 1:
            # 跨业务域的 adapter 混在一个来源里会破坏 scope 隔离：拒绝而不是猜。
            raise ValueError("adapters span different logical scopes")
        self._reader = reader
        self._owner = owner_key
        self._adapters = tuple(tags)
        self._max_chars = max(1, int(max_chars))
        self._max_rows = max(1, int(max_rows))
        self.logical_scope = scopes.pop()
        self.session_id = history_session_id(self.logical_scope)

    # ------------------------------------------------------------- properties
    @property
    def owner(self) -> str:
        return self._owner

    @property
    def adapters(self) -> tuple[str, ...]:
        return self._adapters

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def max_rows(self) -> int:
        return self._max_rows

    @property
    def reader(self) -> QqHistoryReader:
        """只读视图（同时充当 ``source_catalog`` 需要的最小 store 契约）。"""
        return self._reader

    def close(self) -> None:
        self._reader.close()

    # ---------------------------------------------------------------- windows
    @dataclass(frozen=True)
    class Plan:
        """一个窗口的成形结果：行、媒体、正文与是否还有后续。"""

        rows: tuple[LedgerRow, ...]
        media: dict[int, list[tuple[int, str]]]
        lines: tuple[str, ...]
        has_more: bool

        @property
        def content(self) -> str:
            return "\n".join(self.lines)

    def _plan(self, *, after_id: int, limit: int) -> "QqHistorySource.Plan | None":
        """窗口几何的唯一实现：先到 ``max_chars``／``max_rows`` 即切窗。"""
        cap = max(1, min(self._max_rows, int(limit)))
        rows = self._reader.window_rows(
            owner=self._owner, adapters=self._adapters, after_id=int(after_id), cap=cap
        )
        if not rows:
            return None
        images = self._reader.images_for([row.id for row in rows])
        lines: list[str] = []
        selected: list[LedgerRow] = []
        used = 0
        for row in rows:
            line = render_line(row, images.get(row.id, ()))
            if lines and used + len(line) + 1 > self._max_chars:
                break
            lines.append(line)
            selected.append(row)
            used += len(line) + 1
        media = {row.id: images.get(row.id, []) for row in selected}
        has_more = self._reader.exists_after(
            owner=self._owner, adapters=self._adapters, after_id=selected[-1].id
        )
        return self.Plan(tuple(selected), media, tuple(lines), has_more)

    def window(self, *, after_id: int, limit: int) -> SummaryPage:
        """取 ``after_id`` 之后的一个窗口（``limit`` 是协议上限，不是几何配置）。

        ``limit`` 小于配置行数时按 ``limit`` 收窄，保证 ``SummaryPage`` 永远满足
        ``len(items) <= limit``；几何本身仍由 ``max_chars``／``max_rows`` 决定。
        """
        plan = self._plan(after_id=after_id, limit=limit)
        if plan is None:
            return SummaryPage(items=(), has_more=False, next_after_id=int(after_id))
        last = plan.rows[-1]
        item = SummaryPageItem(
            row_id=last.id,
            session_id=self.session_id,
            content=plan.content,
            timestamp=last.ts / 1000.0,
        )
        return SummaryPage(items=(item,), has_more=plan.has_more, next_after_id=last.id)

    async def fetch(self, *, session_key: str, after_id: int, limit: int) -> SummaryPage:
        """``SummarySource`` 协议入口：只服务本来源自己的命名空间。"""
        if str(session_key or "") != self.session_id:
            raise IngestError("source_mismatch")
        return self.window(after_id=after_id, limit=limit)

    def windows(self, *, since_row_id: int = 0) -> Iterator[SummaryPage]:
        """同步枚举窗口（dry-run 用；不写任何状态）。"""
        after = max(0, int(since_row_id))
        for _ in range(1_000_000):
            page = self.window(after_id=after, limit=self._max_rows)
            yield page
            if not page.items or not page.has_more:
                return
            after = page.next_after_id

    def scan(self, *, since_row_id: int = 0) -> dict:
        """dry-run 统计：窗口数／行数／字符数／媒体数／游标，**不含正文**。"""
        windows = rows = chars = media_refs = 0
        by_adapter: dict[str, int] = {}
        by_role: dict[str, int] = {"human": 0, "bot": 0}
        first_id = last_id = None
        after = max(0, int(since_row_id))
        for _ in range(1_000_000):
            plan = self._plan(after_id=after, limit=self._max_rows)
            if plan is None:
                break
            windows += 1
            chars += len(plan.content)
            media_refs += sum(len(items) for items in plan.media.values())
            for row in plan.rows:
                rows += 1
                by_adapter[row.adapter] = by_adapter.get(row.adapter, 0) + 1
                by_role["bot" if row.is_bot else "human"] += 1
            if first_id is None:
                first_id = plan.rows[0].id
            last_id = plan.rows[-1].id
            after = last_id
            if not plan.has_more:
                break
        return {
            "windows": windows,
            "rows": rows,
            "chars": chars,
            "media_refs": media_refs,
            "by_adapter": dict(sorted(by_adapter.items())),
            "by_role": by_role,
            "first_window_row_id": first_id,
            "last_window_row_id": last_id,
            "from_row_id": max(0, int(since_row_id)),
        }
