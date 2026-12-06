"""现役后台任务登记的只读查询。"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# 看板里代表“真的在跑”的任务状态；ready/todo 是排队，不是运行。
KANBAN_RUNNING_STATUS = "running"
# background-completion 登记库里“已派发、等终态”的状态。
DELEGATION_RUNNING_STATE = "registered"


class RunningSourceError(RuntimeError):
    """真实运行源读不到：调用方按“运行态未知”处理，不当作没有任务。"""


def belongs(origin_session_id: str, prefix: str) -> bool:
    """按已知完整会话键匹配，允许后接 `-g<代际>`。"""
    return bool(origin_session_id) and (
        origin_session_id == prefix or origin_session_id.startswith(prefix + "-g")
    )


def _belongs_clause(column: str) -> str:
    """SQL 版 ``belongs()``：``x = 前缀 OR x 以 '<前缀>-g' 开头``。

    会话归属必须在 SQL 侧先过滤、再限额：两个源都在别的会话里堆着活跃记录时，
    先取全局 ``LIMIT`` 再把不属于本会话的行丢掉，会把本会话真在跑的任务挤出窗口，
    返回“ok、没有在跑任务”的假空。``substr`` 而不是 ``LIKE``：前缀里可能有
    ``%``/``_``，LIKE 需要转义，前缀匹配用长度截取语义更贴 startswith。
    """
    return f"({column} = ? OR substr({column}, 1, ?) = ?)"


def _belongs_params(prefix: str) -> tuple[str, int, str]:
    """配合 :func:`_belongs_clause` 的三个占位参数。"""
    return prefix, len(prefix) + 2, prefix + "-g"


def _identity_clause(column: str) -> str:
    """按 ``+scope+target`` 的完整边界粗筛，排除同前缀兄弟群。"""
    return f"({column} GLOB ? OR {column} GLOB ?)"


def _identity_params(identity) -> tuple[str, str]:
    base = f"*+{identity[1]}+{identity[2]}"
    return base, base + "-g[0-9]*"


def _connect_ro(db_path: str | Path) -> sqlite3.Connection:
    path = str(db_path)
    if not Path(path).is_file():
        raise RunningSourceError(f"database not found: {path}")
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


class RunningSource(Protocol):
    name: str

    def running(
        self, *, session_prefix: str, limit: int, identity=None, prefixes=()
    ) -> list[dict[str, Any]]: ...


def _identity_matches(origin_session_id: str, identity, prefixes) -> bool:
    """会话键是否属于该身份（复用 parse_session_key 语法；延迟导入避免环）。"""
    from .background_report_runtime import BACKGROUND_READ_PREFIXES, identity_matches

    return identity_matches(origin_session_id, identity, prefixes=prefixes or BACKGROUND_READ_PREFIXES)


class KanbanRunningSource:
    """看板 ``tasks.status='running'`` 的真实运行任务。"""

    name = "kanban"

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

    def running(
        self, *, session_prefix: str = "", limit: int = 20, identity=None, prefixes=()
    ) -> list[dict[str, Any]]:
        if identity is None and not session_prefix:  # 与 belongs() 同口径:空前缀不归属任何会话
            return []
        conn = _connect_ro(self.db_path)
        try:
            # 身份精判前不用 LIMIT：其他后端或平台族的同号记录不能挤占本会话名额。
            if identity is not None:
                rows = conn.execute(
                    f"SELECT * FROM tasks WHERE status=? AND {_identity_clause('session_id')}"
                    " ORDER BY rowid DESC",
                    (KANBAN_RUNNING_STATUS, *_identity_params(identity)),
                ).fetchall()
            else:
                # 排序用 rowid（tasks 必有）而不是 started_at：老库/夹具可能没有该列。
                rows = conn.execute(
                    f"SELECT * FROM tasks WHERE status=? AND {_belongs_clause('session_id')}"
                    " ORDER BY rowid DESC LIMIT ?",
                    (KANBAN_RUNNING_STATUS, *_belongs_params(session_prefix), max(limit, 1)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise RunningSourceError(f"kanban read failed: {exc}") from exc
        finally:
            conn.close()
        items: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            session_key = str(data.get("session_id") or "")
            owned = (
                _identity_matches(session_key, identity, prefixes)
                if identity is not None
                else belongs(session_key, session_prefix)
            )
            if not owned:
                # 理论上不可达（SQL/Python 判定同构）；真出现就留痕，且绝不静默丢行。
                logger.warning(
                    f"[ACP running] kanban session mismatch: {session_key!r} "
                    f"identity={identity!r} prefix={session_prefix!r}"
                )
                continue
            items.append({
                "task_id": str(data.get("id") or ""),
                "title": str(data.get("title") or ""),
                "source": self.name,
                "assignee": str(data.get("assignee") or ""),
                "started_at": data.get("started_at"),
                "run_id": str(data.get("current_run_id") or ""),
                "last_heartbeat_at": data.get("last_heartbeat_at"),
            })
            if len(items) >= limit:
                break
        return items


class DelegationRunningSource:
    """background-completion 登记库里“已派发未终态”的后台子代理任务。"""

    name = "delegation"

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

    def running(
        self, *, session_prefix: str = "", limit: int = 20, identity=None, prefixes=()
    ) -> list[dict[str, Any]]:
        if identity is None and not session_prefix:  # 与 belongs() 同口径:空前缀不归属任何会话
            return []
        conn = _connect_ro(self.db_path)
        try:
            # 与 Kanban 同一口径：先按边界粗筛，Python 精判后再限条数。
            if identity is not None:
                rows = conn.execute(
                    "SELECT delegation_id, origin_session_id, dispatched_at"
                    " FROM bg_completions WHERE state=? AND acked=0"
                    f" AND {_identity_clause('origin_session_id')}"
                    " ORDER BY created_at DESC",
                    (DELEGATION_RUNNING_STATE, *_identity_params(identity)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT delegation_id, origin_session_id, dispatched_at"
                    " FROM bg_completions WHERE state=? AND acked=0"
                    f" AND {_belongs_clause('origin_session_id')}"
                    " ORDER BY created_at DESC LIMIT ?",
                    (DELEGATION_RUNNING_STATE, *_belongs_params(session_prefix), max(limit, 1)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise RunningSourceError(f"delegation registry read failed: {exc}") from exc
        finally:
            conn.close()
        items: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            session_key = str(data.get("origin_session_id") or "")
            owned = (
                _identity_matches(session_key, identity, prefixes)
                if identity is not None
                else belongs(session_key, session_prefix)
            )
            if not owned:
                # 理论上不可达（SQL/Python 判定同构）；真出现就留痕，且绝不静默丢行。
                logger.warning(
                    f"[ACP running] delegation session mismatch: {session_key!r} "
                    f"identity={identity!r} prefix={session_prefix!r}"
                )
                continue
            items.append({
                "task_id": str(data.get("delegation_id") or ""),
                "title": "",
                "source": self.name,
                "assignee": "",
                "started_at": data.get("dispatched_at"),
                "run_id": "",
                "last_heartbeat_at": None,
            })
            if len(items) >= limit:
                break
        return items


def collect_running(
    sources: list[RunningSource] | tuple[RunningSource, ...] | None,
    *,
    session_prefix: str,
    limit: int = 20,
    identity=None,
    prefixes: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """聚合多个真实运行源：返回 (运行中任务, 读到的来源名, 读失败的来源描述)。

    单个来源失败只记该来源不可用，不影响其他来源；同一 task_id 以先到者为准。
    给了 ``identity`` 时按会话身份归属（平台族 + scope + target），来源自己
    负责跨适配器匹配；不传身份时用 ``session_prefix`` 查询。
    """
    items: list[dict[str, Any]] = []
    ok_sources: list[str] = []
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for source in sources or ():
        name = str(getattr(source, "name", type(source).__name__))
        extra = {"identity": identity, "prefixes": tuple(prefixes)} if identity is not None else {}
        try:
            found = source.running(session_prefix=session_prefix, limit=limit, **extra)
        except RunningSourceError as exc:
            errors.append(f"{name}: {exc}")
            continue
        except Exception as exc:  # 只读查询不允许把查询工具本身拖垮
            errors.append(f"{name} read failed: {type(exc).__name__}")
            continue
        ok_sources.append(name)
        for item in found:
            key = (str(item.get("source") or name), str(item.get("task_id") or ""))
            if key in seen:
                continue
            seen.add(key)
            items.append(item)
    return items[:limit], ok_sources, errors
