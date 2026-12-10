#!/usr/bin/env python3
"""超长私聊历史回填：只读 QQ 账本 → 现有 ``MemoryIngestor`` → 现有抽取／嵌入任务。

任务卡 t_c9eb3040 的边界（逐条对应）：

* **只读源库**：账本只以 ``mode=ro`` + ``PRAGMA query_only=ON`` 打开（``QqHistoryReader``）；
  dry-run 既不改源库，也不建／改目标库；
* **复用现有链路**：窗口仍是 ``SummaryPageItem``，入库走 ``MemoryService.ingest_session``，
  幂等靠 ``record_summary`` 的 ``(session_id, summary_row_id)`` 唯一键，断点靠既有
  ``ingestion_cursors``，抽取／嵌入靠既有 ``write_jobs``；本脚本不新建表、不直接写向量；
* **单写者**：``--apply`` 必须显式 ``--yes``，并抢 ``<data-dir>/.backfill-qq.lock``；
  目标目录里若有**活的**管理 socket（NB 正在使用这个记忆目录）就拒绝执行；
* **不外带正文／凭据**：报告只有计数、游标、错误码与哈希标签，没有消息正文、
  没有真实 owner 号；``--json`` 与文本输出同一口径；
* **抽取仍是独立 ACP 任务**：``--apply`` 默认用 ``memory.extract.build_extract_runner``
  （同一 ``run_text_task``／AGY 适配器工厂），不走 HTTP chat、不复用聊天会话。

退出码：0 成功；1 运行期失败；2 用法／确认／写者冲突；3 账本不可用。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时的导入路径
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.acp_sources import source_catalog  # noqa: E402
from nonebot_plugin_harness_acp.memory.qq_history import (  # noqa: E402
    DEFAULT_WINDOW_CHARS,
    DEFAULT_WINDOW_ROWS,
    QQTPC_ADAPTERS,
    QqHistoryError,
    QqHistoryReader,
    QqHistorySource,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_LEDGER = 3

LOCK_NAME = ".backfill-qq.lock"
ADMIN_SOCKET_NAME = "admin.sock"


class BackfillRefused(RuntimeError):
    """前置条件不成立（缺确认、目标目录有活写者等）。"""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _label(scope: str) -> str:
    """逻辑域 → 可回查但不含真实号码的标签。"""
    return "qqtpc:sha256:" + hashlib.sha256(str(scope).encode("utf-8")).hexdigest()[:8]


def _source_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"size": stat.st_size, "mtime": stat.st_mtime, "sha256": digest.hexdigest()}


def read_target_cursor(data_dir: Path | str | None, session_id: str) -> int | None:
    """只读窥视目标库里的既有游标；没有目录／库／表就返回 None（绝不建库）。"""
    if not data_dir:
        return None
    db = Path(data_dir).expanduser() / "facts.db"
    if not db.is_file():
        return None
    con = sqlite3.connect(f"file:{quote(str(db))}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only=ON")
        row = con.execute(
            "SELECT last_row_id FROM ingestion_cursors WHERE session_id = ?", (str(session_id),)
        ).fetchone()
        return None if row is None else int(row[0])
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _admin_socket_is_live(data_dir: Path) -> bool:
    """目标记忆目录是否仍被一个活的 NB 管理面持有。"""
    path = data_dir / ADMIN_SOCKET_NAME
    if not path.exists():
        return False
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()


class _Lock:
    def __init__(self, path: Path, fd: int) -> None:
        self._path = path
        self._fd = fd

    def release(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass


def acquire_lock(data_dir: Path) -> _Lock:
    """单写者声明：同一目标目录同时只允许一个回填进程。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / LOCK_NAME
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise BackfillRefused("target_locked") from exc
    os.write(fd, f"pid={os.getpid()} at={int(time.time())}".encode())
    return _Lock(path, fd)


def _job_report(store: Any) -> dict[str, Any]:
    """任务分布与失败原因（只出错误码，不出正文）。"""
    jobs = store.list_jobs()
    by_status: dict[str, int] = {}
    by_code: dict[str, int] = {}
    for job in jobs:
        status = job.status.value if hasattr(job.status, "value") else str(job.status)
        by_status[status] = by_status.get(status, 0) + 1
        if job.last_error_code:
            by_code[str(job.last_error_code)] = by_code.get(str(job.last_error_code), 0) + 1
    return {
        "total": len(jobs),
        "by_status": dict(sorted(by_status.items())),
        "failure_codes": dict(sorted(by_code.items())),
    }


def _fact_report(store: Any) -> dict[str, Any]:
    stats = store.stats()
    return {
        "active": stats.active,
        "quarantined": stats.quarantined,
        "retracted": stats.retracted,
        "indexed": stats.indexed,
        "summaries": stats.summaries,
    }


def _summaries_report(store: Any, session_id: str) -> dict[str, Any]:
    """本命名空间的摘要分布（分页读，不一次拉全库）。"""
    by_status: dict[str, int] = {}
    total = 0
    cursor: int | None = None
    for _ in range(10_000):
        page = store.list_summaries(session_id, after_row_id=cursor, limit=500)
        for row in page.items:
            total += 1
            status = row.extract_status.value if hasattr(row.extract_status, "value") else str(
                row.extract_status
            )
            by_status[status] = by_status.get(status, 0) + 1
        if not page.has_more:
            break
        cursor = page.next_row_id
    return {"total": total, "by_status": dict(sorted(by_status.items()))}


def _build_source(args: argparse.Namespace) -> QqHistorySource:
    adapters = tuple(args.adapter) if args.adapter else QQTPC_ADAPTERS
    reader = QqHistoryReader(Path(args.source_db).expanduser())
    return QqHistorySource(
        reader,
        owner=str(args.owner),
        adapters=adapters,
        max_chars=int(args.window_chars),
        max_rows=int(args.window_rows),
    )


# --------------------------------------------------------------------------- #
# dry-run
# --------------------------------------------------------------------------- #
def dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """只读预演：源库与目标库都不写，报告只有计数与游标。"""
    source_path = Path(args.source_db).expanduser()
    source = _build_source(args)
    try:
        before = _source_fingerprint(source_path)
        total = source.scan()
        cursor = read_target_cursor(args.data_dir, source.session_id)
        remaining = source.scan(since_row_id=cursor) if cursor else dict(total)
        report = {
            "mode": "dry-run",
            "wrote_source": False,
            "wrote_target": False,
            "session_id": source.session_id,
            "logical_scope_label": _label(source.logical_scope),
            "adapters": list(source.adapters),
            "window_chars": source.max_chars,
            "window_rows": source.max_rows,
            "source": {
                "path": str(source_path),
                "size": before["size"],
                "sha256": before["sha256"],
                "unchanged": before == _source_fingerprint(source_path),
            },
            "total": total,
            "cursor_before": cursor,
            "remaining": remaining,
            "cost": {
                "extract_calls": remaining["windows"],
                "input_chars": remaining["chars"],
                "note": "一次窗口一次独立抽取调用；嵌入调用数取决于抽取出的事实条数。",
            },
        }
        return report
    finally:
        source.close()


# --------------------------------------------------------------------------- #
# apply
# --------------------------------------------------------------------------- #
def _default_runner_factory(model: str = "", timeout: float = 45.0) -> Callable[..., Any]:
    """返回**工厂**（不是跑一次）：生产同一 ``build_extract_runner``。

    离线进程里没有任何 NoneBot 应用，``build_extract_runner`` 需要的只是启动配置：
    这里按 ``tests/_bootstrap.py`` 的既有做法 ``nonebot.init()``（只装配配置，不启动
    服务、不连 QQ），再从环境变量读取 ``AGENT_ACP_*``。抽取仍是同一条
    ``run_text_task`` 路径与同一个 AGY 适配器工厂，不走 HTTP chat。

    ``model``／``timeout`` 只为兼容调用方签名；真正的取值由 ``MemoryService`` 用它
    自己的配置在调用返回值时传入（``extract_model``／``extract_timeout``）。
    """
    import nonebot  # noqa: PLC0415 - 只有真实 apply 才需要

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()
    from nonebot_plugin_harness_acp.config import plugin_config  # noqa: PLC0415
    from nonebot_plugin_harness_acp.memory.extract import build_extract_runner  # noqa: PLC0415

    if getattr(plugin_config, "agent_acp_backend", "") != "agy_stdio":
        return build_extract_runner

    # AGY 与别的后端走同一条 ``build_extract_runner``（独立 ACP 会话 + 纯 JSON）：抽取
    # 回复不需要 § 信封，适配器在没有 ``on_unit`` 订阅时也不做 § 校验。此前为了绕开
    # 旧 ``text_units`` 而加的 § 包装已经从提示词和回复处理里删掉。
    return build_extract_runner


async def _apply_async(
    args: argparse.Namespace,
    source: QqHistorySource,
    reader: QqHistoryReader,
    *,
    runner_factory: Callable[..., Any] | None,
    store: Any,
    index: Any,
    embedding: Any,
    extractor: Any,
) -> dict[str, Any]:
    from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig

    data_dir = Path(args.data_dir).expanduser()
    extract_timeout = float(args.extract_timeout)
    # 抽取是一次独立 ACP 轮：写队列与恢复窗口都必须比它更宽，否则会把
    # “还在正常跑”的抽取当成超时（离线回填没有聊天延迟约束，放宽是安全的）。
    write_timeout = max(30.0, extract_timeout + 60.0)
    config = MemoryServiceConfig(
        enabled=True,
        data_dir=data_dir,
        ingest_page_limit=int(args.window_rows),
        extract_model=str(args.extract_model or ""),
        extract_timeout=extract_timeout,
        write_timeout=write_timeout,
        recovery_timeout=write_timeout,
        admin_enabled=False,
    )
    service = MemoryService(
        config, store=store, index=index, embedding=embedding, extractor=extractor
    )
    started = time.monotonic()
    windows = 0
    created = duplicates = rewritten = 0
    try:
        await service.start(
            extract_runner_factory=runner_factory,
            source_resolver=lambda refs, scope: source_catalog(reader, refs, scope),
        )
        limit = int(args.max_windows or 0)
        while limit <= 0 or windows < limit:
            report = await service.ingest_session(
                source.session_id,
                logical_scope=source.logical_scope,
                source=source,
                limit_pages=1,
            )
            if report.pulled == 0:
                break
            windows += 1
            created += report.created
            duplicates += report.duplicates
            rewritten += report.rewritten
        drained = await service.drain_jobs(rounds=50, limit=16)
        cursor_row = service.store.get_cursor(source.session_id)
        result = {
            "mode": "apply",
            "session_id": source.session_id,
            "logical_scope_label": _label(source.logical_scope),
            "windows_processed": windows,
            "window_limit": limit or None,
            "summaries": {
                "created": created,
                "duplicates": duplicates,
                "rewritten": rewritten,
                **_summaries_report(service.store, source.session_id),
            },
            "jobs": _job_report(service.store),
            "drained": drained,
            "facts": _fact_report(service.store),
            "cursor_after": None if cursor_row is None else {
                "last_row_id": cursor_row.last_row_id,
                "scope_label": _label(cursor_row.logical_scope),
            },
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        return result
    finally:
        await service.stop()


def apply(
    args: argparse.Namespace,
    *,
    runner_factory: Callable[..., Any] | None = None,
    store: Any = None,
    index: Any = None,
    embedding: Any = None,
    extractor: Any = None,
) -> dict[str, Any]:
    """显式 apply：确认 + 单写者 + 现有服务链路；返回计数报告。"""
    if not args.apply:
        raise BackfillRefused("apply_flag_required")
    if not args.yes:
        raise BackfillRefused("confirmation_required")
    if not str(args.data_dir or "").strip():
        raise BackfillRefused("data_dir_required")
    data_dir = Path(args.data_dir).expanduser()
    if _admin_socket_is_live(data_dir):
        raise BackfillRefused("target_busy")
    source = _build_source(args)
    try:
        lock = acquire_lock(data_dir)
        try:
            if runner_factory is None and extractor is None:
                runner_factory = _default_runner_factory()
            return asyncio.run(
                _apply_async(
                    args,
                    source,
                    source.reader,
                    runner_factory=runner_factory,
                    store=store,
                    index=index,
                    embedding=embedding,
                    extractor=extractor,
                )
            )
        finally:
            lock.release()
    finally:
        source.close()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="超长私聊历史回填（默认 dry-run；--apply 需显式 --yes）"
    )
    parser.add_argument("--source-db", required=True, help="QQ 权威消息账本（只读打开）")
    parser.add_argument("--owner", required=True, help="目标私聊 owner（真实 QQ 号，只在入参里）")
    parser.add_argument(
        "--adapter", action="append", default=None,
        help=f"参与合并的 adapter（可重复；缺省 {','.join(QQTPC_ADAPTERS)}）",
    )
    parser.add_argument("--data-dir", default="", help="目标记忆目录（apply 必填）")
    parser.add_argument("--window-chars", type=int, default=DEFAULT_WINDOW_CHARS)
    parser.add_argument("--window-rows", type=int, default=DEFAULT_WINDOW_ROWS)
    parser.add_argument("--max-windows", type=int, default=0, help="限量试点：只处理前 N 窗（0=全部）")
    parser.add_argument("--extract-model", default="", help="独立抽取任务使用的模型（空=对端缺省）")
    parser.add_argument("--extract-timeout", type=float, default=45.0)
    parser.add_argument("--apply", action="store_true", help="真正写入目标记忆库")
    parser.add_argument("--yes", action="store_true", help="确认执行 --apply")
    parser.add_argument("--json", action="store_true", help="输出 JSON 报告")
    parser.add_argument("--report", default="", help="把 JSON 报告另存到该路径")
    return parser


def _render(report: Mapping[str, Any]) -> str:
    if report.get("mode") == "dry-run":
        total = report["total"]
        remaining = report["remaining"]
        return "\n".join([
            "回填 dry-run（只读）",
            f"- 命名空间：{report['session_id']}；逻辑域：{report['logical_scope_label']}",
            f"- adapter：{','.join(report['adapters'])}；窗口：{report['window_chars']} 字符 / {report['window_rows']} 行",
            f"- 源库：{report['source']['size']} 字节；sha256={report['source']['sha256'][:16]}…；未被修改={report['source']['unchanged']}",
            f"- 全量窗口：{total['windows']}；行：{total['rows']}；渲染字符：{total['chars']}；媒体引用：{total['media_refs']}",
            f"- 角色：{total['by_role']}；驱动：{total['by_adapter']}",
            f"- 目标游标：{report['cursor_before']}；剩余窗口：{remaining['windows']}；剩余字符：{remaining['chars']}",
            f"- 预计抽取调用：{report['cost']['extract_calls']}",
            "- 未写源库、未写目标库、未调模型。",
        ])
    return "\n".join([
        "回填 apply 完成",
        f"- 命名空间：{report['session_id']}；逻辑域：{report['logical_scope_label']}",
        f"- 处理窗口：{report['windows_processed']}（上限 {report['window_limit'] or '不限'}）；耗时 {report['elapsed_seconds']}s",
        f"- 摘要：{report['summaries']}",
        f"- 任务：{report['jobs']['by_status']}；失败原因：{report['jobs']['failure_codes'] or '（无）'}",
        f"- 事实：{report['facts']}",
        f"- 游标：{report['cursor_after']}",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.apply:
            report = apply(args)
        else:
            report = dry_run(args)
    except QqHistoryError as exc:
        print(f"账本不可用：{exc.code}", file=sys.stderr)
        return EXIT_LEDGER
    except BackfillRefused as exc:
        print(f"拒绝执行：{exc.code}", file=sys.stderr)
        return EXIT_USAGE
    except TimeoutError as exc:
        print(f"回填失败：{type(exc).__name__}", file=sys.stderr)
        return EXIT_FAILED
    except (ValueError, OSError) as exc:
        print(f"用法或环境错误：{type(exc).__name__}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - CLI 只回错误类型，不回正文
        print(f"回填失败：{type(exc).__name__}", file=sys.stderr)
        return EXIT_FAILED

    if args.report:
        path = Path(args.report).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else _render(report))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
