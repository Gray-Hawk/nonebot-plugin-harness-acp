"""独立控制台客户端 ``agent-memory``：本机管理接口的轻量前端。

只做参数解析、Unix socket 请求与输出整形：

- 不直接打开 SQLite/Qdrant，也不 import 嵌入模型（``qdrant_edge``、
  ``fastembed`` 等一律懒加载）；
- 变更类命令 delete / reindex / backfill --apply 及非 --dry-run 的 maintain --op backup|rebuild 必须 ``--yes`` 或交互确认；
- 输出只含事实、来源与状态等必要字段，``--json`` 也会抹掉疑似凭据字段。

退出码：0 成功；1 管理接口返回错误；2 用法错误或缺少确认；3 管理接口未运行。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

__all__ = [
    "EXIT_OK",
    "EXIT_REMOTE_ERROR",
    "EXIT_UNAVAILABLE",
    "EXIT_USAGE",
    "build_parser",
    "default_socket_path",
    "main",
    "redact",
    "resolve_socket_path",
]

EXIT_OK = 0
EXIT_REMOTE_ERROR = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3

SERVICE_NAME = "agent-memory"
PLUGIN_NAME = "nonebot_plugin_harness_acp"
ADMIN_SOCKET_RELATIVE = Path("memory") / "long_term" / "admin.sock"
DEFAULT_TIMEOUT = 10.0

_SENSITIVE_KEY = re.compile(
    r"(token|secret|password|passwd|passphrase|api[_-]?key|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_REDACTED = "***"


class ServiceUnavailable(Exception):
    """管理接口（NB 进程）未运行或 socket 不可达。"""


class MissingDependency(Exception):
    """CLI 运行依赖缺失（例如 httpx），给安装建议而不是 traceback。"""


class ConfirmationRefused(Exception):
    """缺少明确确认，命令未发送到管理接口。"""


class RemoteError(Exception):
    """管理接口返回的错误信封。"""

    def __init__(self, code: str, message: str, *, status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# --------------------------------------------------------------------------- #
# socket 解析
# --------------------------------------------------------------------------- #
def default_socket_path(environ: Mapping[str, str] | None = None) -> Path:
    """按 localstore 的 XDG 约定推导本实例 socket：数据目录下 memory/long_term。"""
    env = os.environ if environ is None else environ
    base = Path(env.get("XDG_DATA_HOME") or "~/.local/share").expanduser()
    return base / "nonebot2" / PLUGIN_NAME / ADMIN_SOCKET_RELATIVE


def resolve_socket_path(
    explicit: str | None, environ: Mapping[str, str] | None = None
) -> Path:
    """优先级：``--socket`` > ``AGENT_MEMORY_SOCKET`` > localstore 缺省。"""
    env = os.environ if environ is None else environ
    if explicit:
        return Path(explicit).expanduser()
    from_env = env.get("AGENT_MEMORY_SOCKET")
    if from_env:
        return Path(from_env).expanduser()
    return default_socket_path(env)


# --------------------------------------------------------------------------- #
# HTTP（走 Unix socket，httpx 懒加载）
# --------------------------------------------------------------------------- #
def _probe_socket(socket_path: Path) -> None:
    """先探活：httpcore 在 UDS 连接失败时不会关闭已建 socket，先自行确认更稳。"""
    if not socket_path.exists():
        raise ServiceUnavailable(f"{socket_path}（socket 不存在）")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(1.0)
    try:
        probe.connect(str(socket_path))
    except OSError as exc:
        raise ServiceUnavailable(f"{socket_path}（socket 存在但无人监听）") from exc
    finally:
        probe.close()


def _request(
    method: str,
    path: str,
    *,
    socket_path: Path,
    payload: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    # 先探活：NB 未运行时连 HTTP 栈都不需要，错误也更直接。
    _probe_socket(socket_path)
    try:
        import httpx  # noqa: PLC0415 - --help 与参数错误不应拉入 HTTP 栈
    except ImportError as exc:
        raise MissingDependency(
            "缺少运行依赖 httpx（CLI 通过 HTTP 客户端访问本机管理接口），"
            "请重新安装本插件包：pip install 'nonebot-plugin-harness-acp'"
        ) from exc
    transport = httpx.HTTPTransport(uds=str(socket_path))
    try:
        with httpx.Client(
            transport=transport, base_url="http://agent-memory", timeout=timeout
        ) as client:
            response = client.request(method, path, json=payload)
    except (httpx.ConnectError, httpx.ConnectTimeout, OSError) as exc:
        raise ServiceUnavailable(str(socket_path)) from exc
    except httpx.HTTPError as exc:
        raise RemoteError("transport_error", f"管理接口请求失败：{type(exc).__name__}") from exc

    try:
        body = response.json()
    except ValueError as exc:
        raise RemoteError(
            "bad_response", f"管理接口返回非 JSON（HTTP {response.status_code}）"
        ) from exc
    if not isinstance(body, dict) or "ok" not in body:
        raise RemoteError("bad_response", "管理接口返回了未知的响应结构")
    if not body.get("ok"):
        error = body.get("error") or {}
        raise RemoteError(
            str(error.get("code") or "unknown"),
            str(error.get("message") or "管理接口返回错误"),
            status=response.status_code,
        )
    return body.get("data")


# --------------------------------------------------------------------------- #
# 输出整形
# --------------------------------------------------------------------------- #
def redact(value: Any) -> Any:
    """递归抹掉疑似凭据字段：CLI 输出不承载任何密钥。"""
    if isinstance(value, Mapping):
        return {
            key: (_REDACTED if _SENSITIVE_KEY.search(str(key)) else redact(item))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def _join(values: Sequence[Any], sep: str = "、") -> str:
    return sep.join(str(item) for item in values if item not in (None, ""))


def _section_value(
    data: Mapping[str, Any], section: str, field: str, *, flat: Sequence[str] = ()
) -> Any:
    """优先读嵌套快照（``facts.active``），其次读 store 的扁平字段（``pending_jobs``）。"""
    sub = data.get(section)
    if isinstance(sub, Mapping) and field in sub:
        return sub.get(field)
    for key in (field, *flat):
        if key in data:
            return data.get(key)
    return None


def _render_status(data: Mapping[str, Any]) -> list[str]:
    """状态渲染：兼容管理面的嵌套快照与 store 的扁平统计两种形状。"""
    active = _section_value(data, "facts", "active") or 0
    quarantined = _section_value(data, "facts", "quarantined") or 0
    retracted = _section_value(data, "facts", "retracted") or 0
    total = _section_value(data, "facts", "total")
    if total is None:
        total = active + quarantined + retracted
    lines = [
        f"事实: {total}（active {active} / quarantined {quarantined} / retracted {retracted}）",
        "待处理任务: {}（失败 {}）".format(
            _section_value(data, "jobs", "pending", flat=("pending_jobs",)) or 0,
            _section_value(data, "jobs", "failed", flat=("failed_jobs",)) or 0,
        ),
    ]

    cursor = data.get("cursor")
    if isinstance(cursor, Mapping) and cursor:
        lines.append(
            "最后摘要游标: {}#{}".format(
                cursor.get("session_id", "-"), cursor.get("last_summary_row_id", "-")
            )
        )
    elif data.get("summaries") is not None or data.get("cursors") is not None:
        lines.append(
            "摘要: {} 条（游标 {} 个）".format(
                data.get("summaries", 0), data.get("cursors", 0)
            )
        )

    fingerprint = _section_value(
        data, "model", "fingerprint", flat=("model_fingerprint", "embedding_fingerprint")
    )
    if fingerprint:
        ready = _section_value(data, "model", "ready", flat=("model_ready",))
        suffix = "" if ready is None else ("（就绪）" if ready else "（未就绪）")
        lines.append(f"模型指纹: {fingerprint}{suffix}")

    index_state = _section_value(
        data, "index", "state", flat=("index_state", "index_status")
    )
    if index_state:
        version = _section_value(data, "index", "version", flat=("index_version",))
        suffix = "" if version in (None, "") else f"（版本 {version}）"
        lines.append(f"索引: {index_state}{suffix}")
    elif data.get("indexed") is not None:
        lines.append(f"索引: 已索引 {data.get('indexed')} 条")

    if data.get("data_dir"):
        lines.append(f"数据目录: {data['data_dir']}")
    if data.get("socket"):
        lines.append(f"管理 socket: {data['socket']}")
    return lines


def _fact_line(item: Mapping[str, Any]) -> str:
    subject = str(item.get("subject_name") or "").strip()
    text = str(item.get("text") or "").strip()
    head = f"{item.get('fact_id', '-')}  {subject}：{text}" if subject else f"{item.get('fact_id', '-')}  {text}"
    details: list[str] = []
    if item.get("happened_at"):
        details.append(str(item["happened_at"]))
    refs = _join(item.get("source_refs") or [])
    if refs:
        details.append(f"来源 {refs}")
    return head + (f"（{_join(details, '，')}）" if details else "")


def _render_search(data: Any) -> list[str]:
    items = list(data or [])
    if not items:
        return ["没有命中（0 条）"]
    return [f"共 {len(items)} 条"] + [_fact_line(item) for item in items]


def _format_validity(value: Any) -> str:
    """权威库把有效期统一存成 UTC epoch 秒；展示时还原成日期。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return str(value)


def _render_show(data: Mapping[str, Any]) -> list[str]:
    fact = data.get("fact") or {}
    subject = str(fact.get("subject_name") or "").strip()
    text = str(fact.get("text") or "").strip()
    lines = [
        "事实 {}（{}，revision {}）".format(
            fact.get("fact_id", "-"), fact.get("status", "-"), fact.get("revision", "-")
        ),
        f"{subject}：{text}" if subject else text,
    ]
    if fact.get("scope"):
        lines.append(f"scope: {fact['scope']}")
    valid_from = _format_validity(fact.get("valid_from") or "未记")
    valid_to = _format_validity(fact.get("valid_to") or "无截止")
    lines.append(f"有效期: {valid_from} 起（{valid_to}）")
    index = data.get("index") or {}
    if index:
        lines.append("索引: {}（版本 {}）".format(index.get("state", "-"), index.get("version", "-")))
    sources = data.get("sources") or []
    lines.append(f"来源（{len(sources)}）:")
    for source in sources:
        detail: list[str] = []
        if source.get("scope"):
            detail.append(str(source["scope"]))
        if source.get("speaker_id"):
            detail.append(f"speaker={source['speaker_id']}")
        suffix = f"（{_join(detail, '，')}）" if detail else ""
        quoted = str(source.get("quoted_text") or "").strip()
        quote_text = f"“{quoted}”" if quoted else "（无引用原文）"
        lines.append(f"  - {source.get('message_id', '-')}  {quote_text}{suffix}")
    return lines


def _render_correct(data: Mapping[str, Any]) -> list[str]:
    lines = [
        "已纠正 {} → revision {}（状态 {}）".format(
            data.get("fact_id", "-"), data.get("revision", "-"), data.get("status", "-")
        )
    ]
    if data.get("superseded"):
        lines.append("已替代旧版本: " + _join(data["superseded"]))
    return lines


def _render_retract(data: Mapping[str, Any]) -> list[str]:
    return [
        "已撤回 {}（状态 {}）：保留历史记录，已退出自动召回".format(
            data.get("fact_id", "-"), data.get("status", "-")
        )
    ]


def _render_delete(data: Mapping[str, Any]) -> list[str]:
    index_part = "派生索引已同步删除" if data.get("index_deleted") else "派生索引待重建"
    return [f"已删除 {data.get('fact_id', '-')}（{index_part}）"]


def _render_reindex(data: Mapping[str, Any]) -> list[str]:
    mode = "全量" if str(data.get("scope_mode") or "full") == "full" else "局部"
    return [
        "重建完成（{}）：活动版本 {}（原版本 {}）".format(
            mode, data.get("active_version", "-"), data.get("previous_version", "-")
        )
    ]


def _render_backfill(data: Mapping[str, Any]) -> list[str]:
    mode = "dry-run" if data.get("dry_run", True) else "apply"
    lines = [
        "backfill {}：扫描 {}，可入库 {}，排除 {}，隔离 {}".format(
            mode,
            data.get("scanned", 0),
            data.get("accepted", 0),
            data.get("excluded", 0),
            data.get("quarantined", 0),
        )
    ]
    for reason, count in sorted((data.get("by_reason") or {}).items()):
        lines.append(f"  {reason}: {count}")
    if data.get("report_path"):
        lines.append(f"报告: {data['report_path']}")
    return lines


def _render_maintenance(data: Mapping[str, Any]) -> list[str]:
    op = str(data.get("op") or "-")
    status = str(data.get("status") or "-")
    ok = bool(data.get("ok"))
    lines = [f"维护 {op}：{status}（{'成功' if ok else '未成功'}）"]
    if data.get("reason"):
        lines.append(f"  原因: {data['reason']}")
    if op == "inspect":
        generation = data.get("generation") or {}
        coverage = data.get("coverage") or {}
        vectors = data.get("vectors") or {}
        lines.append(
            "  索引代: {}（磁盘 {} 代，缺件 {} 个）".format(
                generation.get("active") or "-",
                len(generation.get("on_disk") or []),
                len(generation.get("missing_files") or []),
            )
        )
        lines.append(
            "  事实: 合格 {}，索引 {}，缺 {}，多余 {}".format(
                coverage.get("eligible_facts"),
                coverage.get("points"),
                coverage.get("missing"),
                coverage.get("stale"),
            )
        )
        lines.append(
            "  探针: {}/{} 命中，原生错误 {}".format(
                vectors.get("hits"), vectors.get("checked"), len(vectors.get("errors") or [])
            )
        )
    elif op == "backup":
        database = data.get("database") or {}
        index = data.get("index") or {}
        lines.append(f"  备份目录: {data.get('root') or '-'}")
        lines.append(
            "  SQLite: quick_check={} sha256={}".format(
                database.get("quick_check"), (database.get("sha256") or "-")[:12]
            )
        )
        lines.append(
            "  索引: {}（{} 文件，{} 点，verified={}）".format(
                index.get("generation") or "-",
                index.get("files"),
                index.get("backup_points"),
                index.get("verified"),
            )
        )
    elif op == "rebuild":
        lines.append(
            "  合格事实 {}，写入 {}，点数 {}".format(
                data.get("eligible_facts"), data.get("written"), data.get("points_after")
            )
        )
        lines.append(
            "  活动代 {}（原 {}），探针 {}/{}，来源完整 {}/{}".format(
                data.get("active_version") or "-",
                data.get("previous_version") or "-",
                (data.get("probe") or {}).get("hits"),
                (data.get("probe") or {}).get("checked"),
                (data.get("sources") or {}).get("complete"),
                (data.get("sources") or {}).get("checked"),
            )
        )
    return lines


_RENDERERS = {
    "status": _render_status,
    "search": _render_search,
    "show": _render_show,
    "correct": _render_correct,
    "retract": _render_retract,
    "delete": _render_delete,
    "reindex": _render_reindex,
    "backfill": _render_backfill,
    "maintain": _render_maintenance,
}


def _emit(command: str, data: Any, *, as_json: bool) -> None:
    if command == "search":
        if data is None:
            data = []
        if not isinstance(data, (list, tuple)):
            raise RemoteError("bad_response", "管理接口返回的数据形状异常（search 需要数组）")
    elif not isinstance(data, Mapping):
        raise RemoteError("bad_response", f"管理接口返回的数据形状异常（{command} 需要对象）")
    if as_json:
        print(json.dumps(redact(data), ensure_ascii=False, indent=2, sort_keys=True))
        return
    renderer = _RENDERERS[command]
    for line in renderer(data):
        print(line)


# --------------------------------------------------------------------------- #
# 确认
# --------------------------------------------------------------------------- #
def _require_confirmation(action: str, summary: str, *, yes: bool) -> None:
    """破坏性动作必须显式确认：--yes 或 TTY 里输入 yes。"""
    if yes:
        return
    stdin = sys.stdin
    interactive = bool(getattr(stdin, "isatty", lambda: False)())
    if not interactive:
        raise ConfirmationRefused(f"拒绝执行：{action} 需要明确确认（非交互环境请加 --yes）")
    print(f"{summary}\n确认执行 {action}？输入 yes 继续：", end="", file=sys.stderr, flush=True)
    answer = input().strip().lower()
    if answer not in {"yes", "y"}:
        raise ConfirmationRefused(f"已取消 {action}，未做任何变更")


# --------------------------------------------------------------------------- #
# 命令分派
# --------------------------------------------------------------------------- #
def _fact_path(fact_id: str, suffix: str = "") -> str:
    return f"/v1/facts/{quote(fact_id, safe='')}{suffix}"


def _dispatch(args: argparse.Namespace, socket_path: Path) -> Any:
    command = args.command
    timeout = float(getattr(args, "timeout", DEFAULT_TIMEOUT))

    if command == "status":
        return _request("GET", "/v1/status", socket_path=socket_path, timeout=timeout)

    if command == "search":
        params = {"query": args.query}
        if getattr(args, "scope", None):
            params["scope"] = args.scope
        if getattr(args, "limit", None):
            params["limit"] = str(args.limit)
        query = "&".join(f"{quote(k, safe='')}={quote(v, safe='')}" for k, v in params.items())
        return _request("GET", f"/v1/search?{query}", socket_path=socket_path, timeout=timeout)

    if command == "show":
        return _request("GET", _fact_path(args.fact_id), socket_path=socket_path, timeout=timeout)

    if command == "correct":
        payload = {
            "text": args.text,
            "sources": [{"message_id": item} for item in args.source],
        }
        if getattr(args, "note", None):
            payload["note"] = args.note
        return _request(
            "POST", _fact_path(args.fact_id, "/correct"), socket_path=socket_path,
            payload=payload, timeout=timeout,
        )

    if command == "retract":
        payload = {"reason": args.reason} if getattr(args, "reason", None) else {}
        return _request(
            "POST", _fact_path(args.fact_id, "/retract"), socket_path=socket_path,
            payload=payload, timeout=timeout,
        )

    if command == "delete":
        _require_confirmation(
            "delete",
            f"将删除事实 {args.fact_id} 及其派生索引：用于明确遗忘，不可恢复。",
            yes=bool(getattr(args, "yes", False)),
        )
        return _request(
            "POST", _fact_path(args.fact_id, "/delete"), socket_path=socket_path,
            payload={"confirm": True}, timeout=timeout,
        )

    if command == "reindex":
        _require_confirmation(
            "reindex",
            "将从 SQLite 全量重建派生索引：新索引就绪后切换活动版本。",
            yes=bool(getattr(args, "yes", False)),
        )
        payload: dict[str, Any] = {"confirm": True}
        return _request("POST", "/v1/reindex", socket_path=socket_path, payload=payload, timeout=timeout)

    if command == "backfill":
        if args.apply:
            _require_confirmation(
                "backfill --apply",
                "将把历史摘要真正写入记忆库（不是预演）。",
                yes=bool(getattr(args, "yes", False)),
            )
            payload = {"apply": True, "confirm": True}
        else:
            payload = {"dry_run": True}
        return _request("POST", "/v1/backfill", socket_path=socket_path, payload=payload, timeout=timeout)

    if command == "maintain":
        op = str(args.op)
        payload = {"op": op, "dry_run": bool(args.dry_run)}
        if getattr(args, "label", ""):
            payload["label"] = str(args.label)
        if not args.dry_run and op in {"backup", "rebuild"}:
            _require_confirmation(
                f"maintenance {op}",
                "将写入新的备份目录并重新打开校验（backup），或从 SQLite 全量重建派生索引并切换活动版本（rebuild）。",
                yes=bool(getattr(args, "yes", False)),
            )
            payload["confirm"] = True
        return _request(
            "POST", "/v1/maintenance", socket_path=socket_path, payload=payload, timeout=timeout
        )

    raise ConfirmationRefused(f"未知命令：{command}")  # pragma: no cover - argparse 已兜住


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def _add_common(parser: argparse.ArgumentParser) -> None:
    # 主解析器与子解析器都注册，配合 SUPPRESS 让选项在命令前后都能写。
    parser.add_argument("--socket", metavar="PATH", default=argparse.SUPPRESS,
                        help="管理接口 Unix socket 路径（缺省按 localstore 数据目录推导）")
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="输出 JSON（凭据字段会被抹掉）")
    parser.add_argument("--timeout", type=float, default=argparse.SUPPRESS,
                        metavar="SECONDS", help=f"请求超时（缺省 {DEFAULT_TIMEOUT:g} 秒）")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=SERVICE_NAME,
        description="本实例 NoneBot 长期记忆的管理客户端（经 Unix socket 访问管理接口）。",
    )
    _add_common(parser)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    status = sub.add_parser("status", help="事实数、任务、游标、模型指纹与索引状态")
    _add_common(status)

    search = sub.add_parser("search", help="按线上过滤与排序检索事实")
    _add_common(search)
    search.add_argument("query", help="查询文本")
    search.add_argument("--scope", metavar="SCOPE", help="限定逻辑 scope")
    search.add_argument("--limit", type=int, default=5, metavar="N", help="最多返回条数（缺省 5）")

    show = sub.add_parser("show", help="显示事实全文、全部来源与索引状态")
    _add_common(show)
    show.add_argument("fact_id", metavar="FACT_ID")

    correct = sub.add_parser("correct", help="提交新文本与来源，生成新 revision 并替代旧事实")
    _add_common(correct)
    correct.add_argument("fact_id", metavar="FACT_ID")
    correct.add_argument("--text", required=True, metavar="TEXT", help="新的原子事实文本")
    correct.add_argument("--source", required=True, action="append", metavar="MESSAGE_ID",
                         help="来源 m:id，可重复")
    correct.add_argument("--note", metavar="NOTE", help="纠正说明（可选）")

    retract = sub.add_parser("retract", help="保留历史记录，立即退出自动召回")
    _add_common(retract)
    retract.add_argument("fact_id", metavar="FACT_ID")
    retract.add_argument("--reason", metavar="REASON", help="撤回原因（可选）")

    delete = sub.add_parser("delete", help="删除权威记录与派生索引（明确遗忘）")
    _add_common(delete)
    delete.add_argument("fact_id", metavar="FACT_ID")
    delete.add_argument("--yes", action="store_true", help="跳过交互确认（非交互环境必需）")

    reindex = sub.add_parser("reindex", help="从 SQLite 全量重建派生索引并切换活动版本")
    _add_common(reindex)
    reindex.add_argument("--yes", action="store_true", help="跳过交互确认（非交互环境必需）")

    backfill = sub.add_parser("backfill", help="历史摘要导入预演或执行")
    _add_common(backfill)
    mode = backfill.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="只预演并报告，不写入")
    mode.add_argument("--apply", action="store_true", help="真正写入（需 --yes 或交互确认）")
    backfill.add_argument("--yes", action="store_true", help="跳过交互确认（--apply 在非交互环境必需）")

    maintain = sub.add_parser(
        "maintain", help="维护：完整性巡检 / 备份 / 从 SQLite 全量重建"
    )
    _add_common(maintain)
    maintain.add_argument(
        "--op",
        required=True,
        choices=["inspect", "backup", "rebuild"],
        help="inspect=只读巡检；backup=SQLite+Edge 备份；rebuild=从权威库全量重建",
    )
    maintain.add_argument(
        "--dry-run", action="store_true", help="只返回计划：不写备份、不切换索引"
    )
    maintain.add_argument("--label", default="", help="备份目录标签（可选）")
    maintain.add_argument(
        "--yes", action="store_true", help="跳过交互确认（非 dry-run 的 backup/rebuild 必需）"
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code or 0)

    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE

    socket_path = resolve_socket_path(getattr(args, "socket", None))
    as_json = bool(getattr(args, "json", False))

    try:
        data = _dispatch(args, socket_path)
        _emit(args.command, data, as_json=as_json)
    except ServiceUnavailable as exc:
        print(
            f"本地记忆管理接口未运行或不可达：{exc}\n"
            "请确认本实例 NoneBot 已启动且长期记忆已启用。",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE
    except MissingDependency as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_REMOTE_ERROR
    except ConfirmationRefused as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except RemoteError as exc:
        print(f"{exc.message}（{exc.code}）", file=sys.stderr)
        return EXIT_USAGE if exc.code == "confirmation_required" else EXIT_REMOTE_ERROR
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130

    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - 控制台入口另见 nonebot_plugin_harness_acp/cli.py
    raise SystemExit(main())
