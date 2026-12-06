"""NB 进程内本机管理接口：Unix socket ＋ Starlette/uvicorn，不开 TCP 端口。

设计约束：

- socket 路径由数据目录派生（``<data_dir>/admin.sock``），目录 0700、socket 0600，
  只允许本机同用户访问；不监听任何 TCP 端口。
- 本模块只做协议适配：不打开 SQLite、不碰 qdrant、不加载嵌入模型。所有查询与
  变更都调用注入的 service 门面，变更由 service 收进同一写队列，管理面无第二写者。
- 服务器跑在调用方（NB 主循环）的事件循环里，并刻意不接管进程信号，
  避免抢掉 NoneBot 自己的 SIGTERM/SIGINT 处理。

service 契约（由 ``memory/service.py`` 实现）：方法可以返回
awaitable，也可以同步返回；缺省返回 ``None`` 视作“未找到”。同步方法会在 NB
事件循环里直接执行，所以慢操作（重建索引、backfill、嵌入）必须实现成 async，
避免卡住聊天循环。

============================  ==============================================
方法                          参数与返回
============================  ==============================================
``status()``                  dict：facts/jobs/cursor/model/index 概览
``search(query, *, scope,     召回结果列表（字段同 ``memory/recall.py`` 的
 limit)``                     ``RecalledFact``：fact_id/text/subject_name/
                              subject_id/happened_at/source_refs 等）
``show(fact_id)``             ``{"fact": {...}, "sources": [...], "index": {...}}``
``correct(fact_id, *, text,   ``{"fact_id", "revision", "status", "superseded"}``
 sources, note)``
``retract(fact_id, *,         ``{"fact_id", "status": "retracted"}``
 reason)``
``delete(fact_id)``           ``{"fact_id", "deleted", "index_deleted"}``
``reindex()``                 ``{"state", "scope_mode", "active_version",
                              "previous_version"}``（全量重建后切换活动版本；
                              不接受 scope 参数，局部重建会丢其他 scope 的向量）
``backfill(*, dry_run)``      ``{"dry_run", "scanned", "accepted", "excluded",
                              "quarantined", "by_reason"}``
``maintain(op, *, dry_run,    巡检／备份／从权威库全量重建结果
 label)``
============================  ==============================================

错误：service 抛 ``MemoryAdminError`` 时按其 code/status/消息返回；``ValueError``
映射 400，``LookupError`` 映射 404，其余异常一律 500 且只回固定文案，绝不把异常原文（可能含凭据或正文）
写进响应或日志。

HTTP 形状：成功 ``{"ok": true, "data": ...}``；失败
``{"ok": false, "error": {"code": ..., "message": ...}}``。删除、重建与
backfill 的 apply 在协议层也要求 ``"confirm": true``，不只是 CLI 的确认。
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import inspect
import json
import logging
import os
import socket
import stat
from datetime import date, datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

__all__ = [
    "AdminServer",
    "MemoryAdminError",
    "admin_socket_path",
    "build_app",
]

logger = logging.getLogger(__name__)

SOCKET_NAME = "admin.sock"
# Linux sun_path 上限 108 字节（含结尾 NUL）；留出余量给路径拼接。
MAX_SOCKET_PATH_BYTES = 100
START_TIMEOUT_SECONDS = 10.0
MAX_LIMIT = 50
MAX_QUERY_CHARS = 500
MAX_TEXT_CHARS = 4000
MAX_NOTE_CHARS = 500
MAX_SCOPE_CHARS = 200
SERVICE_NAME = "agent-memory-admin"


class MemoryAdminError(Exception):
    """管理面可安全外露的错误：code 稳定，message 由代码作者掌握。"""

    status_by_code = {
        "invalid_request": 400,
        "confirmation_required": 400,
        "socket_path_too_long": 400,
        "not_found": 404,
        "conflict": 409,
        "unavailable": 503,
        "internal_error": 500,
    }

    def __init__(self, code: str, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status if status is not None else self.status_by_code.get(code, 500)


def admin_socket_path(data_dir: Path | str) -> Path:
    """由数据目录派生 socket 路径；过长时立刻失败而不是留待 bind 报不可读错误。"""
    path = Path(data_dir) / SOCKET_NAME
    if len(os.fsencode(str(path))) > MAX_SOCKET_PATH_BYTES:
        raise MemoryAdminError(
            "socket_path_too_long",
            f"管理 socket 路径过长（上限 {MAX_SOCKET_PATH_BYTES} 字节）：{path}",
        )
    return path


# --------------------------------------------------------------------------- #
# 响应形状
# --------------------------------------------------------------------------- #
def _jsonable(value: Any) -> Any:
    """把 service 可能返回的 dataclass／枚举／时间转成 JSON 原生值。"""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _jsonable(getattr(value, item.name))
            for item in dataclasses.fields(value)
        }
    return str(value)


def _ok(data: Any, *, status: int = 200) -> JSONResponse:
    return JSONResponse({"ok": True, "data": _jsonable(data)}, status_code=status)


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"ok": False, "error": {"code": code, "message": message}}, status_code=status
    )


def _invalid(message: str) -> MemoryAdminError:
    return MemoryAdminError("invalid_request", message)


def _confirm_required(action: str) -> MemoryAdminError:
    return MemoryAdminError(
        "confirmation_required",
        f"{action} 需要明确确认：请求体必须带 \"confirm\": true",
    )


# --------------------------------------------------------------------------- #
# 请求体校验
# --------------------------------------------------------------------------- #
async def _payload(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _invalid("请求体不是合法 JSON") from exc
    if not isinstance(parsed, dict):
        raise _invalid("请求体必须是 JSON 对象")
    return parsed


def _required_text(payload: dict[str, Any], key: str, *, max_chars: int) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"缺少 {key}（非空字符串）")
    text = value.strip()
    if len(text) > max_chars:
        raise _invalid(f"{key} 超长（上限 {max_chars} 字符）")
    return text


def _optional_text(payload: dict[str, Any], key: str, *, max_chars: int) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid(f"{key} 必须是字符串")
    text = value.strip()
    if not text:
        return None
    if len(text) > max_chars:
        raise _invalid(f"{key} 超长（上限 {max_chars} 字符）")
    return text


def _sources(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise _invalid("sources 必须是非空数组")
    cleaned: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise _invalid("sources 每项必须是对象")
        message_id = item.get("message_id")
        if not isinstance(message_id, str) or not message_id.strip():
            raise _invalid("sources 每项必须带非空 message_id")
        entry: dict[str, Any] = {"message_id": message_id.strip()}
        for extra in ("scope", "session_id", "quoted_text", "speaker_id", "source_kind"):
            if extra in item:
                entry[extra] = item[extra]
        cleaned.append(entry)
    return cleaned


def _confirmed(payload: dict[str, Any], action: str) -> None:
    if payload.get("confirm") is not True:
        raise _confirm_required(action)


def _limit(request: Request) -> int:
    raw = request.query_params.get("limit")
    if raw is None or raw == "":
        return 5
    try:
        limit = int(raw)
    except ValueError as exc:
        raise _invalid("limit 必须是 1..%d 的整数" % MAX_LIMIT) from exc
    if limit < 1 or limit > MAX_LIMIT:
        raise _invalid("limit 必须是 1..%d 的整数" % MAX_LIMIT)
    return limit


def _scope(request: Request) -> str | None:
    raw = request.query_params.get("scope")
    if raw is None:
        return None
    scope = raw.strip()
    if not scope:
        return None
    if len(scope) > MAX_SCOPE_CHARS:
        raise _invalid(f"scope 超长（上限 {MAX_SCOPE_CHARS} 字符）")
    return scope


def _fact_id(request: Request) -> str:
    fact_id = str(request.path_params.get("fact_id") or "").strip()
    if not fact_id or len(fact_id) > 200:
        raise _invalid("fact_id 非法")
    return fact_id


# --------------------------------------------------------------------------- #
# service 调用与错误映射
# --------------------------------------------------------------------------- #
async def _call(service: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(service, name)(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _guarded(
    handler: Callable[[Request], Awaitable[JSONResponse]],
) -> Callable[[Request], Awaitable[JSONResponse]]:
    """统一错误映射：外露消息只来自代码常量或 MemoryAdminError。"""

    async def wrapper(request: Request) -> JSONResponse:
        try:
            return await handler(request)
        except MemoryAdminError as exc:
            return _err(exc.status, exc.code, exc.message)
        except LookupError:
            return _err(404, "not_found", "未找到对应事实")
        except ValueError:
            return _err(400, "invalid_request", "请求参数无效")
        except Exception as exc:  # noqa: BLE001 - 管理面绝不能把异常原文外露
            logger.error(
                "管理接口 %s %s 失败：%s", request.method, request.url.path, type(exc).__name__
            )
            return _err(500, "internal_error", "内部错误，详见 NoneBot 日志")

    wrapper.__name__ = getattr(handler, "__name__", "handler")
    return wrapper


# --------------------------------------------------------------------------- #
# ASGI 应用
# --------------------------------------------------------------------------- #
def build_app(service: Any, *, socket_path: Path | None = None) -> Starlette:
    """把 service 门面暴露成管理 HTTP 接口（只应挂在 Unix socket 上）。"""

    socket_label = str(socket_path) if socket_path is not None else ""

    @_guarded
    async def health(request: Request) -> JSONResponse:
        return _ok(
            {
                "service": SERVICE_NAME,
                "transport": "unix",
                "socket": socket_label,
                "pid": os.getpid(),
            }
        )

    @_guarded
    async def status(request: Request) -> JSONResponse:
        return _ok(await _call(service, "status"))

    @_guarded
    async def search(request: Request) -> JSONResponse:
        query = (request.query_params.get("query") or "").strip()
        if not query:
            raise _invalid("search 需要非空 query")
        if len(query) > MAX_QUERY_CHARS:
            raise _invalid(f"query 超长（上限 {MAX_QUERY_CHARS} 字符）")
        scope = _scope(request)
        limit = _limit(request)
        return _ok(await _call(service, "search", query, scope=scope, limit=limit))

    @_guarded
    async def show(request: Request) -> JSONResponse:
        fact_id = _fact_id(request)
        data = await _call(service, "show", fact_id)
        if data is None:
            raise MemoryAdminError("not_found", f"未找到事实：{fact_id}")
        return _ok(data)

    @_guarded
    async def correct(request: Request) -> JSONResponse:
        fact_id = _fact_id(request)
        payload = await _payload(request)
        text = _required_text(payload, "text", max_chars=MAX_TEXT_CHARS)
        sources = _sources(payload.get("sources"))
        note = _optional_text(payload, "note", max_chars=MAX_NOTE_CHARS)
        data = await _call(service, "correct", fact_id, text=text, sources=sources, note=note)
        if data is None:
            raise MemoryAdminError("not_found", f"未找到事实：{fact_id}")
        return _ok(data)

    @_guarded
    async def retract(request: Request) -> JSONResponse:
        fact_id = _fact_id(request)
        payload = await _payload(request)
        reason = _optional_text(payload, "reason", max_chars=MAX_NOTE_CHARS)
        data = await _call(service, "retract", fact_id, reason=reason)
        if data is None:
            raise MemoryAdminError("not_found", f"未找到事实：{fact_id}")
        return _ok(data)

    @_guarded
    async def delete(request: Request) -> JSONResponse:
        fact_id = _fact_id(request)
        payload = await _payload(request)
        _confirmed(payload, "delete")
        data = await _call(service, "delete", fact_id)
        if data is None:
            raise MemoryAdminError("not_found", f"未找到事实：{fact_id}")
        return _ok(data)

    @_guarded
    async def reindex(request: Request) -> JSONResponse:
        payload = await _payload(request)
        _confirmed(payload, "reindex")
        if "scope" in payload:
            # 局部重建会整集合切换后丢掉其他 scope 的向量（集成复审实测），
            # 这里显式拒绝而不是静默忽略：调用方必须知道"重建是全量的"。
            raise _invalid("reindex 只支持全量重建，不再接受 scope 参数")
        return _ok(await _call(service, "reindex"))

    @_guarded
    async def backfill(request: Request) -> JSONResponse:
        payload = await _payload(request)
        has_dry = "dry_run" in payload
        has_apply = "apply" in payload
        if has_dry and has_apply:
            raise _invalid("backfill 只能给 dry_run 或 apply 之一")
        if not has_dry and not has_apply:
            raise _invalid("backfill 需要 dry_run 或 apply")
        if has_dry:
            if not isinstance(payload["dry_run"], bool):
                raise _invalid("dry_run 必须是布尔值")
            dry_run = payload["dry_run"]
        else:
            if not isinstance(payload["apply"], bool):
                raise _invalid("apply 必须是布尔值")
            dry_run = not payload["apply"]
        if not dry_run:
            _confirmed(payload, "backfill --apply")
        return _ok(await _call(service, "backfill", dry_run=dry_run))

    @_guarded
    async def maintenance(request: Request) -> JSONResponse:
        """维护入口：inspect 只读；backup／rebuild 的非 dry-run 需要显式确认。"""
        payload = await _payload(request)
        op = str(payload.get("op") or "").strip().lower()
        if op not in {"inspect", "backup", "rebuild"}:
            raise _invalid("op 必须是 inspect／backup／rebuild")
        dry_run = payload.get("dry_run", False)
        if not isinstance(dry_run, bool):
            raise _invalid("dry_run 必须是布尔值")
        label = payload.get("label", "")
        if not isinstance(label, str):
            raise _invalid("label 必须是字符串")
        if not dry_run and op in {"backup", "rebuild"}:
            _confirmed(payload, f"maintenance {op}")
        return _ok(await _call(service, "maintain", op, dry_run=dry_run, label=label))

    routes = [
        Route("/v1/health", health, methods=["GET"]),
        Route("/v1/status", status, methods=["GET"]),
        Route("/v1/search", search, methods=["GET"]),
        Route("/v1/facts/{fact_id}", show, methods=["GET"]),
        Route("/v1/facts/{fact_id}/correct", correct, methods=["POST"]),
        Route("/v1/facts/{fact_id}/retract", retract, methods=["POST"]),
        Route("/v1/facts/{fact_id}/delete", delete, methods=["POST"]),
        Route("/v1/reindex", reindex, methods=["POST"]),
        Route("/v1/backfill", backfill, methods=["POST"]),
        Route("/v1/maintenance", maintenance, methods=["POST"]),
    ]

    async def on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 405:
            return _err(405, "method_not_allowed", "方法不被允许")
        if exc.status_code == 404:
            return _err(404, "not_found", "未知路径")
        return _err(exc.status_code, "invalid_request", "请求被拒绝")

    app = Starlette(routes=routes)
    app.add_exception_handler(StarletteHTTPException, on_http_error)
    return app


# --------------------------------------------------------------------------- #
# 服务器
# --------------------------------------------------------------------------- #
class _SignalIsolatedServer(uvicorn.Server):
    """uvicorn 默认在 serve() 里接管 SIGINT/SIGTERM；NB 主循环自己处理，故跳过。"""

    def capture_signals(self):  # type: ignore[override]
        return contextlib.nullcontext()


def _is_live(path: Path) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.2)
    try:
        probe.connect(str(path))
    except OSError:
        return False
    finally:
        probe.close()
    return True


def _bind_private(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    previous = os.umask(0o177)
    try:
        sock.bind(str(path))
    except OSError:
        sock.close()
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    finally:
        os.umask(previous)
    os.chmod(path, 0o600)
    sock.listen(64)
    sock.setblocking(False)
    return sock


class AdminServer:
    """在调用方事件循环里托管管理接口。"""

    def __init__(
        self, service: Any, data_dir: Path | str, *, socket_path: Path | str | None = None
    ) -> None:
        self.service = service
        self.data_dir = Path(data_dir)
        self.path = (
            admin_socket_path(self.data_dir)
            if socket_path is None
            else Path(socket_path)
        )
        self.started = False
        self.bound_socket: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[Any] | None = None

    async def start(self) -> Path:
        if self._task is not None:
            raise RuntimeError(f"管理接口已启动：{self.path}")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.data_dir, 0o700)
        if self.path.exists():
            if not stat.S_ISSOCK(self.path.stat().st_mode):
                raise RuntimeError(f"管理 socket 路径被非 socket 文件占用：{self.path}")
            if _is_live(self.path):
                raise RuntimeError(f"管理接口已在运行：{self.path}")
            self.path.unlink()

        sock = _bind_private(self.path)
        config = uvicorn.Config(
            build_app(self.service, socket_path=self.path),
            log_level="warning",
            access_log=False,
            lifespan="off",
            http="h11",
            workers=1,
        )
        server = _SignalIsolatedServer(config)
        self._server = server
        self.bound_socket = sock
        self._task = asyncio.create_task(server.serve(sockets=[sock]), name="memory-admin")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + START_TIMEOUT_SECONDS
        try:
            while not server.started:
                if self._task.done():
                    raise RuntimeError(f"管理接口启动失败：{self._task.exception()}")
                if loop.time() > deadline:
                    raise RuntimeError("管理接口启动超时")
                await asyncio.sleep(0.005)
        except Exception:
            await self.stop()
            raise
        self.started = True
        return self.path

    async def stop(self) -> None:
        self.started = False
        server, task = self._server, self._task
        self._server, self._task = None, None
        if server is not None:
            server.should_exit = True
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=START_TIMEOUT_SECONDS)
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        if self.bound_socket is not None:
            with contextlib.suppress(OSError):
                self.bound_socket.close()
            self.bound_socket = None
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()
