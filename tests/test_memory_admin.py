"""本机管理接口行为测试（Unix socket＋Starlette/uvicorn）。

被测模块：``memory/admin.py``。测试只用临时目录里的真实 socket 和
``tests/_memory_admin_fakes.py`` 的 mock service：不打开 SQLite，不加载
嵌入模型，不碰 qdrant。真实 service 接线由集成卡负责。
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import socket
import stat
import sys
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "nonebot_plugin_harness_acp" / "memory" / "admin.py"
MODULE_NAME = "nonebot_plugin_harness_acp.memory.admin"


def _load_admin():
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]
    if not MODULE_PATH.is_file():
        raise RuntimeError(f"管理接口模块不存在：{MODULE_PATH}")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - 环境异常
        raise RuntimeError(f"无法为 {MODULE_PATH} 建立模块规格")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


admin = _load_admin()
AdminServer = admin.AdminServer
MemoryAdminError = admin.MemoryAdminError


def _fakes():
    if "tests._memory_admin_fakes" in sys.modules:
        return sys.modules["tests._memory_admin_fakes"]
    path = ROOT / "tests" / "_memory_admin_fakes.py"
    spec = importlib.util.spec_from_file_location("tests._memory_admin_fakes", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tests._memory_admin_fakes"] = module
    spec.loader.exec_module(module)
    return module


fakes = _fakes()
RecordingMemoryAdminService = fakes.RecordingMemoryAdminService
SyncRecordingService = fakes.SyncRecordingService


async def _wait_started(server, timeout=10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not server.started:
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("管理接口未在超时内启动")
        await asyncio.sleep(0.01)


class AdminSocketPathTests(unittest.TestCase):
    def test_socket_path_derived_from_data_dir(self):
        path = admin.admin_socket_path(Path("/tmp/agent-memory-data"))
        self.assertEqual(path, Path("/tmp/agent-memory-data/admin.sock"))

    def test_socket_path_rejects_over_long_path(self):
        with self.assertRaises(MemoryAdminError) as ctx:
            admin.admin_socket_path(Path("/tmp") / ("x" * 200))
        self.assertEqual(ctx.exception.code, "socket_path_too_long")


class AdminServerTestCase(unittest.IsolatedAsyncioTestCase):
    """起一个真实 UDS 上的管理接口，用 httpx 走 socket 请求。"""

    service: object
    server: object

    async def asyncSetUp(self):
        self._tmp = __import__("tempfile").TemporaryDirectory()
        self.data_dir = Path(self._tmp.name) / "long_term"
        self.service = RecordingMemoryAdminService()
        self.server = AdminServer(self.service, self.data_dir)
        self.path = await self.server.start()
        await _wait_started(self.server)
        self._client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(self.path)),
            base_url="http://agent-memory",
        )

    async def asyncTearDown(self):
        await self._client.aclose()
        await self.server.stop()
        self._tmp.cleanup()

    # ---- helpers -----------------------------------------------------
    async def get(self, url, **kw):
        return await self._client.get(url, **kw)

    async def post(self, url, payload=None, **kw):
        return await self._client.post(url, json=payload, **kw)

    def assert_envelope_ok(self, response, status=200):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertTrue(body.get("ok"), body)
        self.assertIn("data", body)
        return body["data"]

    def assert_envelope_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertFalse(body.get("ok"), body)
        self.assertEqual(body["error"]["code"], code, body)
        self.assertIsInstance(body["error"]["message"], str)
        return body["error"]


class AdminAvailabilityTests(AdminServerTestCase):
    async def test_health_reports_local_socket_without_touching_service(self):
        data = self.assert_envelope_ok(await self.get("/v1/health"))
        self.assertEqual(data["service"], "agent-memory-admin")
        self.assertEqual(data["transport"], "unix")
        self.assertEqual(data["socket"], str(self.path))
        self.assertEqual(self.service.call_names, [])

    async def test_socket_path_is_private_unix_socket(self):
        mode = stat.S_IMODE(os.stat(self.path).st_mode)
        self.assertTrue(stat.S_ISSOCK(os.stat(self.path).st_mode))
        self.assertEqual(mode, 0o600, oct(mode))
        dir_mode = stat.S_IMODE(os.stat(self.data_dir).st_mode)
        self.assertEqual(dir_mode, 0o700, oct(dir_mode))

    async def test_no_tcp_listener_is_opened(self):
        bound = self.server.bound_socket
        self.assertIsNotNone(bound)
        self.assertEqual(bound.family, socket.AF_UNIX)
        self.assertEqual(bound.getsockname(), str(self.path))

    async def test_status_passes_service_payload_through(self):
        data = self.assert_envelope_ok(await self.get("/v1/status"))
        self.assertEqual(data["facts"]["active"], 2)
        self.assertEqual(data["jobs"]["pending"], 1)
        self.assertEqual(self.service.call_names, ["status"])

    async def test_sync_service_methods_are_supported(self):
        sync_service = SyncRecordingService()
        tmp = Path(self._tmp.name) / "sync"
        server = AdminServer(sync_service, tmp)
        path = await server.start()
        await _wait_started(server)
        try:
            async with httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(path)),
                base_url="http://agent-memory",
            ) as client:
                body = (await client.get("/v1/status")).json()
                self.assertTrue(body["ok"], body)
                self.assertEqual(body["data"]["facts"]["total"], 1)
                body = (await client.post("/v1/facts/f-1/retract", json={})).json()
                self.assertTrue(body["ok"], body)
        finally:
            await server.stop()
        self.assertEqual(sync_service.calls, ["status", "retract"])

    async def test_start_does_not_steal_process_signals(self):
        """管理面不得接管 SIGTERM/SIGINT：NoneBot 主循环自己负责优雅关闭。"""
        import signal

        before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
        tmp = Path(self._tmp.name) / "signals"
        server = AdminServer(self.service, tmp)
        await server.start()
        await _wait_started(server)
        try:
            during = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
        finally:
            await server.stop()
        after = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
        self.assertEqual(during, before)
        self.assertEqual(after, before)

    async def test_dataclass_and_enum_payloads_are_serialized(self):
        """真实 service 多半返回 dataclass／枚举（store.Stats、Fact），管理面要能序列化。"""
        import enum
        from dataclasses import dataclass, field
        from datetime import datetime, timezone

        class Status(enum.Enum):
            ACTIVE = "active"

        @dataclass
        class Flat:
            active: int = 2
            state: Status = Status.ACTIVE
            updated_at: datetime = field(
                default_factory=lambda: datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
            )

        self.service._status = Flat()
        data = self.assert_envelope_ok(await self.get("/v1/status"))
        self.assertEqual(data["active"], 2)
        self.assertEqual(data["state"], "active")
        self.assertEqual(data["updated_at"], "2026-11-28T12:00:00+00:00")

    async def test_unknown_route_returns_error_envelope(self):
        error = self.assert_envelope_error(await self.get("/v1/nope"), 404, "not_found")
        self.assertIn("未知", error["message"])

    async def test_stop_removes_socket(self):
        await self.server.stop()
        self.assertFalse(self.path.exists())

    async def test_second_server_on_same_socket_is_rejected(self):
        with self.assertRaises(RuntimeError) as ctx:
            await AdminServer(self.service, self.data_dir).start()
        self.assertIn("已在运行", str(ctx.exception))

    async def test_stale_socket_file_is_replaced(self):
        other = Path(self._tmp.name) / "stale"
        other.mkdir(parents=True, exist_ok=True)
        stale = other / "admin.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(stale))
        sock.close()  # 只留文件，不 listen：模拟上次异常退出
        server = AdminServer(self.service, other)
        path = await server.start()
        await _wait_started(server)
        try:
            self.assertEqual(path, stale)
        finally:
            await server.stop()


class AdminQueryTests(AdminServerTestCase):
    async def test_search_forwards_query_scope_limit(self):
        data = self.assert_envelope_ok(
            await self.get("/v1/search", params={"query": "冰美式", "scope": "qqtpc:group:1001", "limit": 3})
        )
        self.assertEqual(data[0]["fact_id"], "f-1")
        name, kwargs = self.service.calls[-1]
        self.assertEqual(name, "search")
        self.assertEqual(kwargs["query"], "冰美式")
        self.assertEqual(kwargs["scope"], "qqtpc:group:1001")
        self.assertEqual(kwargs["limit"], 3)

    async def test_search_defaults_limit_and_scope(self):
        self.assert_envelope_ok(await self.get("/v1/search", params={"query": "冰美式"}))
        _, kwargs = self.service.calls[-1]
        self.assertIsNone(kwargs["scope"])
        self.assertEqual(kwargs["limit"], 5)

    async def test_search_requires_query(self):
        self.assert_envelope_error(await self.get("/v1/search"), 400, "invalid_request")
        self.assertEqual(self.service.call_names, [])

    async def test_search_rejects_bad_limit(self):
        for limit in ("0", "-1", "abc", "500"):
            self.assert_envelope_error(
                await self.get("/v1/search", params={"query": "x", "limit": limit}),
                400,
                "invalid_request",
            )
        self.assertEqual(self.service.call_names, [])

    async def test_show_returns_fact_and_sources(self):
        data = self.assert_envelope_ok(await self.get("/v1/facts/f-1"))
        self.assertEqual(data["fact"]["revision"], 2)
        self.assertEqual(data["sources"][0]["message_id"], "m:12345")
        self.assertEqual(self.service.calls[-1], ("show", {"fact_id": "f-1"}))

    async def test_show_missing_fact_is_404(self):
        self.service._show = None
        self.assert_envelope_error(await self.get("/v1/facts/f-x"), 404, "not_found")

    async def test_show_service_lookup_error_is_404(self):
        self.service._errors["show"] = LookupError("f-x")
        self.assert_envelope_error(await self.get("/v1/facts/f-x"), 404, "not_found")


class AdminMutationTests(AdminServerTestCase):
    async def test_correct_passes_text_and_sources(self):
        payload = {"text": "阿明改喝热美式", "sources": [{"message_id": "m:999"}], "note": "本人更正"}
        data = self.assert_envelope_ok(await self.post("/v1/facts/f-1/correct", payload))
        self.assertEqual(data["revision"], 3)
        name, kwargs = self.service.calls[-1]
        self.assertEqual(name, "correct")
        self.assertEqual(kwargs["fact_id"], "f-1")
        self.assertEqual(kwargs["text"], "阿明改喝热美式")
        self.assertEqual(kwargs["sources"], [{"message_id": "m:999"}])
        self.assertEqual(kwargs["note"], "本人更正")

    async def test_correct_requires_text(self):
        self.assert_envelope_error(
            await self.post("/v1/facts/f-1/correct", {"sources": [{"message_id": "m:1"}]}),
            400,
            "invalid_request",
        )
        self.assertEqual(self.service.call_names, [])

    async def test_correct_rejects_incomplete_sources(self):
        for sources in (None, [], [{}], [{"message_id": ""}], [{"message_id": 5}], ["m:1"]):
            self.assert_envelope_error(
                await self.post("/v1/facts/f-1/correct", {"text": "x", "sources": sources}),
                400,
                "invalid_request",
            )
        self.assertEqual(self.service.call_names, [])

    async def test_retract_calls_service(self):
        data = self.assert_envelope_ok(
            await self.post("/v1/facts/f-1/retract", {"reason": "对方否认"})
        )
        self.assertEqual(data["status"], "retracted")
        self.assertEqual(self.service.calls[-1], ("retract", {"fact_id": "f-1", "reason": "对方否认"}))

    async def test_delete_requires_explicit_confirmation(self):
        for payload in (None, {}, {"confirm": False}, {"confirm": "yes"}, {"yes": True}):
            self.assert_envelope_error(
                await self.post("/v1/facts/f-1/delete", payload), 400, "confirmation_required"
            )
        self.assertEqual(self.service.call_names, [])

    async def test_delete_with_confirmation_calls_service(self):
        data = self.assert_envelope_ok(await self.post("/v1/facts/f-1/delete", {"confirm": True}))
        self.assertTrue(data["deleted"])
        self.assertEqual(self.service.calls[-1], ("delete", {"fact_id": "f-1"}))

    async def test_reindex_requires_confirmation_and_is_full_rebuild(self):
        self.assert_envelope_error(await self.post("/v1/reindex", {}), 400, "confirmation_required")
        self.assertEqual(self.service.call_names, [])
        # 局部重建已取消：带 scope 必须显式 400，且 service 一次都不调用。
        self.assert_envelope_error(
            await self.post("/v1/reindex", {"scope": "qqtpc:group:1001", "confirm": True}),
            400,
            "invalid_request",
        )
        self.assertEqual(self.service.call_names, [])
        data = self.assert_envelope_ok(await self.post("/v1/reindex", {"confirm": True}))
        self.assertEqual(data["active_version"], "v2")
        self.assertEqual(data["previous_version"], "v1")
        self.assertEqual(self.service.calls[-1], ("reindex", {}))

    async def test_backfill_dry_run_needs_no_confirmation(self):
        data = self.assert_envelope_ok(await self.post("/v1/backfill", {"dry_run": True}))
        self.assertTrue(data["dry_run"])
        self.assertEqual(self.service.calls[-1], ("backfill", {"dry_run": True}))

    async def test_backfill_apply_requires_confirmation(self):
        self.assert_envelope_error(
            await self.post("/v1/backfill", {"dry_run": False}), 400, "confirmation_required"
        )
        self.assert_envelope_error(
            await self.post("/v1/backfill", {"apply": True}), 400, "confirmation_required"
        )
        self.assertEqual(self.service.call_names, [])
        self.service._backfill = {"dry_run": False, "accepted": 7}
        data = self.assert_envelope_ok(
            await self.post("/v1/backfill", {"dry_run": False, "confirm": True})
        )
        self.assertFalse(data["dry_run"])
        self.assertEqual(self.service.calls[-1], ("backfill", {"dry_run": False}))

    async def test_backfill_rejects_both_modes(self):
        self.assert_envelope_error(
            await self.post("/v1/backfill", {"dry_run": True, "apply": True, "confirm": True}),
            400,
            "invalid_request",
        )
        self.assertEqual(self.service.call_names, [])

    async def test_malformed_json_is_invalid_request(self):
        response = await self._client.post(
            "/v1/facts/f-1/retract",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
        self.assert_envelope_error(response, 400, "invalid_request")

    async def test_mutation_errors_are_mapped_without_leaking(self):
        self.service._errors["retract"] = RuntimeError("token=SECRET-TOKEN-9")
        with self.assertLogs(admin.logger, level="ERROR") as logs:
            response = await self.post("/v1/facts/f-1/retract", {})
        error = self.assert_envelope_error(response, 500, "internal_error")
        self.assertNotIn("SECRET-TOKEN-9", json.dumps(error, ensure_ascii=False))
        self.assertNotIn("SECRET-TOKEN-9", response.text)
        self.assertIn("RuntimeError", "\n".join(logs.output))

    async def test_service_unavailable_maps_to_503(self):
        self.service._errors["status"] = MemoryAdminError("unavailable", "长期记忆未启用")
        error = self.assert_envelope_error(await self.get("/v1/status"), 503, "unavailable")
        self.assertEqual(error["message"], "长期记忆未启用")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
