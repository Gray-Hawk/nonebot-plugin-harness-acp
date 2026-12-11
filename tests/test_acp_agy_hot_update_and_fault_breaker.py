"""AGY 二进制热更新无感自愈 + 上游结构性故障群聊熔断器专项回归。"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.core import fault_breaker as fb
from nonebot_plugin_harness_acp.core.acp import host as host_module
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import (
    AgySession,
    AgyStdioClient,
    AgyTurn,
)
from nonebot_plugin_harness_acp.core.acp.rpc import ACPRequestError
from nonebot_plugin_harness_acp.core.chat_result import ChatResult
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.misc_config import MiscConfig
from nonebot_plugin_harness_acp.core.user_lists import UserLists
from nonebot_plugin_harness_acp.handlers import commands as commands_module
from nonebot_plugin_harness_acp.handlers import message_turns as turns_module


_FAKE_PEER_SCRIPT = r"""#!{python}
import json, os, sys
from pathlib import Path

state_file = Path(os.environ["FAKE_PEER_STATE"])
data = json.loads(state_file.read_text("utf-8")) if state_file.exists() else {{"starts": 0}}
data["starts"] = int(data.get("starts", 0)) + 1
start_num = data["starts"]
state_file.write_text(json.dumps(data), encoding="utf-8")

fail_resume_on_start = int(os.environ.get("FAIL_RESUME_ON_START", "0"))
fail_new_on_start = int(os.environ.get("FAIL_NEW_ON_START", "0"))
fail_forever = os.environ.get("FAIL_FOREVER", "") == "1"

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    params = req.get("params") or {{}}
    if method == "initialize":
        resp = {{
            "jsonrpc": "2.0",
            "id": rid,
            "result": {{
                "protocolVersion": 1,
                "agentCapabilities": {{
                    "sessionCapabilities": {{"resume": {{}}, "close": {{}}}},
                    "_meta": {{"antigravity": {{"systemPrompt": {{"append": True}}}}}},
                }},
            }},
        }}
    elif method == "session/new":
        if fail_forever or (fail_new_on_start and start_num == fail_new_on_start):
            resp = {{
                "jsonrpc": "2.0",
                "id": rid,
                "error": {{
                    "code": -32603,
                    "message": "Failed to start a Antigravity process for the session: starting worker: fork/exec /tmp/agy.12345.old: no such file or directory",
                }},
            }}
        else:
            resp = {{"jsonrpc": "2.0", "id": rid, "result": {{"sessionId": f"s-{{start_num}}"}}}}
    elif method == "session/resume":
        if fail_forever or (fail_resume_on_start and start_num == fail_resume_on_start):
            resp = {{
                "jsonrpc": "2.0",
                "id": rid,
                "error": {{
                    "code": -32603,
                    "message": "Failed to start a Antigravity process for the session: starting worker: fork/exec /tmp/agy.12345.old: no such file or directory",
                }},
            }}
        else:
            resp = {{"jsonrpc": "2.0", "id": rid, "result": {{}}}}
    elif method == "session/close":
        resp = {{"jsonrpc": "2.0", "id": rid, "result": {{}}}}
    else:
        resp = {{"jsonrpc": "2.0", "id": rid, "result": {{}}}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""

_FAKE_HEADLESS_COMPACT_SCRIPT = r"""#!{python}
import json, sys
live = ""
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "-r" and i + 1 < len(args):
        live = args[i + 1]
print(json.dumps({{"status": "SUCCESS", "conversation_id": live, "response": ""}}))
"""


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class TestAgyHotUpdateRecovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.ws = self.tmp_dir / "ws"
        self.ws.mkdir()
        self.state_file = self.tmp_dir / "peer_state.json"
        self.peer_bin = self.tmp_dir / "fake_agy"
        _write_exec(self.peer_bin, _FAKE_PEER_SCRIPT.format(python=sys.executable))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _starts(self) -> int:
        if not self.state_file.exists():
            return 0
        return int(json.loads(self.state_file.read_text("utf-8")).get("starts", 0))

    async def test_proactive_restart_on_binary_inode_change(self) -> None:
        client = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            workspace=str(self.ws),
            env_overrides={"FAKE_PEER_STATE": str(self.state_file)},
            commands_wait_timeout=0.0,
        )
        try:
            sid1 = await client.new_session(str(self.ws))
            self.assertEqual(sid1, "s-1")
            self.assertEqual(self._starts(), 1)

            # 模拟后台热更新：写新文件并原子替换 cli_path，产生全新 inode。
            new_bin = self.tmp_dir / "fake_agy.new"
            _write_exec(new_bin, _FAKE_PEER_SCRIPT.format(python=sys.executable))
            os.replace(new_bin, self.peer_bin)

            sid2 = await client.new_session(str(self.ws))
            self.assertEqual(sid2, "s-2")
            self.assertEqual(self._starts(), 2)
        finally:
            await client.close()

    async def test_proactive_restart_on_proc_exe_deleted(self) -> None:
        client = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            workspace=str(self.ws),
            env_overrides={"FAKE_PEER_STATE": str(self.state_file)},
            commands_wait_timeout=0.0,
        )
        try:
            sid = await client.new_session(str(self.ws))
            self.assertEqual(self._starts(), 1)
            old_pid = client._proc.pid

            real_readlink = os.readlink

            def fake_readlink(path):
                if path == f"/proc/{old_pid}/exe":
                    return "/home/test/.local/bin/agy.999.old (deleted)"
                return real_readlink(path)

            with patch("os.readlink", side_effect=fake_readlink):
                resumed = await client.resume_session(sid, str(self.ws))
            self.assertEqual(resumed, sid)
            self.assertEqual(self._starts(), 2)
        finally:
            await client.close()

    async def test_reactive_retry_on_worker_spawn_enoent_once_only(self) -> None:
        # 情况 1：第 1 个常驻进程 resume 撞 ENOENT，重启后第 2 个进程一次成功。
        client = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            workspace=str(self.ws),
            env_overrides={
                "FAKE_PEER_STATE": str(self.state_file),
                "FAIL_RESUME_ON_START": "1",
            },
            commands_wait_timeout=0.0,
        )
        try:
            sid = await client.new_session(str(self.ws))
            self.assertEqual(self._starts(), 1)
            resumed = await client.resume_session(sid, str(self.ws))
            self.assertEqual(resumed, sid)
            self.assertEqual(self._starts(), 2)
        finally:
            await client.close()

        # 情况 2：重启后仍持续报 ENOENT，只重试 1 次即向上抛错，不死循环。
        self.state_file.unlink(missing_ok=True)
        client2 = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            workspace=str(self.ws),
            env_overrides={
                "FAKE_PEER_STATE": str(self.state_file),
                "FAIL_FOREVER": "1",
            },
            commands_wait_timeout=0.0,
        )
        try:
            with self.assertRaises(ACPRequestError) as ctx:
                await client2.new_session(str(self.ws))
            self.assertEqual(ctx.exception.code, -32603)
            self.assertEqual(self._starts(), 2)
        finally:
            await client2.close()

    async def test_skips_restart_when_other_session_running(self) -> None:
        client = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            workspace=str(self.ws),
            env_overrides={
                "FAKE_PEER_STATE": str(self.state_file),
                "FAIL_NEW_ON_START": "1",
            },
            commands_wait_timeout=0.0,
        )
        try:
            await client._ensure_started()
            self.assertEqual(self._starts(), 1)
            # 模拟另一会话正在运行：禁止强杀常驻主进程。
            client.sessions["busy-sid"] = AgySession(state="running")
            client._turns["busy-sid"] = [AgyTurn(seq=1, sid="busy-sid", live="busy-sid")]

            with self.assertRaises(ACPRequestError):
                await client.new_session(str(self.ws))
            self.assertEqual(self._starts(), 1)
        finally:
            await client.close()

    async def test_headless_compact_preserves_current_mcp_token_on_stale_restart(self) -> None:
        compact_bin = self.tmp_dir / "fake_compact"
        _write_exec(compact_bin, _FAKE_HEADLESS_COMPACT_SCRIPT.format(python=sys.executable))
        retired_sids: list[str] = []

        client = AgyStdioClient(
            cli_path=str(self.peer_bin),
            cli_args=(),
            agent="custom_agent",
            workspace=str(self.ws),
            env_overrides={
                "FAKE_PEER_STATE": str(self.state_file),
                "FAIL_RESUME_ON_START": "1",
            },
            headless_compact_argv_prefix=(str(compact_bin),),
            commands_wait_timeout=0.0,
            on_attachment_retired=retired_sids.append,
        )
        try:
            sid = await client.new_session(str(self.ws), mcp_bearer="tok-keep")
            # 再放一个空闲旧会话，验证它会被正常吊销而当前 compact 会话被保活。
            client.sessions["other-idle"] = AgySession(state="idle")
            client._mcp_tokens["other-idle"] = "tok-other"

            stop, _ = await client.prompt_to_completion(sid, [{"type": "text", "text": "/compact"}])
            self.assertEqual(stop, "end_turn")
            self.assertEqual(self._starts(), 2)
            self.assertEqual(client.sessions[sid].state, "idle")
            self.assertIn("other-idle", retired_sids)
            self.assertNotIn(sid, retired_sids)
            self.assertEqual(client._mcp_tokens.get(sid), "tok-keep")
        finally:
            await client.close()


class TestFaultBreakerAndMasterAlerts(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        fb.group_fault_breaker.reset()

    def tearDown(self) -> None:
        fb.group_fault_breaker.reset()

    def test_fault_classifier_matrix(self) -> None:
        # 应触发熔断的结构性故障／限额／进程启动失败
        must_trip = [
            (400, "HTTP 400 Bad Request: invalid_request_error"),
            (401, "HTTP 401 Unauthorized: invalid_api_key"),
            (402, "Payment Required: insufficient credit balance"),
            (403, "HTTP 403 Forbidden: account suspended"),
            (404, "HTTP 404 model_not_found"),
            (422, "HTTP 422 Unprocessable Entity"),
            (429, "HTTP 429 insufficient_quota: quota exceeded"),
            (-32603, "Failed to start a Antigravity process for the session: starting worker: fork/exec /tmp/agy.1.old: no such file or directory"),
            (-32601, "Method not found"),
            (None, "无法启动 /usr/local/bin/agy: No such file or directory"),
        ]
        for code, detail in must_trip:
            with self.subTest(trip=True, code=code, detail=detail):
                self.assertTrue(fb.is_circuit_breaking_fault(code, detail))

        # 不应触发熔断的临时繁忙／限流／超时／取消
        must_ignore = [
            (429, "HTTP 429 Too Many Requests: rate limit exceeded"),
            (502, "HTTP 502 Bad Gateway"),
            (503, "HTTP 503 Service Unavailable: server busy"),
            (504, "HTTP 504 Gateway Timeout"),
            (529, "Overloaded, please try again later"),
            (-32603, "upstream error: HTTP 503 overloaded, try again later"),
            (-32603, "upstream error: rate limit exceeded, too many requests"),
            (-32800, "ACP request cancelled"),
            (None, "ACP foreground completion timed out"),
            (None, ""),
        ]
        for code, detail in must_ignore:
            with self.subTest(trip=False, code=code, detail=detail):
                self.assertFalse(fb.is_circuit_breaking_fault(code, detail))

    async def test_group_fault_alerts_explicit_masters_only_and_dedups(self) -> None:
        sent_private: list[tuple[str, str]] = []

        async def fake_send_private(bot, *, adapter_name, user_id, text):
            sent_private.append((user_id, text))

        caps = SimpleNamespace(approval_notify=True)
        # 场景 1：仅配置 admin_users 未配置 master_users → 绝不回退发给普通管理员。
        only_admin = UserLists(admin_users={"milky:100001"}, master_users=None)
        res_fault = ChatResult(
            raw_text="",
            parse_failed=True,
            is_transport_error=True,
            transport_error_code=-32603,
            transport_error_detail="starting worker: fork/exec /tmp/agy.old: no such file or directory",
        )
        with (
            patch.object(fb, "load_user_lists", return_value=only_admin),
            patch.object(fb.platform_compat, "capabilities", return_value=caps),
            patch.object(fb.platform_compat, "adapter_name_of", return_value="milky"),
            patch.object(fb.qqtpc_api, "send_private_text", side_effect=fake_send_private),
        ):
            handled = await turns_module._handle_transport_fault(
                result=res_fault,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="200001", private=False),
                adapter_name="milky",
                is_private=False,
                user_id="300001",
                group_id="200001",
                delivery_generation=1,
            )
        self.assertTrue(handled)
        self.assertTrue(fb.group_fault_breaker.is_tripped())
        self.assertEqual(sent_private, [])

        # 场景 2：显式配置 master_users → 首次熔断立即推送 1 条，第二群同秒撞错不刷屏。
        fb.group_fault_breaker.reset()
        with_master = UserLists(admin_users={"milky:100001", "milky:100002"}, master_users={"milky:100001"})
        with (
            patch.object(fb, "load_user_lists", return_value=with_master),
            patch.object(fb.platform_compat, "capabilities", return_value=caps),
            patch.object(fb.platform_compat, "adapter_name_of", return_value="milky"),
            patch.object(fb.qqtpc_api, "send_private_text", side_effect=fake_send_private),
        ):
            await turns_module._handle_transport_fault(
                result=res_fault,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="200001", private=False),
                adapter_name="milky",
                is_private=False,
                user_id="300001",
                group_id="200001",
                delivery_generation=1,
            )
            await turns_module._handle_transport_fault(
                result=res_fault,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="200002", private=False),
                adapter_name="milky",
                is_private=False,
                user_id="300002",
                group_id="200002",
                delivery_generation=1,
            )
        self.assertEqual(len(sent_private), 1)
        self.assertEqual(sent_private[0][0], "100001")
        self.assertIn("200001", sent_private[0][1])
        self.assertIn("starting worker: fork/exec", sent_private[0][1])

    async def test_private_fault_replies_to_master_only_and_transient_stays_silent(self) -> None:
        sent_texts: list[str] = []

        async def fake_send_text(*, bot, target, text, media_urls, adapter_name):
            sent_texts.append(text)

        lists = UserLists(admin_users={"milky:100001", "milky:100002"}, master_users={"milky:100001"})
        res_fault = ChatResult(
            raw_text="",
            parse_failed=True,
            is_transport_error=True,
            transport_error_code=403,
            transport_error_detail="HTTP 403 Forbidden: quota exhausted",
        )
        res_transient = ChatResult(
            raw_text="",
            parse_failed=True,
            is_transport_error=True,
            transport_error_code=503,
            transport_error_detail="HTTP 503 Service Unavailable: overloaded",
        )

        with (
            patch("nonebot_plugin_harness_acp.utils.load_user_lists", return_value=lists),
            patch.object(turns_module, "_current_delivery_generation", return_value=7),
            patch.object(turns_module, "send_text_with_media", side_effect=fake_send_text),
        ):
            # 非故障临时 503：不熔断、不发原文（返回 False 走原静默）
            h_trans = await turns_module._handle_transport_fault(
                result=res_transient,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="100001", private=True),
                adapter_name="milky",
                is_private=True,
                user_id="100001",
                group_id=None,
                delivery_generation=7,
            )
            self.assertFalse(h_trans)
            self.assertFalse(fb.group_fault_breaker.is_tripped())
            self.assertEqual(sent_texts, [])

            # 非主人（仅 admin_users）私聊撞故障：触发熔断但不向其泄露报错原文
            h_non_master = await turns_module._handle_transport_fault(
                result=res_fault,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="100002", private=True),
                adapter_name="milky",
                is_private=True,
                user_id="100002",
                group_id=None,
                delivery_generation=7,
            )
            self.assertFalse(h_non_master)
            self.assertTrue(fb.group_fault_breaker.is_tripped())
            self.assertEqual(sent_texts, [])

            # 显式主人私聊撞故障：直接收到脱敏报错原文
            h_master = await turns_module._handle_transport_fault(
                result=res_fault,
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="100001", private=True),
                adapter_name="milky",
                is_private=True,
                user_id="100001",
                group_id=None,
                delivery_generation=7,
            )
            self.assertTrue(h_master)
            self.assertEqual(len(sent_texts), 1)
            self.assertIn("HTTP 403 Forbidden: quota exhausted", sent_texts[0])

    async def test_master_private_success_auto_recovers_and_dispatch_blocks_group(self) -> None:
        sent_texts: list[str] = []

        async def fake_send_text(*, bot, target, text, media_urls, adapter_name):
            sent_texts.append(text)

        lists = UserLists(admin_users={"milky:100001", "milky:100002"}, master_users={"milky:100001"})
        fb.group_fault_breaker.trip(
            adapter_name="milky",
            group_id="200001",
            error_code=403,
            error_detail="HTTP 403 Forbidden",
        )
        self.assertTrue(fb.group_fault_breaker.is_tripped())

        # 熔断期间群防抖出口 _dispatch_chat 直接拦住，不进 _handle_reactive_path
        reactive_mock = AsyncMock()
        with patch.object(turns_module, "_handle_reactive_path", reactive_mock):
            await turns_module._dispatch_chat(
                bot=SimpleNamespace(),
                event=SimpleNamespace(),
                target=SimpleNamespace(id="200001", private=False),
                adapter_name="milky",
                user_id="300001",
                nickname="u",
                group_id="200001",
                msg_text="hello",
                image_urls=[],
                sticker_urls=[],
                is_direct=True,
                addressed_to_bot=True,
                now_ms=1000,
            )
        reactive_mock.assert_not_awaited()

        # 非主人私聊成功不解除熔断；显式主人私聊成功自动解除并发送提醒
        with (
            patch("nonebot_plugin_harness_acp.utils.load_user_lists", return_value=lists),
            patch.object(turns_module, "_current_delivery_generation", return_value=5),
            patch.object(turns_module, "send_text_with_media", side_effect=fake_send_text),
        ):
            await turns_module._maybe_auto_recover_group_fault(
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="100002", private=True),
                adapter_name="milky",
                is_private=True,
                user_id="100002",
                group_id=None,
                delivery_generation=5,
            )
            self.assertTrue(fb.group_fault_breaker.is_tripped())
            self.assertEqual(sent_texts, [])

            await turns_module._maybe_auto_recover_group_fault(
                bot=SimpleNamespace(),
                target=SimpleNamespace(id="100001", private=True),
                adapter_name="milky",
                is_private=True,
                user_id="100001",
                group_id=None,
                delivery_generation=5,
            )
        self.assertFalse(fb.group_fault_breaker.is_tripped())
        self.assertEqual(len(sent_texts), 1)
        self.assertIn("熔断解除", sent_texts[0])

        # /acp-status 状态行正确反映熔断与正常状态
        lines_normal = commands_module.build_status_lines(1000)
        self.assertTrue(any("group_fault_breaker: normal" in line for line in lines_normal))
        fb.group_fault_breaker.trip(
            adapter_name="milky",
            group_id="200001",
            error_code=-32603,
            error_detail="starting worker failed",
        )
        lines_tripped = commands_module.build_status_lines(1000)
        self.assertTrue(any("group_fault_breaker: TRIPPED" in line for line in lines_tripped))

    async def test_host_attaches_redacted_transport_error_detail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeliveryLedger(Path(tmp) / "ledger.db")
            cfg = SimpleNamespace(
                agent_acp_backend="standard",
                agent_acp_url="ws://127.0.0.1:9999/acp",
                agent_acp_cwd=tmp,
                agent_api_timeout=30.0,
                agent_acp_bearer=SimpleNamespace(get_secret_value=lambda: "secret-bearer-xyz"),
                agent_acp_env={},
                agent_acp_argv=[],
                agent_acp_model="",
                agent_acp_agent="",
                agent_acp_elicitation_form=False,
                agent_mcp_enabled=False,
                agent_mcp_host="127.0.0.1",
                agent_mcp_port=8643,
                compat_mode="off",
                compat_include=[],
            )
            host = host_module.ProductionHost(cfg)
            fake_wire = SimpleNamespace(
                supports_images=False,
                supports_system_prompt=True,
                supports_tool_receipts=False,
                supports_turn_context=False,
                plain_content=False,
            )
            host.candidate._connection = AsyncMock(return_value=fake_wire)
            host.candidate.chat = AsyncMock(
                side_effect=ACPRequestError(
                    -32603,
                    "starting worker: fork/exec /tmp/agy.old: no such file or directory (Bearer secret-bearer-xyz)",
                )
            )
            res = await host.chat(
                tracker=ledger,
                session_key="s1",
                content="hi",
                prompt_blocks=[{"type": "text", "text": "sys"}],
                scope={
                    "adapter": "milky",
                    "is_private": True,
                    "user_id": "100001",
                    "group_id": None,
                    "bot_self_id": "900001",
                    "delivery_generation": 1,
                    "source_event_id": "ev-1",
                    "expect_structured": True,
                },
                approval_callback=None,
                activity_callback=None,
            )
            self.assertTrue(res.is_transport_error)
            self.assertEqual(res.transport_error_code, -32603)
            self.assertNotIn("secret-bearer-xyz", res.transport_error_detail)
            self.assertIn("fork/exec", res.transport_error_detail)
            ledger.close()


class TestAgyMultiStepTextBreak(unittest.TestCase):
    """回归：AGY 同轮多步（工具／后台唤醒思考／steer）之间补边界换行，防止粘坏行首 §。"""

    def _make_client_with_turn(self):
        from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio.client import (
            AgySession,
            AgyStdioClient,
            AgyTurn,
        )
        from nonebot_plugin_harness_acp.core.reply_sections import SectionStreamSplitter

        emitted: list[str] = []
        splitter = SectionStreamSplitter(lambda u: emitted.append(u["body"]))

        def on_update(_sid: str, update: dict) -> None:
            if update.get("sessionUpdate") in ("agent_message_chunk", "agent_message"):
                content = update.get("content") or {}
                if content.get("type") == "text" and isinstance(content.get("text"), str):
                    splitter.feed(content["text"])

        client = AgyStdioClient(cli_path="/bin/true", workspace="/tmp", on_update=on_update)
        sid = "sid-1"
        client.sessions[sid] = AgySession()
        client._sid_of_live[sid] = sid
        client._live[sid] = sid
        turn = AgyTurn(sid=sid, live=sid, seq=1)
        client._streaming_turn[sid] = turn
        client._latest_turn[sid] = turn
        return client, sid, turn, splitter, emitted

    def _emit(self, client, sid: str, update: dict) -> None:
        client._on_notification({
            "method": "session/update",
            "params": {"sessionId": sid, "update": update},
        })

    def test_step_switch_inserts_newline_so_next_envelope_is_not_swallowed(self) -> None:
        from nonebot_plugin_harness_acp.core.reply_sections import split_text_units

        client, sid, turn, splitter, emitted = self._make_client_with_turn()
        # Step 1：先发一条合法受理信封，再跟一句无尾换行的游离过渡话
        self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n已受理\n§\n"}})
        self._emit(client, sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "name": "run_command"})
        self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "（等待后台完成）"}})
        # Step 2：后台唤醒后进入新思考与工具，随后输出独立行 § 的最终报告
        self._emit(client, sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "检查完成"}})
        self._emit(client, sid, {"sessionUpdate": "tool_call", "toolCallId": "t2", "name": "read_file"})
        self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n最终验收报告\n§\n"}})

        splitter.finalize()
        self.assertEqual(emitted, ["已受理", "最终验收报告"])
        self.assertEqual(split_text_units("".join(turn.text)), ["已受理", "最终验收报告"])

    def test_consecutive_envelopes_without_trailing_newline_across_tool_do_not_glue(self) -> None:
        from nonebot_plugin_harness_acp.core.reply_sections import split_text_units

        client, sid, turn, splitter, emitted = self._make_client_with_turn()
        self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n第一条\n§"}})
        self._emit(client, sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "name": "read_file"})
        self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n第二条\n§"}})
        splitter.finalize()
        self.assertEqual(emitted, ["第一条", "第二条"])
        self.assertEqual(split_text_units("".join(turn.text)), ["第一条", "第二条"])

    def test_intra_step_fragments_never_insert_spurious_newlines(self) -> None:
        client, sid, turn, splitter, emitted = self._make_client_with_turn()
        for frag in ("§\n你", "好", "，世界\n§"):
            self._emit(client, sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": frag}})
        splitter.finalize()
        self.assertEqual("".join(turn.text), "§\n你好，世界\n§")
        self.assertEqual(emitted, ["你好，世界"])


if __name__ == "__main__":
    unittest.main()
