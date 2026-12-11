"""Local session identity, generation fences and command transport boundaries."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp import config
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore


class SessionIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = SessionKeyStore(Path(tmp.name) / "session_keys.db")
        self.addCleanup(self.store.close)
        self.manager = SessionManager()
        self.manager.bind_store(self.store)

    def test_session_key_generation_does_not_read_startup_settings(self):
        reads = []

        class SettingsProbe:
            def __getattr__(self, field):
                reads.append(field)
                raise AttributeError(field)

        with patch.object(config, "plugin_config", SettingsProbe()):
            self.assertEqual(self.manager.get_session_key("onebotv11", True, "10001"),
                             "acp-qqtpc+private+10001")
        self.assertEqual(reads, [])

    def test_persisted_local_key_survives_restart_until_clear(self):
        first = self.manager.get_session_key("onebotv11", True, "10001")
        reopened = SessionManager()
        reopened.bind_store(self.store)
        self.assertEqual(reopened.get_session_key("milky", True, "10001"), first)
        self.assertEqual(reopened.get_delivery_generation("milky", True, "10001"), 0)
        reopened.clear_session("milky", True, "10001")
        self.assertEqual(reopened.get_session_key("onebotv11", True, "10001"), f"{first}-g1")

    def test_group_clear_shares_domain_watermark_and_fence_but_not_official_qq(self):
        ledger = Mock()
        ledger.fence_scope_generation.return_value = {"deliveries": 0}
        self.manager.bind_delivery_ledger(ledger)
        official_key = self.manager.get_session_key("qq", False, "10001", "20001")
        base = self.manager.get_session_key("onebotv11", False, "10001", "20001")
        self.assertEqual(base, "acp-qqtpc+group+20001")
        self.manager.clear_session("milky", False, "10002", "20001", cutoff_msg_id=42)
        self.manager.advance_push_watermark("icqq", "10003", "20001", 99, base)
        self.assertEqual(self.manager.get_push_watermark("onebotv11", "10001", "20001"), 42)
        self.assertEqual(self.manager.get_session_key("icqq", False, "10003", "20001"), f"{base}-g1")
        self.assertEqual(self.manager.get_session_key("qq", False, "10001", "20001"), official_key)
        ledger.fence_scope_generation.assert_called_once_with("qqtpc:group:20001", fence_generation=1)
        reopened = SessionManager()
        reopened.bind_store(self.store)
        self.assertEqual(reopened.get_session_key("milky", False, "10002", "20001"), f"{base}-g1")
        reopened.clear_internal("qqtpc+group+20001")
        self.assertEqual(reopened.get_session_key("milky", False, "10002", "20001"), f"{base}-g2")


class PingTests(unittest.IsolatedAsyncioTestCase):
    async def test_ping_probes_selected_acp_peer_without_a_control_target(self):
        from nonebot_plugin_harness_acp.handlers import commands

        with patch.object(commands.acp_client, "health_check", AsyncMock(return_value=True)) as health:
            self.assertTrue(await commands.probe_current_endpoint())
        health.assert_awaited_once_with()


class ConfigReloadTests(unittest.TestCase):
    def test_runtime_reload_keeps_all_snapshots_when_one_file_is_invalid(self):
        from nonebot_plugin_harness_acp.core import config_reload
        from nonebot_plugin_harness_acp.core.config_store import ConfigSnapshotStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        def make_store(label):
            path = root / f"{label}.yaml"
            path.write_text("value: old\n", encoding="utf-8")
            store = ConfigSnapshotStore(label=label, path_provider=lambda: path,
                                        parser=lambda doc: doc["value"], default_factory=lambda: "default")
            self.assertEqual(store.initialize(), "old")
            return path, store

        first_path, first = make_store("first")
        second_path, second = make_store("second")
        first_path.write_text("value: new\n", encoding="utf-8")
        second_path.write_text("[\n", encoding="utf-8")
        with patch.object(config_reload, "_stores", return_value=(first, second)):
            self.assertFalse(config_reload.reload_runtime_config().ok)
            self.assertEqual((first.get(), second.get()), ("old", "old"))
            second_path.write_text("value: fixed\n", encoding="utf-8")
            self.assertTrue(config_reload.reload_runtime_config().ok)
        self.assertEqual((first.get(), second.get()), ("new", "fixed"))


class IndependentControlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from nonebot_plugin_harness_acp.handlers import commands

        self.commands = commands
        self.send = AsyncMock()
        self.enterContext(patch.object(commands.alconna, "UniMessage", return_value=SimpleNamespace(send=self.send)))
        self.enterContext(patch.object(commands.alconna, "get_target", return_value=SimpleNamespace(private=True)))
        self.enterContext(patch.object(commands, "check_isolation", return_value=True))
        self.enterContext(patch.object(commands, "get_adapter_name", return_value="onebotv11"))
        self.enterContext(patch.object(commands, "_is_admin", return_value=True))
        self.enterContext(patch.object(commands, "CMD_PREFIX", ""))

    async def _handle(self, handler, text):
        event = SimpleNamespace(get_user_id=lambda: "10001", get_plaintext=lambda: text)
        await handler(bot=Mock(), event=event, matcher=Mock())

    async def test_status_is_admin_only_and_uses_acp_title(self):
        commands = self.commands
        self.assertIn('/acp-status', commands.build_help_text(True, True))
        self.assertNotIn('/acp-status', commands.build_help_text(True, False))
        with patch.object(commands, '_is_admin', return_value=False):
            await self._handle(commands.handle_status, '/acp-status')
        self.send.assert_not_awaited()
        await self._handle(commands.handle_status, '/acp-status')
        self.send.assert_awaited_once()
        self.assertTrue(commands.build_status_lines(0)[0].endswith('ACP 聊天桥状态'))

    async def test_approval_does_not_resolve_http_route_or_consume_another_token(self):
        from nonebot_plugin_harness_acp.core import approvals

        first, second = "acp-" + "1" * 32, "acp-" + "2" * 32
        self.enterContext(patch.object(approvals, "_pending", {}))
        entries = [
            approvals.add_pending(run_id=token, request_id=token, adapter="onebotv11",
                                  scope_desc="fixture", command="fixture", choices=["once"])
            for token in (first, second)
        ]
        respond = Mock(return_value=(True, "ok"))
        self.enterContext(patch.object(self.commands.acp_client, "_acp_host", SimpleNamespace(respond=respond)))
        http_send = self.enterContext(patch('httpx.AsyncClient.send', side_effect=AssertionError("not an HTTP operation")))
        await self._handle(self.commands.handle_allow, f"/allow #{entries[1].approval_id}")
        http_send.assert_not_called()
        respond.assert_called_once_with(second, second, "once")
        self.assertIsNotNone(approvals.peek_acp_permission(first))
        self.assertIsNone(approvals.peek_acp_permission(second))
