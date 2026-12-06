"""控制工具与后台状态工具必须真的挂在 MCP app 上（模型看得到才谈得上可选使用）。"""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRATCH = tempfile.TemporaryDirectory()
_ROOT = Path(_SCRATCH.name)
os.environ["LOCALSTORE_DATA_DIR"] = str(_ROOT / "data")
os.environ["AGENT_PLUGIN_CUSTOM_DIR"] = str(_ROOT / "cfg")
(_ROOT / "cfg").mkdir()

from tests import _bootstrap  # noqa: F401,E402
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.mcp import server  # noqa: E402
from tests._acp_scopes import attached_scope
from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl


class ControlMcpRegistrationTests(unittest.TestCase):
    def _tool_map(self) -> dict:
        real_factory = server.FastMCP
        holder = {}

        def capture(*args, **kwargs):
            instance = real_factory(*args, **kwargs)
            holder["mcp"] = instance
            return instance

        with patch.object(server, "FastMCP", new=capture):
            server.build_mcp_app(
                message_buffer=None,
                active_sessions=None,
                bot_registry=None,
                message_store=None,
                image_cache=None,
            )
        tools = asyncio.run(holder["mcp"].list_tools())
        return {tool.name: tool for tool in tools}

    def _tools(self) -> set[str]:
        return set(self._tool_map())

    def test_submit_control_and_background_status_are_registered(self) -> None:
        tools = self._tools()
        self.assertIn("submit_control", tools)
        self.assertIn("get_background_tasks", tools)
        # 既有工具不受影响。
        self.assertIn("push_message", tools)

    def test_legacy_wake_tool_is_not_registered(self) -> None:
        self.assertNotIn("wake_turn", self._tools())
        self.assertNotIn("request_continuation", self._tools())

    def test_tool_descriptions_are_plain_text_protocol(self) -> None:
        """工具描述也是模型可见提示词：不能再教 body 信封或两行决策。"""
        tools = self._tool_map()
        for name in ("submit_control",):
            description = tools[name].description or ""
            with self.subTest(tool=name):
                self.assertNotIn('"body"', description)
                self.assertNotIn("body decision", description)
                self.assertNotIn("body text", description)
                self.assertNotIn("two-line", description)
        self.assertIn("reply text", tools["submit_control"].description or "")
        self.assertIn("attached ACP chat", tools["submit_control"].description or "")

    def test_control_rejects_unbound_calls_without_registering(self) -> None:
        request = SubmitControlInput(adapter='onebotv11', group_id='g1', reply_to='m:5')
        for iface in ('acp-standard', 'unrecognized'):
            with self.subTest(interface=iface):
                result = submit_control_impl(request, scope=CallerScope.dev(), interface=iface)
                self.assertFalse(result.ok)
                self.assertEqual((result.pending, result.control), (0, {}))
        result = submit_control_impl(request, scope=attached_scope(group='g1'), interface='acp-standard')
        self.assertTrue(result.registered)
        self.assertEqual(result.control, {'reply_to': 'm:5'})

if __name__ == "__main__":
    unittest.main()
