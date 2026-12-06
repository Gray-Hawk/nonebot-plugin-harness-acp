"""Regression gates for the NoneBot chat surface (no real upstream or IM I/O)."""
import ast
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp import config
from nonebot_plugin_harness_acp.core import acp_client as client


ROOT = Path(__file__).resolve().parents[1]


class ACPOnlyBackendTests(unittest.IsolatedAsyncioTestCase):
    def test_absent_backend_loads_but_cannot_resolve_an_active_transport(self):
        settings = config.Config()
        self.assertIsNone(settings.agent_acp_backend)
        with self.assertRaisesRegex(ValueError, 'AGENT_ACP_BACKEND'):
            config.acp_backend(settings)

    def test_backend_dependent_config_cannot_silently_disable_itself(self):
        for options in ({'agent_acp_url': 'ws://127.0.0.1:1/acp'},
                        {'agent_memory_enabled': True}, {'agent_mcp_enabled': True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValidationError, 'AGENT_ACP_BACKEND'):
                config.Config(**options)

    def test_retired_backend_is_rejected_before_chat(self):
        with self.assertRaisesRegex(ValidationError, 'agent_acp_backend'):
            config.Config(agent_acp_backend='off')

    def test_remote_standard_peer_requires_its_own_credentials(self):
        with self.assertRaisesRegex(ValidationError, 'AGENT_ACP_BEARER'):
            config.Config(agent_acp_backend='standard', agent_acp_url='wss://example.invalid/acp')

    async def test_invalid_runtime_backend_fails_without_contacting_http(self):
        settings = config.Config.model_construct(agent_acp_backend='off')
        with patch.object(client, 'plugin_config', settings), patch.object(config, 'plugin_config', settings), \
             patch('httpx.AsyncClient.send') as http:
            http.return_value.post = AsyncMock(side_effect=OSError('fixture HTTP must not be used'))
            result = await client.ACPClient().chat(
                text='fixture', session_key='fixture', user_id='42', group_id=None,
                adapter_name='onebotv11', is_private=True,
            )
        http.assert_not_called()
        self.assertTrue(result.is_local_refusal)
        self.assertIn('AGENT_ACP_BACKEND', result.parse_failed_reason)

    def test_startup_no_longer_registers_a_background_chat_job(self):
        startup = ast.parse((ROOT / "nonebot_plugin_harness_acp" / '__init__.py').read_text(encoding='utf-8'))
        calls = {node.func.id for node in ast.walk(startup)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertNotIn('register_background_report', calls)
        self.assertTrue({'register_expire_active_sessions', 'register_storage_vacuum',
                         'register_proactive_activation'} <= calls)

    def test_package_does_not_ship_automatic_notification_guard(self):
        self.assertFalse((ROOT / 'gateway_plugins/queued-lane-interim-thin/plugin.yaml').exists())

    def test_message_sources_retain_nb_events_but_not_retired_wake(self):
        from nonebot_plugin_harness_acp.core.message_origin import MessageSource

        sources = {source.value for source in MessageSource}
        self.assertTrue({'notice.poke', 'notice.join', 'patrol', 'feedback.relay'} <= sources)
        self.assertFalse({'feedback.confirm', 'feedback.bounce', 'delivery.report', 'wake.manual'} & sources)
