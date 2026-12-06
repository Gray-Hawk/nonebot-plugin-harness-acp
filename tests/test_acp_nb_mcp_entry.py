"""NB production host opens standard chat MCP, without exposing it to extraction."""
import unittest
from pathlib import Path
import sys
import tempfile

from tests import test_acp_v2_wire as wire
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.session import session_manager
from nonebot_plugin_harness_acp.mcp.auth import resolve_mcp_scope
from tests.test_acp_v1_stdio import PEER


class NBStandardMcpEntry(unittest.IsolatedAsyncioTestCase):
    async def standard_chat(self, host, user='18042', group='18007'):
        route = ('onebotv11', False, user, group)
        key = session_manager.get_session_key(*route)
        with tempfile.TemporaryDirectory() as directory:
            tracker = DeliveryLedger(Path(directory)/'delivery.sqlite')
            try:
                result = await host.chat(tracker=tracker, session_key=key, content='hello',
                    prompt_blocks=[{'type': 'text', 'text': 'fixture'}],
                    scope=dict(adapter=route[0], is_private=False, user_id=user, group_id=group,
                               bot_self_id='801', expect_structured=False, delivery_generation=0, source_event_id=None),
                    approval_callback=None, activity_callback=None)
            finally:
                tracker.close()
        return result, key

    async def test_chat_uses_the_existing_nb_mcp_server_in_standard_session_setup(self):
        auth_headers = []
        async def agent(ws):
            await wire.handshake(ws, capabilities={'session': {'mcp': {'http': {}}}})
            new = await ws.receive_json(timeout=2)
            self.assertEqual(new['method'], 'session/new')
            server, = new['params']['mcpServers']
            self.assertEqual(server['url'], 'http://127.0.0.1:8643/mcp')
            auth, = server['headers']
            self.assertEqual(auth['name'], 'Authorization')
            self.assertNotEqual(auth['value'], 'Bearer loopback-test-only')
            self.assertIsNotNone(resolve_mcp_scope(auth['value'], setup=True))
            self.assertIsNone(resolve_mcp_scope(auth['value']))
            auth_headers.append(auth['value'])
            await wire.answer(ws, new, {'sessionId': 's'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            await wire.answer(ws, prompt, {'messageId': 'u'})
            await wire.update(ws, 's', 'state_update', state='running')
            await wire.update(ws, 's', 'agent_message', messageId='a', content=[{'type': 'text', 'text': 'ok'}])
            await wire.update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await ws.receive(timeout=2)

        async with wire.peer(agent) as url:
            host = ProductionHost(Config(agent_acp_backend='standard', agent_acp_url=url, agent_acp_cwd='/workspace',
                                         agent_api_timeout=2, agent_mcp_enabled=True, agent_api_key='loopback-test-only'))
            try:
                result, _ = await self.standard_chat(host)
                self.assertEqual(result.raw_text, 'ok')
                self.assertEqual(resolve_mcp_scope(auth_headers[0]).acp_session_id, 's')
            finally:
                await host.close()
            self.assertIsNone(resolve_mcp_scope(auth_headers[0]))

    async def test_v1_credential_survives_terminal_and_is_replaced_on_resume_or_load(self):
        import json
        for method in ('resume', 'load'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                trace = Path(directory)/'wire.ndjson'
                cfg = Config(agent_acp_backend='standard_stdio', agent_acp_cwd=directory,
                             agent_acp_argv=[sys.executable, '-B', str(PEER), f'mcp-{method}', str(trace)],
                             agent_api_timeout=2, agent_mcp_enabled=True)
                host = ProductionHost(cfg)
                def setup_frames():
                    return [frame for lane, frame in map(json.loads, trace.read_text().splitlines())
                            if lane == 'client' and frame.get('method') in ('session/new', 'session/resume', 'session/load')]

                def bearer(request):
                    return request['params']['mcpServers'][0]['headers'][0]['value']

                try:
                    first, key = await self.standard_chat(host)
                    self.assertEqual(first.raw_text, '你好')
                    original = bearer(setup_frames()[0])
                    self.assertEqual(resolve_mcp_scope(original).acp_session_id, 's1')
                    await host.candidate._client.close()
                    self.assertIsNone(resolve_mcp_scope(original))
                    second, _ = await self.standard_chat(host)
                    self.assertEqual(second.raw_text, '你好')  # load replay is not a new answer
                    new, restored = setup_frames()
                    self.assertEqual((new['method'], restored['method']), ('session/new', f'session/{method}'))
                    self.assertNotEqual(bearer(restored), original)
                    self.assertEqual(resolve_mcp_scope(bearer(restored)).acp_session_id, 's1')
                    self.assertTrue(await host.candidate.clear_session(key, cancel=False))
                    self.assertIsNone(resolve_mcp_scope(bearer(restored)))
                finally:
                    await host.close()