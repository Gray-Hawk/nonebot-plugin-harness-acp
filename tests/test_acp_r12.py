"""Regression coverage against actual standard v2 WebSocket and v1 stdio frames."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_acp_v2_wire import answer, handshake, peer, update
from tests.test_acp_v1_stdio import PEER
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core.acp import host as host_module
from nonebot_plugin_harness_acp.core.acp import prompt_blocks
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core import prompt_builder
import json
import sys

SCOPE = dict(adapter='milky', is_private=True, user_id='42', group_id=None, bot_self_id='99',
             delivery_generation=0, source_event_id=None, expect_structured=False)
KEY = 'io.nonebot.harness-acp/turnContext'
FRAME = 'data:image/png;base64,AAAA'
POLICY = [{'type': 'text', 'text': 'fixture policy'}]

class R12HostTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_system_prompt_capability_gets_only_minimal_route_in_standard_content(self):
        seen = []
        async def script(ws):
            await handshake(ws, capabilities={'session': {'prompt': {'_meta': {KEY: {'version': 1}}}}})
            setup = await ws.receive_json(timeout=2)
            self.assertEqual(setup['method'], 'session/new')
            self.assertNotIn('systemPrompt', setup['params'])
            self.assertNotIn('_meta', setup['params'])
            await answer(ws, setup, {'sessionId': 's'})
            request = await ws.receive_json(timeout=2)
            seen.append(request['params'])
            await answer(ws, request, {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            await update(ws, 's', 'agent_message', messageId='a', content=[{'type': 'text', 'text': 'ok'}])
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
        async with peer(script) as url:
            host, tracker = self.make_host(agent_acp_backend='standard', agent_acp_url=url)
            try:
                result = await self.chat(host, tracker, 'human', turn_context={'recentReferences': 'm:1'})
                self.assertEqual(result.raw_text, 'ok')
            finally:
                await host.close()
        request, = seen
        human, context = request['prompt']
        self.assertEqual(human, {'type': 'text', 'text': 'human'})
        self.assertEqual(context, {'type': 'text', 'text': '\n\nMessage Context:\nPlatform: milky\nChat Type: Private\nUser ID: 42\n\n'})
        self.assertEqual(request['_meta'][KEY], {'recentReferences': 'm:1'})
        self.assertNotIn('fixture policy', json.dumps(request))

    def test_private_system_projection_contains_named_route_and_guidance(self):
        with patch.object(prompt_builder, 'sticker_feature_enabled', return_value=True):
            blocks = prompt_blocks.passive(adapter='milky', is_private=True, user_id='42',
                                           group_id=None, private_decision=True)
        system = '\n'.join(b['text'] for b in blocks)
        for marker in ('<session_context>\nadapter: milky\nprivate: 42\n</session_context>',
                       '<decision_protocol>', 'submit_control', '§', 'get_message_files', '表情库'):
            self.assertIn(marker, system)

    def make_host(self, **options):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tracker = DeliveryLedger(root / 'ledger.db')
        self.addCleanup(tracker.close)
        return host_module.ProductionHost(Config(agent_api_timeout=2, **options)), tracker

    async def chat(self, host, tracker, content, **options):
        return await host.chat(tracker=tracker, session_key='fixture', content=content, prompt_blocks=POLICY,
            scope=SCOPE, approval_callback=None, activity_callback=None, **options)

    async def test_text_only_v2_keeps_text_and_media_placeholders_on_the_wire(self):
        frames = []
        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}, 'prompt': {'_meta': {KEY: {'version': 1}}}}})
            await answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
            for i in range(2):
                request = await ws.receive_json(timeout=2)
                frames.append(request['params'])
                await answer(ws, request, {'messageId': f'u{i}'})
                await update(ws, 's', 'state_update', state='running')
                await update(ws, 's', 'agent_message', messageId=f'a{i}', content=[{'type': 'text', 'text': 'ok'}])
                await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')

        render = prompt_builder._assemble_media_parts
        cases = [(render('长正文 [图片]', [[FRAME]], []), '长正文 [图片]'),
                 (render('[表情包]', [], [[FRAME, FRAME]]), '[表情包]')]
        async with peer(script) as url:
            host, tracker = self.make_host(agent_acp_backend='standard', agent_acp_url=url)
            try:
                for index, (content, _) in enumerate(cases):
                    result = await self.chat(host, tracker, content, turn_context={'recentReferences': f'm:{index+1}#0'})
                    self.assertEqual(result.raw_text, 'ok')
            finally:
                await host.close()
        # 文本对端拿不到图片字节，保留文本与帧标签（带号标签即取图地址）。
        self.assertEqual([r['prompt'] for r in frames],
                         [[part for part in content if part['type'] == 'text'] for content, _ in cases])
        self.assertEqual([r['_meta'][KEY]['recentReferences'] for r in frames], ['m:1#0', 'm:2#0'])

    async def test_text_only_v1_accepts_a_bare_image_as_a_placeholder(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trace = root / 'wire.ndjson'
        host, tracker = self.make_host(agent_acp_backend='standard_stdio', agent_acp_cwd=str(root),
            agent_acp_argv=[sys.executable, '-B', str(PEER), 'minimal', str(trace)])
        try:
            result = await self.chat(host, tracker, [{'type': 'image_url', 'image_url': {'url': FRAME}}])
            self.assertEqual(result.raw_text, '你好')
            prompt, = [f['params']['prompt'] for lane, f in map(json.loads, trace.read_text().splitlines())
                       if lane == 'client' and f.get('method') == 'session/prompt']
            self.assertEqual(prompt[0], {'type': 'text', 'text': '[图片]'})
            self.assertTrue(all(b['type'] == 'text' for b in prompt))
        finally:
            await host.close()

    async def test_real_rpc_rejection_logs_redacted_code_and_reason_without_retry(self):
        reason = 'fixture image refusal; authorization: Bearer ' + 'fixture-auth-only'
        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            await answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
            prompt = await ws.receive_json(timeout=2)
            await ws.send_json({'jsonrpc': '2.0', 'id': prompt['id'], 'error': {'code': -32602, 'message': reason,
                                                                               'data': 'fixture-opaque-detail'}})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            host, tracker = self.make_host(agent_acp_backend='standard', agent_acp_url=url)
            try:
                with patch.object(host_module.logger, 'warning') as log:
                    result = await self.chat(host, tracker, 'human')
                self.assertTrue(result.is_transport_error)
                text = str(log.call_args_list)
                self.assertIn('-32602', text)
                self.assertIn('fixture image refusal', text)
                self.assertNotIn('fixture-auth-only', text)
                self.assertNotIn('fixture-opaque-detail', text)
            finally:
                await host.close()
