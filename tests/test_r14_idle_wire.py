"""Idle ACP work must use the existing session, with no delivery or synthetic new session."""
import unittest
from uuid import uuid4

from tests.test_acp_v2_wire import answer, handshake, peer, update
from nonebot_plugin_harness_acp.core.acp.candidate import Candidate
from nonebot_plugin_harness_acp.core.acp.rpc import ACPError

META = 'io.nonebot.harness-acp/turnContext'


class IdleWireTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, action, *, advertise=True, metadata=True, stop='end_turn', compaction='completed', reset=False):
        sent = []

        async def prompt(ws, name, *, terminal='end_turn'):
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/prompt')
            self.assertEqual(req['params']['sessionId'], 's')
            sent.append(req['params'])
            await answer(ws, req, {'messageId': name})
            await update(ws, 's', 'state_update', state='running')
            await update(ws, 's', 'user_message', messageId=name, content=req['params']['prompt'])
            if action == 'compress' and name != 'seed' and compaction:
                await update(ws, 's', 'compaction_update', compactionId='work', status=compaction)
                if reset:
                    await update(ws, 's', 'compaction_update', compactionId='work', status=None)
            await update(ws, 's', 'agent_message', messageId=f'a-{name}', content=[{'type': 'text', 'text': '§\n§'}])
            await update(ws, 's', 'state_update', state='idle', stopReason=terminal)

        async def script(ws):
            caps = {'session': {'prompt': {'_meta': {META: {'version': 1}}} if metadata else {}}}
            await handshake(ws, capabilities=caps)
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/new')
            setup = {'sessionId': 's', 'availableCommands': [{'name': 'compact', 'description': 'compact'}] if advertise else []}
            await answer(ws, req, setup)
            await prompt(ws, 'seed')
            if action != 'compress' or advertise:
                await prompt(ws, 'idle', terminal=stop)
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            candidate = Candidate(url, '/tmp', 2, '')
            try:
                await candidate.chat(session_key='bridge', content='seed', system_prompt='', idempotency_key=uuid4().hex)
                self.assertTrue(hasattr(candidate, 'idle_turn'), 'missing existing-session maintenance path')
                if stop != 'end_turn' or action == 'compress' and (not advertise or compaction != 'completed' or reset):
                    with self.assertRaises(ACPError):
                        await candidate.idle_turn('bridge', action, reminder='当前时间：2026-01-01 12:00')
                else:
                    await candidate.idle_turn('bridge', action, reminder='当前时间：2026-01-01 12:00')
            finally:
                await candidate.close()
        if action == 'compress':
            if advertise:
                self.assertEqual(sent[-1]['prompt'], [{'type': 'text', 'text': '/compact'}])
                self.assertNotIn('_meta', sent[-1])
            else:
                self.assertEqual(len(sent), 1)
        else:
            frame = sent[-1]
            text = frame['prompt'][0]['text']
            self.assertIn('不调用工具', text)
            self.assertIn('§', text)
            if metadata:
                self.assertEqual(frame['_meta'][META], {'taskNotes': '当前时间：2026-01-01 12:00'})
                self.assertNotIn('当前时间', text)
            else:
                self.assertNotIn('_meta', frame)
                self.assertIn('当前时间：2026-01-01 12:00', text)

    async def test_compression_requires_matched_terminal_and_compaction(self):
        await self.exercise('compress')

    async def test_compression_not_advertised_is_never_sent(self):
        await self.exercise('compress', advertise=False)

    async def test_compression_terminal_without_compaction_is_not_success(self):
        await self.exercise('compress', compaction=None)

    async def test_compaction_status_reset_is_not_success(self):
        await self.exercise('compress', reset=True)

    async def test_keepalive_uses_existing_turn_context(self):
        await self.exercise('keepalive')

    async def test_keepalive_text_fallback(self):
        await self.exercise('keepalive', metadata=False)

    async def test_keepalive_token_limit_is_not_success(self):
        await self.exercise('keepalive', stop='max_tokens')
