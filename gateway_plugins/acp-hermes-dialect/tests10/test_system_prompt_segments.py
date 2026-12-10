"""Standard systemPrompt: bounded, ordered native segments without content loss."""
import asyncio
import json
import unittest

from ._harness import Peer, runtime, socket

PROMPT_KEY = 'acp-hermes-dialect.systemPrompt.v1'


def append(text):
    return {'mode': 'append', 'content': [{'type': 'text', 'text': text}]}


class SystemPromptSegments(unittest.IsolatedAsyncioTestCase):
    async def test_long_prompt_splits_at_a_paragraph_and_reaches_the_model_intact(self):
        head = '甲' * 3000
        tail = '乙' * 2500
        text = head + '\n\n' + tail
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {
                    'protocolVersion': 2,
                    'info': {'name': 'fixture', 'version': '1'},
                    'capabilities': {},
                })
                created = await peer.call('session/new', {
                    'cwd': '/tmp', 'mcpServers': [], 'systemPrompt': append(text),
                })
                self.assertIn('result', created, created)
                sid = created['result']['sessionId']
                record = authority.persistence.sessions.get_model_config_value(sid, PROMPT_KEY)
                self.assertEqual(record['segments'], [head + '\n\n', tail])
                self.assertTrue(all(0 < len(segment) <= 4000 for segment in record['segments']))
                replied = await peer.call('session/prompt', {
                    'sessionId': sid,
                    'idempotencyKey': 'long-system-prompt',
                    'prompt': [{'type': 'text', 'text': 'ordinary user text'}],
                })
                self.assertIn('result', replied, replied)
                for _ in range(250):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 1, requests)
            messages = json.dumps(requests[0].get('messages'), ensure_ascii=False)
            self.assertEqual(messages.count(head), 1)
            self.assertEqual(messages.count(tail), 1)
            self.assertIn('ordinary user text', messages)

    async def test_boundary_preferences_fallback_and_aggregate_budget(self):
        cases = [
            ('line', '甲' * 3990 + '\n' + '乙' * 100, ['甲' * 3990 + '\n', '乙' * 100]),
            ('sentence', '甲' * 3000 + '。' + '乙' * 1500, ['甲' * 3000 + '。', '乙' * 1500]),
            ('hard', '甲' * 4500, ['甲' * 4000, '甲' * 500]),
        ]
        async with runtime() as (client, authority, _requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {
                    'protocolVersion': 2,
                    'info': {'name': 'fixture', 'version': '1'},
                    'capabilities': {},
                })
                for name, text, expected in cases:
                    with self.subTest(name=name):
                        created = await peer.call('session/new', {
                            'cwd': '/tmp', 'mcpServers': [], 'systemPrompt': append(text),
                        })
                        self.assertIn('result', created, created)
                        sid = created['result']['sessionId']
                        record = authority.persistence.sessions.get_model_config_value(sid, PROMPT_KEY)
                        self.assertEqual(record['segments'], expected)
                        self.assertEqual(''.join(record['segments']), text)
                refused = await peer.call('session/new', {
                    'cwd': '/tmp', 'mcpServers': [], 'systemPrompt': append('超' * 9000),
                })
                self.assertEqual(refused.get('error', {}).get('data', {}).get('reason'),
                                 'system_prompt_total_too_large', refused)

    async def test_saved_segments_render_again_after_resume(self):
        head = '甲' * 3000
        tail = '乙' * 2500
        text = head + '\n\n' + tail
        async with runtime() as (client, _authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {
                    'protocolVersion': 2,
                    'info': {'name': 'fixture', 'version': '1'},
                    'capabilities': {},
                })
                created = await peer.call('session/new', {
                    'cwd': '/tmp', 'mcpServers': [], 'systemPrompt': append(text),
                })
                sid = created['result']['sessionId']
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {
                    'protocolVersion': 2,
                    'info': {'name': 'fixture', 'version': '1'},
                    'capabilities': {},
                })
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp'})
                self.assertIn('result', resumed, resumed)
                replied = await peer.call('session/prompt', {
                    'sessionId': sid,
                    'idempotencyKey': 'long-system-prompt-resume',
                    'prompt': [{'type': 'text', 'text': 'after reconnect'}],
                })
                self.assertIn('result', replied, replied)
                for _ in range(250):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 1, requests)
            messages = json.dumps(requests[0].get('messages'), ensure_ascii=False)
            self.assertEqual(messages.count(head), 1)
            self.assertEqual(messages.count(tail), 1)


if __name__ == '__main__':
    unittest.main()
