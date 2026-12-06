"""Standard /acp only: ordered text blocks, no private layout or budget."""
import unittest

from tests.test_acp_v2_wire import answer, handshake, peer, receive
from nonebot_plugin_harness_acp.core.acp import V2Client


class OrderedBlocksTest(unittest.IsolatedAsyncioTestCase):
    async def test_new_and_resume_preserve_standard_content_blocks(self):
        blocks = [{'type': 'text', 'text': '甲' * 4101}, {'type': 'text', 'text': '乙'}]
        expected = {'cwd': '/tmp', 'systemPrompt': {'mode': 'append', 'content': blocks}}

        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            req = await receive(ws, 'session/new', expected)
            await answer(ws, req, {'sessionId': 'fixture'})
            req = await receive(ws, 'session/resume', {**expected, 'sessionId': 'existing'})
            await answer(ws, req, {'sessionId': 'existing'})

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                self.assertEqual(await client.new_session('/tmp', system_prompt=blocks), 'fixture')
                await client.resume_session('existing', '/tmp', system_prompt=blocks)
