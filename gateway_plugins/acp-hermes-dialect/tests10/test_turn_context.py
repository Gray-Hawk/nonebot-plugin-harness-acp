"""Dynamic ``_meta`` turn context: clean content vs api_content, and its cross-turn replay."""
import asyncio
import json
import unittest

from ._harness import Peer, runtime, socket, user_rows

from .test_standard_insertion import open_session

KEY = 'io.nonebot.harness-acp/turnContext'


def prompt(sid, key, text, meta=None):
    params = {'sessionId': sid, 'idempotencyKey': key, 'prompt': [{'type': 'text', 'text': text}]}
    if meta is not None:
        params['_meta'] = {KEY: meta}
    return params


class TurnContext(unittest.IsolatedAsyncioTestCase):
    async def test_meta_context_is_clean_in_content_and_replayed_from_api_content(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(
                    sid, 'key-m1', 'what is the plan?',
                    {'taskNotes': 'REFERENCE-ONLY-TASK-NOTES', 'recentReferences': '(引用 m:1)'}), timeout=30)
                self.assertIn('result', first, first)
                for _ in range(250):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
                rows = user_rows(store, sid)
                self.assertEqual(len(rows), 1, rows)
                self.assertEqual(rows[0].content, 'what is the plan?')
                self.assertNotIn('REFERENCE-ONLY-TASK-NOTES', json.dumps(rows[0].content))
                self.assertIn('REFERENCE-ONLY-TASK-NOTES', rows[0].api_content or '')
                # A plain turn carries no sidecar.
                second = await peer.call('session/prompt', prompt(sid, 'key-m2', 'second turn'), timeout=30)
                self.assertIn('result', second, second)
                for _ in range(250):
                    if len(requests) >= 2:
                        break
                    await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 2, len(requests))
            first_turn = json.dumps(requests[0].get('messages'), ensure_ascii=False)
            self.assertIn('REFERENCE-ONLY-TASK-NOTES', first_turn)
            # The sidecar belongs to its own turn: the next request replays it with that row,
            # exactly once, and never merges it into the newer user message.
            second_turn = json.dumps(requests[1].get('messages'), ensure_ascii=False)
            self.assertEqual(second_turn.count('REFERENCE-ONLY-TASK-NOTES'), 1)
            self.assertEqual([row.content for row in user_rows(store, sid)],
                             ['what is the plan?', 'second turn'])


if __name__ == '__main__':
    unittest.main()
