"""Pre-compression plus the dynamic ``_meta`` sidecar, replayed together (R2 item 6).

The two features meet on the same durable row: the clean ``content`` is what the transcript
stores and replays as the message, while the ``api_content`` sidecar is what the model sees for
that turn. A rotation compresses the session (the committed row moves to a child tip) between
the first attempt and its retry. The retry must answer the original ``messageId``, insert
nothing, and still find the sidecar on exactly one row.
"""
import asyncio
import json
import unittest

from persistence.conversation.messages import NewMessage

from ._harness import Peer, all_user_rows, runtime, socket

from .test_standard_insertion import open_session

TEXT = 'current clean prompt'
MARKER = 'REFERENCE-ONLY-TASK-NOTES'
META_KEY = 'io.nonebot.harness-acp/turnContext'
PADDING = 'history row that makes the turn exceed the compression threshold. ' * 20


def meta_prompt(sid, key, text, meta):
    return {'sessionId': sid, 'idempotencyKey': key, 'prompt': [{'type': 'text', 'text': text}],
            '_meta': {META_KEY: meta}}


class MetaCompaction(unittest.IsolatedAsyncioTestCase):
    async def test_a_rotation_between_attempt_and_retry_keeps_row_sidecar_and_message_id(self):
        seen = []
        async with runtime(context_length=65_536,
                           compression={'threshold_tokens': 1500, 'in_place': False},
                           on_request=lambda body: seen.append(body)) as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                for index in range(16):
                    store.messages.append(sid, NewMessage(
                        role='user' if index % 2 == 0 else 'assistant', content=f'history-{index} {PADDING}'))
                warm = await peer.call('session/prompt', meta_prompt(sid, 'key-warm', 'warm the session',
                                                                     {'taskNotes': 'WARM-NOTES'}), timeout=60)
                self.assertIn('result', warm, warm)
                async with asyncio.timeout(30):
                    while len(requests) < 1:
                        await asyncio.sleep(0.05)
                first = await peer.call('session/prompt', meta_prompt(
                    sid, 'key-meta', TEXT, {'taskNotes': MARKER, 'recentReferences': '(引用 m:1)'}), timeout=60)
                self.assertIn('result', first, first)
                async with asyncio.timeout(45):
                    while len(requests) < 3:
                        await asyncio.sleep(0.05)
                # The rotation ran: the session's rows now live on a child tip.
                tip = store.lineage.tip(sid) or sid
                self.assertNotEqual(tip, sid, 'the fixture did not rotate the session')
                retry = await peer.call('session/prompt', meta_prompt(
                    sid, 'key-meta', TEXT, {'taskNotes': MARKER, 'recentReferences': '(引用 m:1)'}), timeout=60)
                self.assertIn('result', retry, retry)
                self.assertEqual(retry['result']['messageId'], first['result']['messageId'])
                await asyncio.sleep(0.3)
            rows = [row for row in all_user_rows(store, store.lineage.tip(sid) or sid) if row.content == TEXT]
            self.assertEqual(len(rows), 1, f'the retry inserted the prompt again: {rows}')
            self.assertEqual(rows[0].platform_message_id, first['result']['messageId'])
            self.assertEqual((rows[0].display_metadata or {}).get('acp_prompt_key'), 'key-meta')
            self.assertNotIn(MARKER, rows[0].content)
            self.assertIn(MARKER, rows[0].api_content or '', 'the sidecar did not survive compression')
            # The sidecar rides its own row into the model request exactly once, never merged
            # into a later user message.
            carrying = [body for body in seen
                        if MARKER in json.dumps(body.get('messages') or [], ensure_ascii=False)]
            self.assertTrue(carrying, 'the model never received the sidecar after the retry')
            last = json.dumps(carrying[-1].get('messages'), ensure_ascii=False)
            self.assertEqual(last.count(MARKER), 1, last)


if __name__ == '__main__':
    unittest.main()
