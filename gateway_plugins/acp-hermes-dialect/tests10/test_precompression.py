"""Turn-start pre-compression (in-place and rotation) must see the committed prompt.

The only fixture is the model HTTP server, which is also the summary model: every
completion is observed before it is answered, so "the summary was requested only after the
current prompt had a real row" is checked at the moment the request arrives.

Hermes' first turn in a session cannot pre-compress (no real usage to anchor the estimate
on), so the session is warmed with one ordinary turn and the measured turn is the second.
"""
import asyncio
import json
import unittest

from persistence.conversation.messages import NewMessage

from ._harness import Peer, admissions, runtime, socket, user_rows

from .test_standard_insertion import open_session, prompt

PADDING = 'history row that makes the turn exceed the compression threshold. ' * 20
STATE = {}


def seed_history(store, sid, rows=16):
    for index in range(rows):
        store.messages.append(sid, NewMessage(
            role='user' if index % 2 == 0 else 'assistant', content=f'history-{index} {PADDING}'))


def observe_requests(body):
    """Runs inside the model fixture, before the request is answered."""
    store = STATE.get('store')
    if store is None:
        return
    STATE.setdefault('seen', []).append({
        'carries_prompt': 'current clean prompt' in json.dumps(body.get('messages') or [], ensure_ascii=False),
        'rows': [row.content for row in user_rows(store, STATE['sid'])],
    })


class PreCompression(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, *, in_place):
        STATE.clear()
        async with runtime(context_length=65_536,
                           compression={'threshold_tokens': 1500, 'in_place': in_place},
                           on_request=observe_requests) as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                seed_history(store, sid)
                STATE.update(store=store, sid=sid)
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm the session'), timeout=60)
                self.assertIn('result', warm, warm)
                async with asyncio.timeout(30):
                    while len(requests) < 1:
                        await asyncio.sleep(0.05)
                reply = await peer.call('session/prompt', prompt(sid, 'key-p', 'current clean prompt'), timeout=60)
                self.assertIn('result', reply, reply)
                aid = reply['result']['messageId']
                # The measured turn continues after the receipt: summary first, then the model.
                try:
                    async with asyncio.timeout(45):
                        while len(requests) < 3 or not any(item['carries_prompt'] for item in STATE['seen']):
                            await asyncio.sleep(0.05)
                except TimeoutError:
                    self.fail(f'the measured turn never reached the model ({len(requests)} requests)')
            self.assertGreaterEqual(len(requests), 3, 'compression did not run before the model call')
            checked = 0
            for item in STATE['seen']:
                if not item['carries_prompt']:
                    continue
                checked += 1
                self.assertIn('current clean prompt', item['rows'],
                              'the summary/model saw an uncommitted prompt')
            self.assertGreaterEqual(checked, 2, 'expected the summary and the main call')
            tip = store.lineage.tip(sid) or sid
            rows = user_rows(store, tip)
            self.assertEqual([row.content for row in rows].count('current clean prompt'), 1, rows)
            active = [row for row in rows if row.platform_message_id == aid]
            self.assertEqual(len(active), 1, rows)
            metadata = active[0].display_metadata or {}
            self.assertEqual(metadata.get('acp_prompt_key'), 'key-p')
            self.assertTrue(metadata.get('acp_prompt_fingerprint'))
            self.assertTrue(metadata.get('gateway_input_owner'))
            # in-place keeps the physical session; rotation moves the live tip to a child.
            self.assertEqual((tip == sid), in_place, (tip, sid))

    async def test_in_place_compression_keeps_the_committed_row(self):
        await self.run_case(in_place=True)

    async def test_rotation_compression_keeps_the_committed_row(self):
        await self.run_case(in_place=False)


if __name__ == '__main__':
    unittest.main()
