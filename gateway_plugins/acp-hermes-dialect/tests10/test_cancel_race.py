"""Cancellation and insertion are one critical section (P0-1).

The sync point is the plugin's own official call into ``agent._persist_session``: the test
holds the write open, so the cancellation request provably arrives after the hook's
cancellation check and before the row exists. No probability loop is involved, and the
fixture only wraps the live agent object the hook itself uses.
"""
import asyncio
import threading
import unittest

from ._harness import Peer, is_update, live_agent, runtime, socket, until, user_rows, wait_idle

from .test_standard_insertion import open_session, prompt


class CancelRace(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_inside_the_insertion_cannot_split_the_critical_section(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                # One ordinary turn first: the session then has a cached live agent (which is
                # the object the hook receives) and a real usage anchor.
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm the turn'))
                self.assertIn('result', warm, warm)
                await wait_idle(peer)
                agent = await live_agent(authority, sid)

                entered, allow = threading.Event(), threading.Event()
                original = agent._persist_session

                def held_persist(*args, **kwargs):
                    entered.set()
                    if not allow.wait(30):
                        raise AssertionError('the cancellation race fixture never released the write')
                    return original(*args, **kwargs)

                agent._persist_session = held_persist
                try:
                    pending = asyncio.create_task(
                        peer.call('session/prompt', prompt(sid, 'key-race', 'cancel during insert')))
                    await until(entered.is_set)
                    # The write is in progress: the hook already passed its cancellation
                    # check. Release it from a thread, because the cancel path takes the same
                    # guard the worker holds and would otherwise block the loop.
                    threading.Timer(0.4, allow.set).start()
                    await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel',
                                        'params': {'sessionId': sid}})
                    reply = await pending
                finally:
                    allow.set()
                message_id = reply.get('result', {}).get('messageId')
                self.assertIn('result', reply, reply)
                rows = [row for row in user_rows(store, sid) if row.content == 'cancel during insert']
                self.assertEqual(len(rows), 1, rows)
                self.assertEqual(rows[0].platform_message_id, message_id)
                self.assertEqual((rows[0].display_metadata or {}).get('acp_prompt_key'), 'key-race')

    async def test_cancel_before_the_turn_answers_cancel_and_writes_nothing(self):
        # The other linearization: the cancellation lands while the second prompt is still
        # queued, so it wins and the prompt never gets a message, a frame or a model call.
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-c1', 'held turn')))
                await until(lambda: bool(requests))
                second = asyncio.create_task(
                    peer.call('session/prompt', prompt(sid, 'key-c2', 'cancelled before insert')))
                await asyncio.sleep(0.2)
                await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel',
                                    'params': {'sessionId': sid}})
                reply = await second
                self.assertEqual(reply['error']['code'], -32800, reply)
                release.set()
                self.assertIn('result', await first)
                echo = lambda frame: (is_update(frame, 'user_message')
                                     and 'cancelled before insert' in str(frame))
                with self.assertRaises(TimeoutError):
                    await peer.wait(echo, timeout=1.0)
            self.assertEqual([row.content for row in user_rows(store, sid)], ['held turn'])
            self.assertEqual(len(requests), 1, requests)


if __name__ == '__main__':
    unittest.main()
