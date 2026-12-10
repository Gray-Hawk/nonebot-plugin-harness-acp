"""The idle ``stopReason`` follows the locked ACP v2 schema (N4).

``schema-v2.0.0-beta.4`` makes ``cancelled`` a ``MUST`` when the client's own cancellation ends
foreground work, names ``error`` for a prompt that failed before insertion (the prompt's
response must be an error too), and reserves ``refusal`` for an Agent that itself refused to
continue - which is not what a pre-insertion veto is.
"""
import asyncio
import threading
import unittest

from ._harness import Peer, is_idle, live_preview, runtime, socket, until, user_rows, wait_idle

from .test_standard_insertion import open_session, prompt
from .test_write_failure import database_path, fail_message_inserts, heal_message_inserts


class StopReasons(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_that_wins_before_the_hook_reports_cancelled(self):
        # The cancellation is delivered while the turn is between the claim and its hook, so
        # the hook finds the insertion cancelled and vetoes the turn. The turn's own outcome
        # is the native "completed" (the veto finished it), which must not be read as a
        # refusal: the client asked for this.
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm the turn'))
                self.assertIn('result', warm, warm)
                await wait_idle(peer)
                registry = live_preview(authority).insertions
                original_consume = registry.consume
                entered, allow = threading.Event(), threading.Event()

                def delayed_consume(**kwargs):
                    history = kwargs.get('conversation_history') or []
                    if history and history[-1].get('content') == 'cancel before the hook':
                        entered.set()
                        allow.wait(30)
                    return original_consume(**kwargs)

                registry.consume = delayed_consume
                try:
                    pending = asyncio.create_task(
                        peer.call('session/prompt', prompt(sid, 'key-hc', 'cancel before the hook')))
                    await until(entered.is_set)
                    await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel',
                                        'params': {'sessionId': sid}})
                    reply = await pending
                finally:
                    registry.consume = original_consume
                    allow.set()
                self.assertEqual(reply['error']['code'], -32800, reply)
                idle = await wait_idle(peer, timeout=15)
                update = idle['params']['update']
                self.assertEqual(update.get('stopReason'), 'cancelled', update)
                self.assertNotIn('error', update, update)
                self.assertEqual(len(requests), 1, 'the vetoed turn reached the model')
                self.assertFalse([row for row in user_rows(authority.persistence, sid)
                                  if row.content == 'cancel before the hook'])

    async def test_a_write_failure_reports_error_with_the_prompt_error(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            path = database_path(store)
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                fail_message_inserts(path)
                try:
                    failed = await peer.call('session/prompt', prompt(sid, 'key-wf', 'cannot be written'))
                finally:
                    heal_message_inserts(path)
                self.assertEqual(failed['error']['code'], -32603, failed)
                idle = await wait_idle(peer, timeout=15)
                update = idle['params']['update']
                self.assertEqual(update.get('stopReason'), 'error', update)
                self.assertEqual(update.get('error', {}).get('code'), failed['error']['code'], update)
                self.assertEqual(requests, [], 'a failed insertion must not reach the provider')

    async def test_a_cancellation_after_insertion_reports_cancelled(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                reply = await peer.call('session/prompt', prompt(sid, 'key-after', 'inserted then cancelled'))
                self.assertIn('result', reply, reply)
                await until(lambda: bool(requests), timeout=15)
                await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel',
                                    'params': {'sessionId': sid}})
                await asyncio.sleep(0.3)  # the cancellation must reach the turn before it finishes
                release.set()
                idle = await wait_idle(peer, timeout=20)
                self.assertEqual(idle['params']['update'].get('stopReason'), 'cancelled',
                                 idle['params']['update'])
            self.assertEqual([row.content for row in user_rows(authority.persistence, sid)],
                             ['inserted then cancelled'])


if __name__ == '__main__':
    unittest.main()
