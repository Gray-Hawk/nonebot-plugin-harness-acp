"""A withheld placeholder is not a committed turn (P1-1).

The dialect's own write failure makes Hermes store its native ``withheld_prompt`` row under
the admission's platform id. Neither the live frames nor ``session/resume(replayFrom=start)``
may present that row as an accepted ``user_message``, and the refusal text must not be
published as a normal ``agent_message`` with ``end_turn``.
"""
import asyncio
import unittest

from ._harness import Peer, is_idle, runtime, socket

from .test_standard_insertion import open_session, prompt
from .test_write_failure import database_path, fail_message_inserts, heal_message_inserts


async def drain(ws, seconds=1.0):
    frames = []
    try:
        async with asyncio.timeout(seconds):
            while True:
                frames.append(await ws.receive_json())
    except TimeoutError:
        return frames


class WithheldProjection(unittest.IsolatedAsyncioTestCase):
    async def test_failed_insertion_is_not_projected_as_a_committed_turn(self):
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
                frames = list(peer.frames)
                peer.frames.clear()
                frames += await drain(ws, 1.5)
            updates = [frame['params']['update'] for frame in frames
                       if frame.get('method') == 'session/update']
            kinds = [item['sessionUpdate'] for item in updates]
            self.assertNotIn('user_message', kinds, updates)
            self.assertNotIn('agent_message', kinds, updates)
            idle = [item for item in updates if item.get('sessionUpdate') == 'state_update'
                    and item.get('state') == 'idle']
            self.assertTrue(idle, f'the failed turn never settled: {updates}')
            # A prompt that failed before insertion is ``error`` (the spec names pre-insertion
            # work explicitly) and carries the JSON-RPC error ``session/prompt`` answered;
            # ``refusal`` is only for an Agent that itself refused to continue.
            self.assertEqual(idle[-1].get('stopReason'), 'error', idle[-1])
            self.assertEqual(idle[-1].get('error', {}).get('code'), failed['error']['code'], idle[-1])
            self.assertEqual(requests, [], 'a refused insertion must not reach the provider')

            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {'protocolVersion': 2, 'info': {'name': 'f', 'version': '1'},
                                               'capabilities': {}})
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': [],
                                                             'replayFrom': {'type': 'start'}})
                self.assertIn('result', resumed, resumed)
                replayed = list(peer.frames)
                peer.frames.clear()
                replayed += await drain(ws, 0.5)
            kinds = [frame['params']['update']['sessionUpdate'] for frame in replayed
                     if frame.get('method') == 'session/update']
            self.assertNotIn('user_message', kinds, replayed)
            self.assertNotIn('agent_message', kinds, replayed)


if __name__ == '__main__':
    unittest.main()
