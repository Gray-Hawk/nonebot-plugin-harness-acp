"""A socket that disconnects while it has a prompt queued (N3).

The disconnect must mark this socket's prompts *before* their tasks are cancelled: a prompt
whose waiter is cancelled first closes its own registry entry, and the hook then can no longer
find the admission it has to block. The queued turn would run as an unstamped native message
(no ``acp_prompt_key``), and a reconnect retrying the same idempotency key would not find an
inserted row either - it would execute the prompt a second time and write a second user row.
"""
import asyncio
import unittest

from ._harness import Peer, admissions, all_user_rows, is_update, runtime, socket, until, user_rows, wait_idle

from .test_standard_insertion import open_session, prompt

TEXT = 'queued before disconnect'


def terminal(store, sid, request_id):
    for row in admissions(store, sid):
        if row['request_id'] == request_id:
            return str(getattr(row['status'], 'value', row['status'])) == 'terminal'
    return False


class QueuedDisconnect(unittest.IsolatedAsyncioTestCase):
    async def test_a_queued_prompt_is_blocked_and_a_reconnect_retry_runs_it_once(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws_a:
                peer_a = Peer(ws_a)
                sid = await open_session(peer_a)
                first = await peer_a.call('session/prompt', prompt(sid, 'key-d1', 'held turn'))
                self.assertIn('result', first, first)
                await until(lambda: bool(requests), timeout=15)
                queued = asyncio.create_task(peer_a.call('session/prompt', prompt(sid, 'key-d2', TEXT)))
                await until(lambda: any(row['request_id'] == 'key-d2' for row in admissions(store, sid)),
                            timeout=15)
                # Socket A goes away with the second prompt still queued behind the first turn.
                await ws_a.close()
                try:
                    await asyncio.wait_for(queued, timeout=5)
                except Exception:
                    pass
            release.set()
            # The first turn finishes and Hermes drains the queued admission: the hook must
            # veto it (no row, no model call), not let the native text run.
            await until(lambda: terminal(store, sid, 'key-d2'), timeout=20)
            await asyncio.sleep(0.5)
            self.assertFalse([row for row in user_rows(store, sid) if row.content == TEXT],
                             'the queued prompt ran its native text after the disconnect')
            self.assertEqual(len(requests), 1, f'the queued turn reached the model: {len(requests)}')

            async with socket(client) as ws_b:
                peer_b = Peer(ws_b)
                await peer_b.call('initialize', {'protocolVersion': 2, 'info': {'name': 'f', 'version': '1'},
                                                 'capabilities': {}})
                resumed = await peer_b.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                # Resume sends the session's current state snapshot; consume it so the idle
                # awaited below is the retried turn's own.
                await peer_b.wait(lambda frame: is_update(frame, 'state_update'), timeout=10)
                retry = await peer_b.call('session/prompt', prompt(sid, 'key-d2', TEXT))
                self.assertIn('result', retry, retry)
                await wait_idle(peer_b, timeout=25)
                await until(lambda: len(requests) >= 2, timeout=20)
                message_id = retry['result']['messageId']
            rows = [row for row in user_rows(store, sid) if row.content == TEXT]
            self.assertEqual(len(rows), 1, f'the retry did not insert exactly once: {rows}')
            self.assertEqual(rows[0].platform_message_id, message_id)
            self.assertEqual((rows[0].display_metadata or {}).get('acp_prompt_key'), 'key-d2')
            self.assertEqual(len(requests), 2, f'the prompt ran more than once: {len(requests)}')
            # Across the whole lineage the text exists exactly once, with the dialect's own
            # key on it: the blocked native turn left only Hermes' withheld placeholder.
            lineage = [row for row in all_user_rows(store, store.lineage.tip(sid) or sid) if row.content == TEXT]
            self.assertEqual(len(lineage), 1, [(row.id, row.content) for row in lineage])
            self.assertEqual((lineage[0].display_metadata or {}).get('acp_prompt_key'), 'key-d2')
            self.assertEqual(lineage[0].platform_message_id, message_id)


if __name__ == '__main__':
    unittest.main()
