"""A key that failed once, then succeeded, then retried must answer the success (P0-2).

The first attempt's SQLite write really aborts (a database trigger), so the failure is the
dialect's own refusal path, not a stubbed return value. The authoritative "already
inserted" index is the durable row's own ``acp_prompt_key``, not the first admission row,
so a third retry cannot mint a second message.
"""
import asyncio
import unittest

from ._harness import Peer, runtime, socket, until, user_rows, wait_idle

from .test_standard_insertion import open_session, prompt
from .test_write_failure import database_path, fail_message_inserts, heal_message_inserts


class RetryAfterFailure(unittest.IsolatedAsyncioTestCase):
    async def test_failed_then_succeeded_then_retried_answers_the_second_message(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            path = database_path(store)
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                fail_message_inserts(path)
                try:
                    first = await peer.call('session/prompt', prompt(sid, 'key-dup', 'hello once'))
                finally:
                    heal_message_inserts(path)
                self.assertEqual(first['error']['code'], -32603, first)
                second = await peer.call('session/prompt', prompt(sid, 'key-dup', 'hello once'))
                self.assertIn('result', second, second)
                await wait_idle(peer)
                third = await peer.call('session/prompt', prompt(sid, 'key-dup', 'hello once'))
                self.assertIn('result', third, third)
            self.assertEqual(third['result']['messageId'], second['result']['messageId'])
            rows = [row for row in user_rows(store, sid) if row.content == 'hello once']
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0].platform_message_id, second['result']['messageId'])
            await until(lambda: bool(requests))
            await asyncio.sleep(0.4)
            self.assertEqual(len(requests), 1, requests)

    async def test_immediate_retry_after_a_refused_turn_is_not_sent_to_the_tombstone(self):
        # No idle wait: the refused turn may still be settling when the client retries.
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            path = database_path(store)
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                fail_message_inserts(path)
                try:
                    first = await peer.call('session/prompt', prompt(sid, 'key-now', 'retry at once'))
                finally:
                    heal_message_inserts(path)
                self.assertEqual(first['error']['code'], -32603, first)
                retry = await peer.call('session/prompt', prompt(sid, 'key-now', 'retry at once'))
                self.assertIn('result', retry, retry)
                await wait_idle(peer)
            committed = [row for row in user_rows(store, sid)
                         if row.platform_message_id == retry['result']['messageId']]
            self.assertEqual([row.content for row in committed], ['retry at once'])
            self.assertEqual(sum(1 for row in user_rows(store, sid) if row.content == 'retry at once'), 1)


if __name__ == '__main__':
    unittest.main()
