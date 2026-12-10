"""An agent with no database must refuse the insertion (TASK 4, no-DB branch).

Hermes persists nothing when the agent has no storage interface, so the hook's markers
(``_db_persisted``/``_row_id``) never appear. The dialect must answer an insertion error and
never reach the provider; the same prompt then works once a store is present again.
"""
import asyncio
import unittest

from ._harness import Peer, is_update, live_agent, runtime, socket, user_rows, wait_idle

from .test_standard_insertion import open_session, prompt


class NoDatabase(unittest.IsolatedAsyncioTestCase):
    async def test_a_turn_without_a_database_never_claims_an_insertion(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm the turn'))
                self.assertIn('result', warm, warm)
                await wait_idle(peer)
                before = len(requests)
                agent = await live_agent(authority, sid)
                store_handle, db = agent.persistence, agent._session_db
                agent.persistence, agent._session_db = None, None
                try:
                    failed = await peer.call('session/prompt', prompt(sid, 'key-nodb', 'no database here'))
                finally:
                    agent.persistence, agent._session_db = store_handle, db
                self.assertEqual(failed['error']['code'], -32603, failed)
                echo = lambda frame: (is_update(frame, 'user_message')
                                     and 'no database here' in str(frame))
                with self.assertRaises(TimeoutError):
                    await peer.wait(echo, timeout=1.0)
                await asyncio.sleep(0.3)
                self.assertEqual(len(requests), before,
                                 'a refused insertion must not reach the provider')
                # The key stayed usable: with its store back the same key inserts once.
                retry = await peer.call('session/prompt', prompt(sid, 'key-nodb', 'no database here'))
                self.assertIn('result', retry, retry)
                await wait_idle(peer)
            self.assertEqual([row.content for row in user_rows(store, sid)].count('no database here'), 1)


if __name__ == '__main__':
    unittest.main()
