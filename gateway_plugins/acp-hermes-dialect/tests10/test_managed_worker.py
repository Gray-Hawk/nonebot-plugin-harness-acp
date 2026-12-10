"""A session that would execute in a managed worker is refused before any commit."""
import unittest

from ._harness import Peer, admissions, runtime, socket, user_rows

from .test_standard_insertion import open_session, prompt


class ManagedWorker(unittest.IsolatedAsyncioTestCase):
    async def test_managed_execution_is_refused_before_the_admission(self):
        async with runtime(config={'gateway': {'managed_workers': True}}) as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                reply = await peer.call('session/prompt', prompt(sid, 'key-mw', 'run out of process'))
                self.assertIn('error', reply, reply)
                self.assertEqual(reply['error']['code'], -32000, reply)
                self.assertEqual(reply['error']['data']['reason'], 'unsupported_execution_backend', reply)
                self.assertEqual([row.content for row in user_rows(store, sid)], [])
                self.assertEqual([row for row in admissions(store, sid) if row['request_id'] == 'key-mw'], [])
                self.assertEqual(requests, [], 'a refused submission must not reach the provider')


if __name__ == '__main__':
    unittest.main()
