"""Write-failure and no-database refusals: no receipt, no provider call, key stays usable."""
import asyncio
import sqlite3
import unittest

from ._harness import Peer, runtime, socket, user_rows

from .test_standard_insertion import open_session, prompt


def database_path(store):
    from persistence_assembly import store_location
    return store_location(store.scope)


def fail_message_inserts(path):
    """A real SQLite write failure: every transcript insert aborts inside the database."""
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TRIGGER r27_fail_insert BEFORE INSERT ON messages "
                     "BEGIN SELECT RAISE(ABORT, 'r27 injected write failure'); END")
        conn.commit()
    finally:
        conn.close()


def heal_message_inserts(path):
    conn = sqlite3.connect(path)
    try:
        conn.execute('DROP TRIGGER IF EXISTS r27_fail_insert')
        conn.commit()
    finally:
        conn.close()


class WriteFailure(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_write_failure_never_claims_an_insertion(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            path = database_path(store)
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                fail_message_inserts(path)
                try:
                    failed = await peer.call('session/prompt', prompt(sid, 'key-w', 'cannot be written'))
                finally:
                    heal_message_inserts(path)
                self.assertIn('error', failed, failed)
                self.assertEqual(failed['error']['code'], -32603, failed)
                # The text never became a user row. Hermes may store its own withheld
                # placeholder for the vetoed turn; that row is not an insertion and keeps
                # only the placeholder text.
                self.assertFalse([row for row in user_rows(store, sid) if row.content == 'cannot be written'])
                for row in user_rows(store, sid):
                    self.assertIn('withheld_prompt', row.display_metadata or {}, row)
                await asyncio.sleep(0.3)
                self.assertEqual(requests, [], 'a failed insertion must not reach the provider')
                # The key never bound a message: after the store recovers it inserts normally.
                retry = await peer.call('session/prompt', prompt(sid, 'key-w', 'cannot be written'))
                self.assertIn('result', retry, retry)
                self.assertNotIn(retry['result']['messageId'],
                                 [row.platform_message_id for row in user_rows(store, sid)
                                  if 'withheld_prompt' in (row.display_metadata or {})])
            committed = [row for row in user_rows(store, sid)
                         if row.platform_message_id == retry['result']['messageId']]
            self.assertEqual([row.content for row in committed], ['cannot be written'])
            self.assertEqual((committed[0].display_metadata or {}).get('acp_prompt_key'), 'key-w')
            # Exactly one committed copy of the text, whatever native placeholder rows exist.
            self.assertEqual(sum(1 for row in user_rows(store, sid)
                                 if row.content == 'cannot be written'
                                 and row.platform_message_id == retry['result']['messageId']), 1)


if __name__ == '__main__':
    unittest.main()
