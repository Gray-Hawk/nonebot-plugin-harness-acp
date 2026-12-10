"""A key that inserted before a pre-compression must still answer it (P0-3).

Both compression shapes are exercised on the real runtime: in-place compaction archives the
earlier user rows, rotation moves the live rows into a child session. Either way the retry
has to find the original row through the dialect's own ``acp_prompt_key`` across the whole
lineage, instead of executing the prompt a second time.
"""
import asyncio
import unittest

from ._harness import Peer, all_user_rows, runtime, socket, user_rows, wait_idle

from .test_precompression import seed_history
from .test_standard_insertion import open_session, prompt


class CompactionRetry(unittest.IsolatedAsyncioTestCase):
    def start(self, in_place):
        return runtime(context_length=65_536,
                       compression={'threshold_tokens': 1500, 'in_place': in_place})

    async def test_retry_after_in_place_compaction_answers_the_original_message(self):
        async with self.start(in_place=True) as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                seed_history(store, sid)
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm turn'), timeout=60)
                self.assertIn('result', warm, warm)
                await wait_idle(peer, timeout=45)
                compressed = await peer.call('session/prompt', prompt(sid, 'key-comp', 'trigger compression'),
                                             timeout=60)
                self.assertIn('result', compressed, compressed)
                await wait_idle(peer, timeout=45)
                self.assertEqual(store.lineage.tip(sid) or sid, sid, 'in-place must keep the session')
                retry = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm turn'), timeout=60)
            self.assertIn('result', retry, retry)
            self.assertEqual(retry['result']['messageId'], warm['result']['messageId'])
            ids = {row.platform_message_id for row in all_user_rows(store, sid) if row.content == 'warm turn'}
            self.assertEqual(ids - {None}, {warm['result']['messageId']}, ids)

    async def test_retry_after_rotation_answers_the_original_message(self):
        async with self.start(in_place=False) as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                seed_history(store, sid)
                warm = await peer.call('session/prompt', prompt(sid, 'key-warm', 'warm turn'), timeout=60)
                self.assertIn('result', warm, warm)
                await wait_idle(peer, timeout=45)
                compressed = await peer.call('session/prompt', prompt(sid, 'key-comp', 'trigger compression'),
                                             timeout=60)
                self.assertIn('result', compressed, compressed)
                await wait_idle(peer, timeout=45)
                tip = store.lineage.tip(sid) or sid
                self.assertNotEqual(tip, sid, 'rotation must move the live rows to a child')
                after = await peer.call('session/prompt', prompt(sid, 'key-post-rot', 'after rotation'),
                                        timeout=60)
                self.assertIn('result', after, after)
                await wait_idle(peer, timeout=45)
                retry = await peer.call('session/prompt', prompt(sid, 'key-post-rot', 'after rotation'),
                                        timeout=60)
            self.assertIn('result', retry, retry)
            self.assertEqual(retry['result']['messageId'], after['result']['messageId'])
            ids = {row.platform_message_id for row in all_user_rows(store, sid) if row.content == 'after rotation'}
            self.assertEqual(ids - {None}, {after['result']['messageId']}, ids)


if __name__ == '__main__':
    unittest.main()
