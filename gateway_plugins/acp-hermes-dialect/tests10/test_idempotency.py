"""Idempotency and conflict rules for the standard prompt key, on the real 1.0 store."""
import asyncio
import unittest

from ._harness import Peer, runtime, socket, user_rows

from .test_standard_insertion import open_session, prompt


class Idempotency(unittest.IsolatedAsyncioTestCase):
    async def test_same_key_different_text_is_a_conflict(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-c', 'original text'))
                self.assertIn('result', first, first)
                conflict = await peer.call('session/prompt', prompt(sid, 'key-c', 'different text'))
                self.assertEqual(conflict['error']['code'], -32602, conflict)
                # The original binding survives the conflict.
                again = await peer.call('session/prompt', prompt(sid, 'key-c', 'original text'))
                self.assertEqual(again['result']['messageId'], first['result']['messageId'])
            self.assertEqual([row.content for row in user_rows(store, sid)], ['original text'])

    async def test_same_text_different_keys_are_two_messages(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-d1', 'same words'))
                second = await peer.call('session/prompt', prompt(sid, 'key-d2', 'same words'))
            self.assertIn('result', second, second)
            self.assertNotEqual(first['result']['messageId'], second['result']['messageId'])
            rows = user_rows(store, sid)
            self.assertEqual([row.content for row in rows], ['same words', 'same words'])
            self.assertEqual(len({row.platform_message_id for row in rows}), 2)

    async def test_concurrent_same_key_inserts_once_and_answers_identically(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                body = prompt(sid, 'key-e', 'racing prompt')
                await ws.send_json({'jsonrpc': '2.0', 'id': 11, 'method': 'session/prompt', 'params': body})
                await ws.send_json({'jsonrpc': '2.0', 'id': 12, 'method': 'session/prompt', 'params': body})
                replies = {}
                async with asyncio.timeout(30):
                    while len(replies) < 2:
                        frame = await ws.receive_json()
                        if frame.get('id') in (11, 12):
                            replies[frame['id']] = frame
                for reply in replies.values():
                    self.assertIn('result', reply, reply)
                self.assertEqual(replies[11]['result']['messageId'], replies[12]['result']['messageId'])
                async with asyncio.timeout(10):
                    while not requests:
                        await asyncio.sleep(0.02)
                release.set()
            rows = user_rows(store, sid)
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0].content, 'racing prompt')
            self.assertEqual(len(requests), 1, requests)

    async def test_a_settled_key_is_recovered_from_the_store_after_reconnect(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-f', 'reconnect me'))
                self.assertIn('result', first, first)
            async with socket(client) as ws:
                peer = Peer(ws)
                assert 'result' in await peer.call('initialize', {
                    'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {}})
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                again = await peer.call('session/prompt', prompt(sid, 'key-f', 'reconnect me'))
            self.assertIn('result', again, again)
            self.assertEqual(again['result']['messageId'], first['result']['messageId'])
            self.assertEqual([row.content for row in user_rows(store, sid)], ['reconnect me'])


if __name__ == '__main__':
    unittest.main()
