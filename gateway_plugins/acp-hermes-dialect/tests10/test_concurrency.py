"""Same-key concurrency and cross-socket ownership (P0-4, P2-2).

Two frames sent back to back are two real ``session/prompt`` requests on one socket; the
session's inbound gate commits them in arrival order. A second socket attached to the same
session keeps its own pending prompt when the first one disconnects.
"""
import asyncio
import unittest

from ._harness import Peer, admissions, live_preview, runtime, socket, until, user_rows
from .test_standard_insertion import open_session, prompt


class Concurrency(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_same_key_with_different_text_is_a_conflict(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                await ws.send_json({'jsonrpc': '2.0', 'id': 21, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-race-diff', 'text alpha')})
                await ws.send_json({'jsonrpc': '2.0', 'id': 22, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-race-diff', 'text BETA DIFFERENT')})
                replies = {}
                async with asyncio.timeout(30):
                    while len(replies) < 2:
                        frame = await ws.receive_json()
                        if frame.get('id') in (21, 22):
                            replies[frame['id']] = frame
                release.set()
            self.assertIn('result', replies[21], replies[21])
            self.assertEqual(replies[22].get('error', {}).get('code'), -32602, replies[22])
            self.assertEqual([row.content for row in user_rows(store, sid)], ['text alpha'])
            self.assertEqual(replies[21]['result']['messageId'], user_rows(store, sid)[0].platform_message_id)
            await until(lambda: bool(requests), timeout=10)
            self.assertEqual(len(requests), 1, requests)

    async def test_a_same_key_waiter_answers_only_after_the_first_reply_is_published(self):
        # The second request for a key that is still in flight answers the same message id, but
        # only after the first request's own ``user_message`` and receipt are on the wire: the
        # shared barrier must not be skipped just because two waiters exist.
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                side = Peer(ws)
                sid = await open_session(side)
                preview = live_preview(authority)
                original_update = preview.update

                async def slow_user_update(session, kind, **fields):
                    if kind == 'user_message':
                        await asyncio.sleep(0.5)
                    return await original_update(session, kind, **fields)

                preview.update = slow_user_update
                try:
                    await ws.send_json({'jsonrpc': '2.0', 'id': 41, 'method': 'session/prompt',
                                        'params': prompt(sid, 'key-shared', 'one message two waiters')})
                    await ws.send_json({'jsonrpc': '2.0', 'id': 42, 'method': 'session/prompt',
                                        'params': prompt(sid, 'key-shared', 'one message two waiters')})
                    order, replies = [], {}
                    async with asyncio.timeout(40):
                        while 42 not in replies:
                            frame = await ws.receive_json()
                            if frame.get('id') in (41, 42):
                                replies[frame['id']] = frame
                                order.append(f'reply{frame["id"]}')
                                continue
                            update = (frame.get('params') or {}).get('update') or {}
                            if update.get('sessionUpdate') == 'user_message':
                                order.append('user_message')
                finally:
                    preview.update = original_update
            self.assertLess(order.index('user_message'), order.index('reply42'),
                            f'the second waiter answered before the first user_message: {order}')
            self.assertEqual(replies[42]['result']['messageId'],
                             (replies.get(41) or {}).get('result', {}).get('messageId'),
                             f'the two waiters disagree: {replies}')
            rows = user_rows(authority.persistence, sid)
            self.assertEqual([row.content for row in rows], ['one message two waiters'])

    async def test_waiters_of_a_settled_key_all_answer_the_original_message(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-settled', 'answer me once'))
                self.assertIn('result', first, first)
                message_id = first['result']['messageId']
                # Two more requests for the same settled key, back to back: the second lands
                # while the first is still binding, so it waits on that prompt's receipt.
                await ws.send_json({'jsonrpc': '2.0', 'id': 31, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-settled', 'answer me once')})
                await ws.send_json({'jsonrpc': '2.0', 'id': 32, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-settled', 'answer me once')})
                replies = {}
                async with asyncio.timeout(10):
                    while len(replies) < 2:
                        frame = await ws.receive_json()
                        if frame.get('id') in (31, 32):
                            replies[frame['id']] = frame
            for rpc_id in (31, 32):
                self.assertIn('result', replies[rpc_id], replies[rpc_id])
                self.assertEqual(replies[rpc_id]['result']['messageId'], message_id)
            self.assertEqual([row.content for row in user_rows(store, sid)], ['answer me once'])
            # The key is still usable and still answers the same message.
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {'protocolVersion': 2, 'info': {'name': 'f', 'version': '1'},
                                               'capabilities': {}})
                await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                again = await peer.call('session/prompt', prompt(sid, 'key-settled', 'answer me once'))
            self.assertEqual(again['result']['messageId'], message_id)

    async def test_two_back_to_back_prompts_are_committed_in_arrival_order(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                await ws.send_json({'jsonrpc': '2.0', 'id': 41, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-first', 'first prompt')})
                await ws.send_json({'jsonrpc': '2.0', 'id': 42, 'method': 'session/prompt',
                                    'params': prompt(sid, 'key-second', 'second prompt')})
                replies = {}
                async with asyncio.timeout(60):
                    while len(replies) < 2:
                        frame = await ws.receive_json()
                        if frame.get('id') in (41, 42):
                            replies[frame['id']] = frame
            for rpc_id in (41, 42):
                self.assertIn('result', replies[rpc_id], replies[rpc_id])
            rows = user_rows(store, sid)
            self.assertEqual([row.content for row in rows], ['first prompt', 'second prompt'])
            self.assertEqual(replies[41]['result']['messageId'], rows[0].platform_message_id)
            self.assertEqual(replies[42]['result']['messageId'], rows[1].platform_message_id)
            seqs = {row['request_id']: row['seq'] for row in admissions(store, sid)
                    if row['request_id'] in ('key-first', 'key-second')}
            self.assertLess(seqs['key-first'], seqs['key-second'], seqs)

    async def test_one_socket_disconnecting_does_not_cancel_another_sockets_prompt(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as first_ws, socket(client) as second_ws:
                first, second = Peer(first_ws), Peer(second_ws)
                sid = await open_session(first)
                running = await first.call('session/prompt', prompt(sid, 'key-a', 'socket a turn'))
                self.assertIn('result', running, running)
                await second.call('initialize', {'protocolVersion': 2, 'info': {'name': 'f', 'version': '1'},
                                                 'capabilities': {}})
                resumed = await second.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                queued = asyncio.create_task(
                    second.call('session/prompt', prompt(sid, 'key-b', 'socket b turn')))
                await asyncio.sleep(0.3)
                self.assertFalse(queued.done(), 'the second socket prompt should still be queued')
                await first_ws.close()
                # The disconnecting socket must not cancel the other socket's prompt.
                await asyncio.sleep(0.2)
                self.assertFalse(queued.done(), 'one socket disconnect cancelled another socket prompt')
                release.set()
                reply = await queued
                self.assertIn('result', reply, reply)
            self.assertEqual([row.content for row in user_rows(store, sid)],
                             ['socket a turn', 'socket b turn'])


if __name__ == '__main__':
    unittest.main()
