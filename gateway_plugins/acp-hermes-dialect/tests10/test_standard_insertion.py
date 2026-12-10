"""Standard ACP v2 insertion on the real 1.0 runtime: durable row before the model."""
import asyncio
import json
import unittest

from ._harness import Peer, admissions, runtime, socket, user_rows


async def open_session(peer):
    assert 'result' in await peer.call('initialize', {
        'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {}})
    reply = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []})
    return reply['result']['sessionId']


def prompt(sid, key, text):
    return {'sessionId': sid, 'idempotencyKey': key, 'prompt': [{'type': 'text', 'text': text}]}


def is_user_message(frame):
    return (frame.get('method') == 'session/update'
            and frame['params']['update'].get('sessionUpdate') == 'user_message')


async def until(predicate, *, timeout=10, step=0.02):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(step)


class StandardInsertion(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_has_a_durable_row_before_the_model_call(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                reply = await peer.call('session/prompt', prompt(sid, 'key-1', 'hello durable world'))
                self.assertIn('result', reply, reply)
                aid = reply['result']['messageId']
                echo = await peer.wait(is_user_message)
                self.assertEqual(echo['params']['update']['messageId'], aid)

            rows = user_rows(store, sid)
            self.assertEqual(len(rows), 1, rows)
            self.assertEqual(rows[0].platform_message_id, aid)
            self.assertEqual(rows[0].content, 'hello durable world')
            metadata = rows[0].display_metadata or {}
            self.assertEqual(metadata.get('acp_prompt_key'), 'key-1')
            self.assertTrue(metadata.get('acp_prompt_fingerprint'))
            self.assertTrue(metadata.get('gateway_input_owner'))
            # The receipt is already durable when the prompt answers: the model call, which
            # happens after it, must find the row in place and carry the same text.
            for _ in range(250):
                if requests:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 1, requests)
            self.assertIn('hello durable world',
                          json.dumps(requests[0].get('messages'), ensure_ascii=False))
            self.assertEqual(len(user_rows(store, sid)), 1)

    async def test_exact_retry_answers_the_original_message_id_once(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-2', 'retry me'))
                self.assertIn('result', first, first)
                second = await peer.call('session/prompt', prompt(sid, 'key-2', 'retry me'))
                self.assertIn('result', second, second)
            self.assertEqual(first['result']['messageId'], second['result']['messageId'])
            rows = user_rows(store, sid)
            self.assertEqual(len(rows), 1, rows)
            for _ in range(250):
                if requests:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 1, requests)

    async def test_cancelled_before_insertion_answers_cancel_and_writes_nothing(self):
        # The first turn is genuinely in flight (its completion is held), so the second
        # prompt is still queued when the cancellation lands: the cancellation wins.
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-3a', 'held turn')))
                for _ in range(200):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(requests, 'the first prompt never reached the model')
                second = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-3b', 'cancelled before insert')))
                await asyncio.sleep(0.2)
                await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel', 'params': {'sessionId': sid}})
                reply = await second
                self.assertEqual(reply['error']['code'], -32800, reply)
                release.set()
                first_reply = await first
            self.assertIn('result', first_reply, first_reply)
            texts = [row.content for row in user_rows(store, sid)]
            self.assertEqual(texts, ['held turn'], texts)
            self.assertEqual(len(requests), 1, requests)

    async def test_cancelled_before_insertion_keeps_its_key_retryable(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-4a', 'held turn')))
                for _ in range(200):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
                second = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-4b', 'retry after cancel')))
                await asyncio.sleep(0.2)
                await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel', 'params': {'sessionId': sid}})
                cancelled = await second
                self.assertEqual(cancelled['error']['code'], -32800, cancelled)
                # The native cancel of the queued admission settles it; only then is the key
                # free again (a pre-insertion error never binds a message).
                async with asyncio.timeout(10):
                    while not [r for r in admissions(store, sid)
                               if r['request_id'] == 'key-4b' and str(getattr(r['status'], 'value', r['status'])) == 'terminal']:
                        await asyncio.sleep(0.02)
                retry = await peer.call('session/prompt', prompt(sid, 'key-4b', 'retry after cancel'))
                self.assertIn('result', retry, retry)
                await first
                release.set()
            self.assertEqual([row.content for row in user_rows(store, sid)],
                             ['held turn', 'retry after cancel'])
            self.assertEqual(retry['result']['messageId'],
                             user_rows(store, sid)[-1].platform_message_id)

    async def test_two_prompts_each_get_their_own_durable_row(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-5a', 'first prompt'))
                self.assertIn('result', first, first)
                second = await peer.call('session/prompt', prompt(sid, 'key-5b', 'second prompt'))
                self.assertIn('result', second, second)
            self.assertNotEqual(first['result']['messageId'], second['result']['messageId'])
            rows = user_rows(store, sid)
            self.assertEqual([row.content for row in rows], ['first prompt', 'second prompt'], rows)
            self.assertEqual([row.platform_message_id for row in rows],
                             [first['result']['messageId'], second['result']['messageId']])
            for row in rows:
                self.assertEqual((row.display_metadata or {}).get('gateway_input_owner') is not None, True)
            for _ in range(250):
                if len(requests) == 2:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(len(requests), 2, requests)

    async def test_queued_prompt_is_not_resolved_by_admission_or_turn_start(self):
        # No admission ACK, claim or ``message.start`` settles a prompt: while the first
        # turn holds the session, the second prompt keeps waiting and has no row.
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                first = await peer.call('session/prompt', prompt(sid, 'key-6a', 'held turn'))
                self.assertIn('result', first, first)
                second = asyncio.create_task(peer.call('session/prompt', prompt(sid, 'key-6b', 'still queued')))
                await asyncio.sleep(0.4)
                self.assertFalse(second.done(), 'the queued prompt was settled before its row existed')
                self.assertEqual([row.content for row in user_rows(store, sid)], ['held turn'])
                release.set()
                reply = await second
            self.assertIn('result', reply, reply)
            self.assertEqual([row.content for row in user_rows(store, sid)],
                             ['held turn', 'still queued'])

    async def test_cancelled_after_insertion_keeps_the_durable_row(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                reply = await peer.call('session/prompt', prompt(sid, 'key-7', 'inserted then cancelled'))
                self.assertIn('result', reply, reply)
                aid = reply['result']['messageId']
                rows = user_rows(store, sid)
                self.assertEqual(len(rows), 1, rows)
                await ws.send_json({'jsonrpc': '2.0', 'method': 'session/cancel', 'params': {'sessionId': sid}})
                await asyncio.sleep(0.3)
                # A cancellation after the insertion only affects execution: the row stays,
                # with its owner and idempotency metadata, and no second row appears.
                rows = user_rows(store, sid)
                self.assertEqual([row.content for row in rows], ['inserted then cancelled'])
                self.assertEqual(rows[0].platform_message_id, aid)
                self.assertEqual((rows[0].display_metadata or {}).get('acp_prompt_key'), 'key-7')
                retry = await peer.call('session/prompt', prompt(sid, 'key-7', 'inserted then cancelled'))
                self.assertEqual(retry['result']['messageId'], aid)
                release.set()
            self.assertEqual(len(user_rows(store, sid)), 1)


if __name__ == '__main__':
    unittest.main()
