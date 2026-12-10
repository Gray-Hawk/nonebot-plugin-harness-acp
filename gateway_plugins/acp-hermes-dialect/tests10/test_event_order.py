"""A whole turn's publication order on the real ``/acp`` WebSocket (N1, N2).

The dialect publishes a turn as ``user_message`` -> the ``session/prompt`` JSON-RPC receipt ->
the turn's own events (``agent_message_chunk``/``agent_message``/``state_update(idle)``). The
barrier that enforces it lives in ``Insertions.publish``, which only the reply writer calls,
so the race is made real here: the ``user_message`` frame is artificially slowed, which would
let a fast model's delta overtake it if the barrier were released early (or not at all).

Only the model HTTP server is a fixture; the frame order is what the client actually reads.
"""
import asyncio
import unittest

from ._harness import Peer, is_idle, live_preview, runtime, socket, until

from .test_standard_insertion import open_session, prompt


class EventOrder(unittest.IsolatedAsyncioTestCase):
    async def test_user_message_and_the_prompt_receipt_precede_every_turn_event(self):
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                preview = live_preview(authority)
                original_update = preview.update

                async def slow_user_update(session, kind, **fields):
                    if kind == 'user_message':
                        # A slow socket write: the model will have produced its first token
                        # before this frame is on the wire, which is exactly the race.
                        await asyncio.sleep(0.5)
                    return await original_update(session, kind, **fields)

                preview.update = slow_user_update
                try:
                    await ws.send_json({'jsonrpc': '2.0', 'id': 99, 'method': 'session/prompt',
                                        'params': prompt(sid, 'key-order', 'order this turn')})
                    order = []
                    async with asyncio.timeout(30):
                        while True:
                            frame = await ws.receive_json()
                            if frame.get('id') == 99:
                                order.append('receipt')
                                self.assertIn('result', frame, frame)
                                continue
                            update = (frame.get('params') or {}).get('update') or {}
                            if frame.get('method') != 'session/update':
                                continue
                            kind = update.get('sessionUpdate')
                            if kind == 'state_update':
                                kind = update.get('state')  # 'running' or 'idle'
                            order.append(kind)
                            if kind == 'idle':
                                break
                finally:
                    preview.update = original_update

            self.assertIn('user_message', order, order)
            self.assertIn('receipt', order, order)
            # ``running`` may precede the insertion (the protocol says so explicitly); the
            # turn's own content and its idle boundary may not.
            first_event = next(index for index, item in enumerate(order)
                               if item in ('agent_message_chunk', 'agent_message', 'idle'))
            self.assertLess(order.index('user_message'), first_event,
                            f'the turn\'s events overtook its own user_message: {order}')
            self.assertLess(order.index('receipt'), first_event,
                            f'the turn\'s events overtook the session/prompt receipt: {order}')
            self.assertLess(order.index('user_message'), order.index('receipt'),
                            'the prompt answered before its user_message was published')
            await until(lambda: bool(requests), timeout=20)

    async def test_a_turn_that_dies_before_the_hook_still_settles_both_sides(self):
        # A turn can end before ``pre_llm_call`` runs (native refusal, veto, lost turn lease).
        # Hermes then publishes only ``message.complete``: the prompt must be failed *before*
        # the event waits for the barrier, or the prompt waits for the event and the event
        # waits for the prompt's reply - a permanent two-way deadlock.
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                preview = live_preview(authority)
                registry = preview.insertions
                insertion = registry.open(session_id=sid, key='key-orphan', text='died before hook',
                                          authority=authority, owner=preview.transport)
                registry.attach(insertion, 'admission-before-hook')
                preview.running[sid] = 'admission-before-hook'

                async def prompt_side():
                    """What ``prompt()`` (and the reply writer after it) does for this turn."""
                    try:
                        await asyncio.shield(insertion.waiter)
                    finally:
                        registry.publish(insertion)  # the error reply is written

                prompt_task = asyncio.create_task(prompt_side())
                event_task = asyncio.create_task(preview.event({
                    'type': 'message.complete', 'sessionId': sid, 'admissionId': 'admission-before-hook',
                    'durableOutcome': 'failed', 'payload': {'text': 'turn setup failed'},
                }))
                done, pending = await asyncio.wait({prompt_task, event_task}, timeout=10)
                self.assertFalse(pending, 'message.complete deadlocked against the prompt')
                with self.assertRaises(Exception) as caught:
                    prompt_task.result()
                self.assertEqual(caught.exception.body['code'], -32603)
                idle = await peer.wait(is_idle, timeout=15)
                update = idle['params']['update']
                self.assertEqual(update.get('stopReason'), 'error', update)
                self.assertEqual(update['error']['code'], -32603, update)
                self.assertIsNone(registry.get('admission-before-hook'),
                                  'the settled admission leaked in the registry')
                self.assertEqual(requests, [], 'the turn failed before the hook: nothing may reach the model')

                # The same connection still works after the failed turn.
                reply = await peer.call('session/prompt', prompt(sid, 'key-after', 'next turn survives'))
                self.assertIn('result', reply, reply)
                settled = await peer.wait(is_idle, timeout=20)
                self.assertEqual(settled['params']['update'].get('stopReason'), 'end_turn')


if __name__ == '__main__':
    unittest.main()
