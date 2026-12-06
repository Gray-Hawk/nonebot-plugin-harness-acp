"""Approval lifetime on a loopback ACP connection; no live admin or agent."""
import asyncio
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from tests.test_acp_v2_wire import answer, handshake, peer, update
from nonebot_plugin_harness_acp.core import approvals
from nonebot_plugin_harness_acp.core.acp import ACPDisconnected, ACPError
from nonebot_plugin_harness_acp.core.acp.candidate import Candidate, _Turn

OPTIONS = [
    {'kind': 'allow_once', 'optionId': 'yes', 'name': 'Allow once'},
    {'kind': 'reject_once', 'optionId': 'no', 'name': 'Deny'},
]


async def request_permission(ws, request_id, sid='s'):
    await ws.send_json({'jsonrpc': '2.0', 'id': request_id, 'method': 'session/request_permission',
                        'params': {'sessionId': sid, 'options': OPTIONS,
                                   'subject': {'type': 'command', 'command': 'fixture'}}})


class ApprovalLifetimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(approvals, '_pending', {}))

    @staticmethod
    def publish(payload):
        token = payload['request_id']
        approvals.add_pending(run_id=token, request_id=token, adapter='fixture',
                              scope_desc='isolated', command='fixture', choices=payload['choices'])
        return token

    async def test_idle_atomically_removes_admin_entry_and_rejects_late_answer(self):
        registered = asyncio.Event()
        hold_notify = asyncio.Event()
        result = asyncio.get_running_loop().create_future()
        event_after_idle = asyncio.Event()
        tokens = []

        async def notify(payload):
            tokens.append(self.publish(payload))
            registered.set()
            await hold_notify.wait()

        async def script(ws):
            await handshake(ws)
            new = await ws.receive_json(timeout=1)
            await answer(ws, new, {'sessionId': 's'})
            request = await ws.receive_json(timeout=1)
            self.assertEqual(request['method'], 'session/prompt')
            await answer(ws, request, {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            await request_permission(ws, 77)
            await asyncio.wait_for(registered.wait(), 1)
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            # A later reverse request proves the reader has already consumed idle.
            await request_permission(ws, 78)
            messages = {}
            while 78 not in messages:
                item = await ws.receive_json(timeout=1)
                messages[item['id']] = item['result']['outcome']
            event_after_idle.set()
            if 77 not in messages:
                item = await ws.receive_json(timeout=1)
                messages[item['id']] = item['result']['outcome']
            result.set_result(messages)

        async with peer(script) as url:
            candidate = Candidate(url, '/fixture', 2, '')
            try:
                await candidate.chat(session_key='key', content='fixture', system_prompt='',
                                     idempotency_key='fixture', approval_callback=notify)
                await asyncio.wait_for(event_after_idle.wait(), 1)
                observed = (approvals.pending_count(), candidate.respond(tokens[0], tokens[0], 'once')[0])
                hold_notify.set()
                await asyncio.wait_for(result, 1)
                self.assertEqual(observed, (0, False), 'idle must retire an already published approval')
                self.assertEqual(result.result(), {77: {'outcome': 'cancelled'}, 78: {'outcome': 'cancelled'}})
            finally:
                hold_notify.set()
                await candidate.close()

    async def _wire_lifetime(self, action):
        published = asyncio.get_running_loop().create_future()
        verified = asyncio.Event()
        outcomes = {}

        async def notify(payload):
            published.set_result(self.publish(payload))

        async def script(ws):
            await handshake(ws)
            await answer(ws, await ws.receive_json(timeout=1), {'sessionId': 's'})
            await answer(ws, await ws.receive_json(timeout=1), {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            await request_permission(ws, 5)
            await asyncio.wait_for(asyncio.shield(published), 1)
            if action == 'disconnect':
                await ws.close()
                verified.set()
                return
            if action == 'reattach':
                message = await ws.receive_json(timeout=1)
                self.assertEqual(message['method'], 'session/resume')
                await answer(ws, message, {})
            if action == 'rpc_cancel':
                await ws.send_json({'jsonrpc': '2.0', 'method': '$/cancel_request', 'params': {'requestId': 5}})
            while 5 not in outcomes or (action in {'cancel', 'turn_timeout'} and 'cancel' not in outcomes):
                message = await ws.receive_json(timeout=2)
                if message.get('method') == 'session/cancel':
                    self.assertEqual(message['params'], {'sessionId': 's'})
                    outcomes['cancel'] = True
                else:
                    outcomes[message['id']] = message['result']['outcome']
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            verified.set()

        expiry = 0.08 if action == 'approval_timeout' else 300
        with patch.object(approvals, '_approval_expiry_sec', return_value=expiry):
            async with peer(script) as url:
                candidate = Candidate(url, '/fixture', 0.3 if action == 'turn_timeout' else 2, '')
                chat = asyncio.create_task(candidate.chat(session_key='key', content='fixture', system_prompt='',
                                                          idempotency_key='fixture', approval_callback=notify))
                try:
                    token = await asyncio.wait_for(asyncio.shield(published), 1)
                    self.assertEqual(approvals.peek_acp_permission(token).request_id, token)
                    if action in ('once', 'deny'):
                        self.assertFalse(candidate.respond(token, 'another-request', action)[0])
                        self.assertTrue(candidate.respond(token, token, action)[0])
                        self.assertIsNone(next(iter(approvals._pending.values()), None))
                    elif action == 'reattach':
                        await candidate._client.resume_session('s', '/fixture')
                        self.assertIsNone(next(iter(approvals._pending.values()), None))
                    elif action == 'cancel':
                        chat.cancel()

                    if action == 'disconnect':
                        with self.assertRaises(ACPDisconnected):
                            await chat
                    elif action == 'cancel':
                        with self.assertRaises(asyncio.CancelledError):
                            await chat
                    elif action == 'turn_timeout':
                        with self.assertRaisesRegex(ACPError, 'completion timed out'):
                            await chat
                    else:
                        await chat
                    await asyncio.wait_for(verified.wait(), 1)
                    self.assertIsNone(next(iter(approvals._pending.values()), None))
                    self.assertFalse(candidate.respond(token, token, 'once')[0])
                    if action in ('once', 'deny'):
                        self.assertEqual(outcomes[5], {'outcome': 'selected', 'optionId': 'yes' if action == 'once' else 'no'})
                    elif action != 'disconnect':
                        self.assertEqual(outcomes[5], {'outcome': 'cancelled'})
                finally:
                    await candidate.close()
                    await asyncio.gather(chat, return_exceptions=True)

    async def test_local_turn_cancel(self):
        await self._wire_lifetime('cancel')

    async def test_agent_reverse_request_cancel(self):
        await self._wire_lifetime('rpc_cancel')

    async def test_turn_timeout(self):
        await self._wire_lifetime('turn_timeout')

    async def test_approval_timeout(self):
        await self._wire_lifetime('approval_timeout')

    async def test_reattach_retires_previous_attachment(self):
        await self._wire_lifetime('reattach')

    async def test_disconnect(self):
        await self._wire_lifetime('disconnect')

    async def test_once_option(self):
        await self._wire_lifetime('once')

    async def test_denied_option(self):
        await self._wire_lifetime('deny')

    async def test_other_session_and_successor_keep_their_own_permissions(self):
        registered = asyncio.Queue()

        async def notify(payload):
            registered.put_nowait(self.publish(payload))

        candidate = Candidate('ws://unused.invalid/acp', '/fixture', 2, '')

        def start(sid, mid):
            turn = candidate._turns[sid] = _Turn(notify, None)
            turn.inserted(mid)
            candidate._update(sid, {'sessionUpdate': 'state_update', 'state': 'running'})
            return candidate._capture_permission(sid)

        one, two = start('one', 'u1'), start('two', 'u2')
        def schedule(action, sid):
            return asyncio.create_task(action(sid, {'options': OPTIONS}))

        p1 = schedule(one, 'one')
        old = await asyncio.wait_for(registered.get(), 1)
        p2 = schedule(two, 'two')
        keep = await asyncio.wait_for(registered.get(), 1)
        candidate._update('one', {'sessionUpdate': 'state_update', 'state': 'idle', 'stopReason': 'end_turn'})
        successor = schedule(start('one', 'u3'), 'one')
        current = await asyncio.wait_for(registered.get(), 1)
        self.assertIsNone(await one('one', {'options': OPTIONS}), 'late capture must not bind to successor')
        self.assertEqual(approvals.pending_count(), 2)
        self.assertFalse(candidate.respond(old, old, 'once')[0])
        self.assertTrue(candidate.respond(keep, keep, 'once')[0])
        self.assertTrue(candidate.respond(current, current, 'deny')[0])
        self.assertEqual(await asyncio.gather(p1, p2, successor), [None, 'yes', 'no'])
