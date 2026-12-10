"""round-27 R3: one ``Insertion`` lifecycle across submit, attach, cancel, publish, retire.

A1 the commit can outrun its caller: a socket that dies while the admission is still being
   written to SQLite cancels the prompt's task, but Hermes' shielded commit lands anyway. The
   binding has to land with it, or the drained turn runs its unstamped original text and a
   same-key retry executes that text a second time.
A2 every live subscriber of a turn reads the same terminal stop reason, even though the first
   reader retires the registry entry that carries it.
A3 a settle that races a cancel leaves nothing behind.
B1 the first failure recorded for a prompt is the one its waiters receive.
"""
import asyncio
import threading
import unittest

from ._harness import Peer, admissions, all_user_rows, live_preview, runtime, socket, until, \
    user_rows, wait_idle, is_update

from .test_standard_insertion import open_session, prompt
from ._plugin import insertion as insertion_module
from ._plugin import standard as standard_module

TEXT = 'disconnect while the admission commits'
KEY = 'key-r3-mid-submit'


def terminal(store, sid, request_id):
    for row in admissions(store, sid):
        if row['request_id'] == request_id:
            return str(getattr(row['status'], 'value', row['status'])) == 'terminal'
    return False


class SubmitDisconnect(unittest.IsolatedAsyncioTestCase):
    async def test_a_disconnect_during_the_commit_blocks_the_turn_and_the_retry_runs_once(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            original_admit = store.admissions.admit
            in_admit, allow_commit = threading.Event(), threading.Event()

            def paused_admit(*args, **kwargs):
                # Pause the real worker-thread write of Hermes' ``tracked_write`` only here.
                if kwargs.get('request_id') == KEY:
                    in_admit.set()
                    allow_commit.wait(30)
                return original_admit(*args, **kwargs)

            store.admissions.admit = paused_admit
            try:
                async with socket(client) as ws_a:
                    peer_a = Peer(ws_a)
                    sid = await open_session(peer_a)
                    registry = live_preview(authority).insertions
                    pending = asyncio.create_task(
                        peer_a.call('session/prompt', prompt(sid, KEY, TEXT)))
                    # The commit is in flight in a real worker thread ...
                    await until(in_admit.is_set, timeout=15)
                    # ... and the socket dies exactly there. ``standard_dispatch`` cancels the
                    # prompt's task; Hermes' shielded commit keeps running.
                    await ws_a.close()
                    await asyncio.sleep(0.1)
                    allow_commit.set()
                    try:
                        await asyncio.wait_for(pending, timeout=5)
                    except Exception:
                        pass
            finally:
                allow_commit.set()
                store.admissions.admit = original_admit

            # The commit lands and its drain reaches the hook: it has to veto the turn.
            await until(lambda: terminal(store, sid, KEY), timeout=25)
            await asyncio.sleep(0.6)
            rows = user_rows(store, sid)
            self.assertEqual([row for row in rows if row.content == TEXT
                              and not (row.display_metadata or {}).get('acp_prompt_key')], [],
                             'the disconnected commit ran its unstamped original text')
            self.assertEqual(requests, [], 'the disconnected commit reached the model')
            self.assertIsNone(registry.pending_for_key(sid, KEY),
                              'the key stayed busy after the disconnect')
            self.assertEqual(registry.pending(sid), [],
                             'the disconnected prompt leaked in the registry')
            committed = [row for row in admissions(store, sid) if row['request_id'] == KEY]
            self.assertEqual(len(committed), 1, committed)
            self.assertIsNone(registry.get(committed[0]['admission_id']),
                              'the vetoed admission is still addressable in the registry')

            # Reconnect and retry the exact same idempotency key and text.
            async with socket(client) as ws_b:
                peer_b = Peer(ws_b)
                await peer_b.call('initialize', {'protocolVersion': 2, 'info': {'name': 'b', 'version': '1'},
                                                 'capabilities': {}})
                resumed = await peer_b.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                await peer_b.wait(lambda frame: is_update(frame, 'state_update'), timeout=10)
                retry = await peer_b.call('session/prompt', prompt(sid, KEY, TEXT))
                self.assertIn('result', retry, retry)
                await wait_idle(peer_b, timeout=25)
                message_id = retry['result']['messageId']
            await until(lambda: bool(requests), timeout=20)
            await asyncio.sleep(0.3)
            lineage = [row for row in all_user_rows(store, store.lineage.tip(sid) or sid)
                       if row.content == TEXT]
            self.assertEqual(len(lineage), 1,
                             [(row.id, (row.display_metadata or {}).get('acp_prompt_key')) for row in lineage])
            self.assertEqual((lineage[0].display_metadata or {}).get('acp_prompt_key'), KEY)
            self.assertEqual(lineage[0].platform_message_id, message_id)
            self.assertEqual(len(requests), 1, f'the retry ran more than once: {len(requests)}')
            self.assertEqual(registry.pending(sid), [], 'the retry leaked in the registry')
            self.assertIsNone(registry.pending_for_key(sid, KEY))


class TwoSubscribers(unittest.IsolatedAsyncioTestCase):
    async def test_two_live_sockets_read_the_same_cancelled_stop_reason(self):
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws_a, socket(client) as ws_b:
                peer_a, peer_b = Peer(ws_a), Peer(ws_b)
                sid = await open_session(peer_a)
                await peer_b.call('initialize', {'protocolVersion': 2, 'info': {'name': 'b', 'version': '1'},
                                                 'capabilities': {}})
                resumed = await peer_b.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                await wait_idle(peer_b, timeout=10)
                await peer_a.call('session/prompt', prompt(sid, 'key-r3-warm', 'warm the turn'))
                await wait_idle(peer_a, timeout=20)
                await wait_idle(peer_b, timeout=20)

                registry = live_preview(authority).insertions
                original_consume = registry.consume
                entered, allow = threading.Event(), threading.Event()

                def delayed_consume(**kwargs):
                    history = kwargs.get('conversation_history') or []
                    if history and history[-1].get('content') == 'cancel two sockets':
                        entered.set()
                        allow.wait(30)
                    return original_consume(**kwargs)

                registry.consume = delayed_consume
                try:
                    pending = asyncio.create_task(
                        peer_a.call('session/prompt', prompt(sid, 'key-r3-2sock', 'cancel two sockets')))
                    await until(entered.is_set, timeout=15)
                    await ws_a.send_json({'jsonrpc': '2.0', 'method': 'session/cancel',
                                          'params': {'sessionId': sid}})
                    reply = await pending
                    allow.set()
                    idle_a = await wait_idle(peer_a, timeout=20)
                    idle_b = await wait_idle(peer_b, timeout=20)
                finally:
                    registry.consume = original_consume
                    allow.set()
                self.assertEqual(reply['error']['code'], -32800, reply)
                for label, idle in (('a', idle_a), ('b', idle_b)):
                    update = idle['params']['update']
                    self.assertEqual(update.get('stopReason'), 'cancelled', (label, update))
                    self.assertNotIn('error', update, (label, update))
                self.assertEqual(len(requests), 1, 'the vetoed turn reached the model')


class RegistryLifecycleR3(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.insertions = insertion_module()
        self.registry = self.insertions.Insertions()

    async def test_the_terminal_reason_outlives_the_first_observers_close(self):
        # A2: two sockets read the same complete event. The first reader retires the entry;
        # the second must still report the cancellation the prompt was answered with.
        standard = standard_module()
        insertion = self.registry.open(session_id='s1', key='k1', text='cancel me', authority=None)
        self.registry.attach(insertion, 'aid-a2')
        self.registry.cancel_session('s1')
        self.registry.fail_admission('aid-a2', -32603)  # the turn settled "completed" (veto)
        self.registry.publish(insertion)  # the reply path retires the entry
        self.assertIsNone(self.registry.get('aid-a2'))
        self.assertEqual(standard.not_inserted_stop('completed', None,
                                                    self.registry.terminal_failure('aid-a2')),
                         {'stopReason': 'cancelled'})

    async def test_a_settle_during_a_cancel_race_leaves_no_session_entry(self):
        # A3: open -> cancel_session -> settle_existing -> publish.
        insertion = self.registry.open(session_id='s1', key='k1', text='hi', authority=None)
        self.registry.cancel_session('s1')
        insertion.settle_existing('already-settled-aid')
        self.registry.publish(insertion)
        self.assertEqual(self.registry.pending('s1'), [])
        self.assertIsNone(self.registry.get('already-settled-aid'))
        self.assertFalse(self.registry.pending_for_key('s1', 'k1'))

    async def test_attach_after_the_disconnect_publish_keeps_the_turn_reachable(self):
        # A1: ``release_owned`` may publish (and close) the prompt before the commit returns.
        # The late binding must still make the committed turn visible to the hook - without
        # taking the key back or re-arming the echo barrier.
        insertion = self.registry.open(session_id='s1', key='k1', text='hi', authority=None,
                                       owner='socket')
        self.registry.cancel_session('s1', owner='socket')
        self.registry.publish(insertion)
        self.assertTrue(insertion.echo.done())
        self.assertIsNone(self.registry.get('late-aid'))
        self.registry.attach(insertion, 'late-aid')
        self.assertIs(self.registry.get('late-aid'), insertion,
                      'the hook cannot see the turn the commit already made durable')
        self.assertIsNone(self.registry.pending_for_key('s1', 'k1'), 'attach re-took the key')
        self.assertTrue(insertion.echo.done(), 'attach re-armed the echo barrier')

    async def test_a_vetoed_turn_whose_socket_is_gone_is_retired_at_the_publish(self):
        # A1: once the hook vetoed an orphaned turn, the entry has no reader left: it must
        # not wait for a complete event this socket can no longer receive.
        insertion = self.registry.open(session_id='s1', key='k1', text='hi', authority=None,
                                       owner='socket')
        self.registry.attach(insertion, 'aid-veto')
        self.registry.cancel_session('s1', owner='socket')
        insertion.blocked = True  # the hook vetoed the turn
        self.registry.publish(insertion)
        self.assertEqual(self.registry.pending('s1'), [])
        self.assertIsNone(self.registry.get('aid-veto'))

    async def test_a_later_failure_never_replaces_the_first_one(self):
        # B1: the cancellation that answered the prompt is the reason its waiters see, even
        # when the turn's own complete event arrives with a different code.
        insertion = self.registry.open(session_id='s1', key='k1', text='first reason', authority=None)
        self.registry.attach(insertion, 'aid-b1')
        with insertion.guard:
            # Recorded first (a cancellation that already answered this prompt); delivery to
            # the waiter is still queued behind the turn's own complete event.
            insertion.failure = self.insertions.RpcError(-32800, self.insertions.NOT_INSERTED)
        self.registry.fail_admission('aid-b1', -32603)
        await asyncio.sleep(0)
        with self.assertRaises(Exception) as caught:
            insertion.waiter.result()
        self.assertEqual(caught.exception.body['code'], -32800)

    async def test_a_late_reader_of_a_closed_entry_is_a_no_op(self):
        # A2: every socket may retire the same settled entry; the first close owns it and the
        # late ones must neither resurrect it nor change the recorded reason.
        insertion = self.registry.open(session_id='s1', key='k1', text='close once', authority=None)
        self.registry.attach(insertion, 'aid-once')
        self.registry.cancel_session('s1')
        self.registry.fail_admission('aid-once', -32603)
        self.registry.publish(insertion)
        self.assertIsNone(self.registry.get('aid-once'))
        reason = self.registry.terminal_failure('aid-once')
        self.registry.close(insertion)  # a second reader arriving after the first retired it
        self.assertIsNone(self.registry.get('aid-once'))
        self.assertIs(self.registry.terminal_failure('aid-once'), reason)
        self.assertEqual(self.registry.pending('s1'), [])


if __name__ == '__main__':
    unittest.main()
