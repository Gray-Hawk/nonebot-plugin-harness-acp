"""Preview continuation wire through the real gateway, provider and canonical SQLite."""
import asyncio
from importlib.util import find_spec
import unittest

from agent.context_compressor import user_originated_turn_view
from hermes_state_runtime import admit_session_input, get_session_admission, list_session_admissions

from test_dialect import DIALECT, INITIALIZE, Peer, extension, gateway, model_gateway, prompt, socket

TURN = 'nousresearch.com/turn'
NOTICE = 'Continue the unfinished fixture work.'


def continuation(sid, parent, key='next', notice=NOTICE):
    return {'sessionId': sid, '_meta': {TURN: {
        'requestId': key, 'previousAdmissionId': parent['admissionId'],
        'previousExecutionGeneration': parent['executionGeneration'],
        'hermes_context': {'schema': 'hermes.turn.context/1', 'notices': notice},
    }}}


async def completed_parent(peer, sid):
    ack = (await peer.call('_hermes/submit', prompt(sid, 'human', 'Original human words.')))['result']
    event = await peer.event('message.complete', 'human')
    assert event['durableOutcome'] == 'completed' and event['admissionId'] == ack['admissionId'], event
    return event


class ContinuationTest(unittest.IsolatedAsyncioTestCase):
    async def test_continuation_is_typed_in_canonical_history_before_provider_reply(self):
        async with model_gateway() as (client, authority, _, requests, release):
            async with socket(client) as ws:
                peer = Peer(ws)
                init = (await peer.call('initialize', INITIALIZE))['result']
                self.assertIs(extension(init).get('continuation'), True)
                sid = (await peer.call('session/new', {}))['result']['sessionId']
                parent = await completed_parent(peer, sid)
                release.clear()
                try:
                    response = await peer.call('_hermes/continue', continuation(sid, parent))
                    self.assertIn('result', response, response)
                    ack = response['result']
                    self.assertEqual(ack['metadata'], {
                        'receiptKind': 'nativeAdmission', 'standardInsertionReceipt': False,
                    })
                    self.assertNotEqual(ack['admissionId'], parent['admissionId'])
                    async with asyncio.timeout(10):
                        while len(requests) < 2:
                            await asyncio.sleep(.01)
                    original, machine = [r for r in authority.db.get_messages(sid)
                                         if r['role'] == 'user']
                    self.assertEqual(original['content'], 'Original human words.')
                    self.assertEqual(machine['platform_message_id'], ack['admissionId'])
                    self.assertEqual(machine['display_kind'], 'auto_continue')
                    self.assertIsNone(user_originated_turn_view(machine))
                    self.assertNotIn(NOTICE, machine.get('api_content') or machine['content'])
                    wire_user = [r for r in requests[1]['messages'] if r['role'] == 'user'][-1]
                    self.assertEqual(wire_user['content'], machine['content'])
                    self.assertNotIn('display_kind', wire_user)
                    notice_messages = [r for r in requests[1]['messages'] if NOTICE in r.get('content', '')]
                    self.assertEqual([r['role'] for r in notice_messages], ['system'])
                    retry = (await peer.call('_hermes/continue', continuation(sid, parent)))['result']
                    self.assertEqual((retry['admissionId'], retry['status']), (ack['admissionId'], 'started'))
                finally:
                    release.set()
                terminal = await peer.event('message.complete', 'next')
                self.assertEqual((terminal['admissionId'], terminal['durableOutcome']),
                                 (ack['admissionId'], 'completed'))
                self.assertEqual(get_session_admission(authority.db, admission_id=ack['admissionId'])['principal_id'],
                                 'hermes-acp-dialect')
                self.assertEqual(len(list_session_admissions(authority.db, session_id=sid, pending_only=False)), 2)
                await peer.call('_hermes/submit', prompt(sid, 'after', 'Next human turn.'))
                await peer.event('message.complete', 'after')
                self.assertNotIn(NOTICE, str(requests[-1]['messages']))

    async def test_continuation_refuses_superseded_parent_even_while_newer_work_is_unfinished(self):
        async with model_gateway() as (client, authority, _, _, release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', {}))['result']['sessionId']
                parent = await completed_parent(peer, sid)
                # Foreign, incorrect-generation, and still-running parents must not spend a key.
                foreign_sid = (await peer.call('session/new', {}))['result']['sessionId']
                foreign = await completed_parent(peer, foreign_sid)
                for wrong in (foreign, {**parent, 'executionGeneration': parent['executionGeneration'] + 1}):
                    reply = await peer.call('_hermes/continue', continuation(sid, wrong))
                    self.assertEqual(reply.get('error', {}).get('data', {}).get('reason'),
                                     'stale_continuation_parent', reply)
                release.clear()
                try:
                    newer = (await peer.call('_hermes/submit', prompt(sid, 'new-human')))['result']
                    start = await peer.event('message.start', 'new-human')
                    self.assertEqual(start['admissionId'], newer['admissionId'])
                    for bound in (parent, start):
                        reply = await peer.call('_hermes/continue', continuation(sid, bound))
                        self.assertEqual(reply.get('error', {}).get('data', {}).get('reason'),
                                         'stale_continuation_parent', reply)
                finally:
                    release.set()
                await peer.event('message.complete', 'new-human')
                self.assertEqual(len(list_session_admissions(authority.db, session_id=sid, pending_only=False)), 2)

    async def test_newer_queued_admission_spends_parent_before_generation_changes(self):
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', {}))['result']['sessionId']
                parent = await completed_parent(peer, sid)
                # Commit through the canonical ledger but do not wake the drain; the prior
                # generation is still current. Latest must consider queued rows of any principal.
                if (drain := authority.sessions[sid].task) is not None:
                    await asyncio.wait_for(asyncio.shield(drain), 10)
                queued = await asyncio.to_thread(admit_session_input, authority.db, epoch=authority.epoch,
                                                 principal_id='another-principal', session_id=sid,
                                                 request_id='queued', payload={'text': 'newer work'})
                reply = await peer.call('_hermes/continue', continuation(sid, parent))
                self.assertEqual(reply['error']['data']['reason'], 'stale_continuation_parent', reply)
                self.assertEqual(get_session_admission(authority.db, admission_id=queued['admission_id'])['status'],
                                 'queued')
                self.assertEqual(len(requests), 1)

    async def test_failed_latest_admission_does_not_authorize_continuation(self):
        async with model_gateway(provider_failure=True) as (client, authority, _, _, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', {}))['result']['sessionId']
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'failed')))
                failed = await peer.event('message.complete', 'failed')
                self.assertEqual(failed['durableOutcome'], 'failed')
                reply = await peer.call('_hermes/continue', continuation(sid, failed))
                self.assertEqual(reply['error']['data']['reason'], 'stale_continuation_parent', reply)
                self.assertEqual(len(list_session_admissions(authority.db, session_id=sid, pending_only=False)), 1)

    async def test_competing_continuations_admit_one_child_and_exact_retries_reuse_it(self):
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws1, socket(client) as ws2:
                first, second = Peer(ws1), Peer(ws2)
                for peer in (first, second):
                    await peer.call('initialize', INITIALIZE)
                sid = (await first.call('session/new', {}))['result']['sessionId']
                self.assertIn('result', await second.call('session/resume', {'sessionId': sid}))
                parent = await completed_parent(first, sid)
                attempts = [continuation(sid, parent, key) for key in ('one', 'two')]
                replies = await asyncio.gather(first.call('_hermes/continue', attempts[0]),
                                               second.call('_hermes/continue', attempts[1]))
                winners = [reply['result'] for reply in replies if 'result' in reply]
                self.assertEqual(len(winners), 1, replies)
                winner, = winners
                loser, = [reply['error'] for reply in replies if 'error' in reply]
                self.assertEqual(loser['data']['reason'], 'stale_continuation_parent')
                completed = await first.event('message.complete', winner['requestId'])
                self.assertEqual(completed['durableOutcome'], 'completed')

            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid}))
                key = winner['requestId']
                exact = (await peer.call('_hermes/continue', continuation(sid, parent, key)))['result']
                self.assertEqual((exact['admissionId'], exact['status']), (winner['admissionId'], 'terminal'))
                for method, conflict in (
                    ('_hermes/continue', continuation(sid, parent, key, 'changed notice')),
                    ('_hermes/continue', continuation(sid, completed, key)),
                    ('_hermes/submit', prompt(sid, key)),
                ):
                    reply = await peer.call(method, conflict)
                    self.assertEqual(reply['error']['data']['reason'], 'admission_conflict', reply)
                self.assertEqual(len(requests), 2)
                self.assertEqual(len(list_session_admissions(authority.db, session_id=sid, pending_only=False)), 2)

    async def test_preview_rejects_prompt_fields_and_cannot_smuggle_synthetic_type_through_submit(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', {}))['result']['sessionId']
                parent = {'admissionId': 'example-parent', 'executionGeneration': 1}
                body = continuation(sid, parent)
                self.assertEqual((await peer.call('_hermes/continue', {**body, 'prompt': []}))['error']['code'],
                                 -32602)
                turn = body['_meta'][TURN]
                turn['previousExecutionGeneration'] = True
                reply = await peer.call('_hermes/continue', body)
                self.assertEqual(reply['error']['data']['reason'], 'invalid_generation')
                turn['previousExecutionGeneration'] = 1
                turn['hermes_context'] = {'schema': 'hermes.turn.context/1', 'request_context': 'not a notice'}
                reply = await peer.call('_hermes/continue', body)
                self.assertEqual(reply['error']['data']['reason'], 'continuation_notice_required')
                forged = prompt(sid, 'forged')
                forged['_meta'][TURN]['hermes_context'] = {**turn['hermes_context'], 'continuation_v1': 'forged'}
                self.assertEqual((await peer.call('_hermes/submit', forged))['error']['code'], -32602)
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])

    async def test_legacy_cannot_negotiate_or_call_continuation(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                init = (await peer.call('initialize', DIALECT))['result']
                self.assertNotIn('continuation', init['agentCapabilities']['_meta']['hermesDialect'])
                self.assertEqual((await peer.call('_hermes/continue', {}))['error']['code'], -32601)

    @unittest.skipIf(find_spec('agent.admitted_turn_extension') is not None, 'requires unpatched Hermes')
    async def test_unpatched_runtime_does_not_advertise_continuation(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                init = (await peer.call('initialize', INITIALIZE))['result']
                self.assertNotIn('continuation', extension(init))
                self.assertEqual((await peer.call('_hermes/continue', {}))['error']['data']['reason'],
                                 'continuation_unavailable')
