"""System-prompt lifecycle over the real isolated gateway and model HTTP capture."""
import asyncio
import unittest
import uuid

from test_dialect import INITIALIZE, Peer, gateway, live_snapshot, model_gateway, open_session, prompt, socket


def append(*texts):
    return {'systemPrompt': {'mode': 'append', 'content': [{'type': 'text', 'text': s} for s in texts]}}


def system_text(request):
    parts = []
    for item in request['messages']:
        if item['role'] not in ('system', 'developer'):
            continue
        body = item['content']
        parts.extend([body] if isinstance(body, str) else [block['text'] for block in body])
    return '\n'.join(parts)


class SystemPromptTest(unittest.IsolatedAsyncioTestCase):
    async def test_outer_space_is_normalized_consistently_and_not_a_silent_drop(self):
        appendage = 'Fixture outer whitespace policy.'
        async with model_gateway() as (client, _, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                created = await peer.call('session/new', append(f'  {appendage}\n '))
                self.assertIn('result', created)
                sid = created['result']['sessionId']
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid, **append(appendage)}))
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'outer-space')))
                await peer.event('message.complete', 'outer-space')
            self.assertEqual(system_text(requests[-1]).count(appendage), 1)

    async def test_real_compaction_keeps_append_for_next_model_request(self):
        envelope = 'Fixture held through native automatic compaction.'
        fill = 'Some distinct older fixture words to summarize. ' * 120
        settings = {'threshold_tokens': 7_000, 'protect_first_n': 0,
                    'protect_last_n': 2, 'tail_mode': 'legacy', 'in_place': False}
        async with model_gateway(compression_config=settings) as (client, authority, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', append(envelope)))['result']['sessionId']
                for n in range(12):
                    key = f'dialect-fill-{n}'
                    self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, key, f'{key} {fill}')))
                    done = await peer.event('message.complete', key)
                    self.assertEqual(done['durableOutcome'], 'completed', done)
                    if authority.db.get_compression_tip(sid) != sid:
                        break
                target = authority.db.get_compression_tip(sid)
                self.assertNotEqual(target, sid, 'fixture must trigger actual native rotation')
                after = 'Fixture fresh turn after real native rotation.'
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'after-native-rotate', after)))
                self.assertEqual((await peer.event('message.complete', 'after-native-rotate'))['durableOutcome'],
                                 'completed')
                self.assertEqual(system_text(requests[-1]).count(envelope), 1)

    async def test_rotated_tip_uses_logical_append_after_owner_replacement(self):
        # Use native SQLite compaction publication, deliberately with no cached child system
        # prompt. The next real turn must resolve the root's metadata when rebuilding it.
        envelope = 'Fixture survives lineage changes.'
        async with model_gateway() as (client, authority, _, _, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', append(envelope)))['result']['sessionId']
                await peer.call('_hermes/submit', prompt(sid, 'before-rotation'))
                await peer.event('message.complete', 'before-rotation')
            child = 'fixture-rotated-' + uuid.uuid4().hex
            db = authority.db
            self.assertTrue(db.try_acquire_compression_lock(sid, 'fixture', ttl_seconds=30))
            try:
                db.publish_compression_child(parent_session_id=sid, child_session_id=child, source='api_server',
                    messages=[{'role': 'user', 'content': 'fixture compacted summary', '_compressed_summary': True}],
                    compression_lock_holder='fixture')
            finally:
                db.release_compression_lock(sid, 'fixture')
            self.assertEqual(db.get_compression_tip(sid), child)
            self.assertIsNone(db.get_session(child)['system_prompt'])
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid}))
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'after-rotation')))
                self.assertEqual((await peer.event('message.complete', 'after-rotation'))['durableOutcome'], 'completed')
            self.assertEqual(system_text(requests[-1]).count(envelope), 1)
            self.assertIn(envelope, authority.db.get_session(child)['system_prompt'])

    async def test_stale_section_cannot_admit_an_unprotected_turn(self):
        async with model_gateway() as (client, authority, runner, requests, _):
            from hermes_cli.plugins import get_plugin_manager

            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', append('Fixture required appendix.')))['result']['sessionId']
                manager = get_plugin_manager()
                self.assertTrue(manager.unload('acp-hermes-dialect'))
                refused = await peer.call('_hermes/submit', prompt(sid, 'not-admitted'))
                self.assertEqual(refused.get('error', {}).get('data', {}).get('reason'), 'system_prompt_unavailable')
                self.assertEqual(authority.db.get_messages(sid), [])
                self.assertEqual(requests, [])

    async def test_concurrent_nb_wire_fake_keeps_identity_and_reply_envelope_session_scoped(self):
        # Minimal NB-shaped peer only: no NoneBot runtime, adapter import or production delivery.
        identities = [
            'Message Context:\nPlatform: fixture-im\nChat Type: Private\nUser ID: fixture-A',
            'Message Context:\nPlatform: fixture-im\nChat Type: Private\nUser ID: fixture-B',
        ]
        envelope = '<decision_protocol>Respond with JSON fields should_reply and reply_text.</decision_protocol>'
        prompts = ['真实 IM 正文 A', '真实 IM 正文 B']
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws1, socket(client) as ws2:
                peers = [Peer(ws1), Peer(ws2)]
                for peer in peers:
                    init = await peer.call('initialize', INITIALIZE)
                    self.assertEqual(init['result']['capabilities']['session']['systemPrompt'], {})
                created = await asyncio.gather(*[
                    peer.call('session/new', append(identity, envelope)) for peer, identity in zip(peers, identities)])
                self.assertTrue(all('result' in reply for reply in created), created)
                ids = [reply['result']['sessionId'] for reply in created]
                admitted = await asyncio.gather(*[
                    peer.call('_hermes/submit', prompt(sid, 'same-nb-request-key', text))
                    for peer, sid, text in zip(peers, ids, prompts)])
                self.assertTrue(all('result' in reply for reply in admitted), admitted)
                release.set()
                for peer, sid in zip(peers, ids):
                    done = await peer.event('message.complete', 'same-nb-request-key')
                    self.assertEqual((done['sessionId'], done['durableOutcome']), (sid, 'completed'))
                self.assertEqual(len(requests), 2)
                for i, (sid, text) in enumerate(zip(ids, prompts)):
                    request, = [r for r in requests if any(m['role'] == 'user' and text in str(m['content'])
                                                          for m in r['messages'])]
                    combined = system_text(request)
                    self.assertIn(identities[i] + '\n\n' + envelope, combined)
                    self.assertNotIn(identities[1 - i], combined)
                    self.assertEqual(combined.count(envelope), 1)
                    self.assertNotIn(envelope, str([m for m in request['messages'] if m['role'] == 'user']))
                    self.assertEqual([m['content'] for m in authority.db.get_messages(sid) if m['role'] == 'user'], [text])

    async def test_malformed_append_is_refused_before_create_or_attach(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
            before = {r['id'] for r in authority.db.list_sessions_rich()}
            cases = [
                (False, 'invalid_system_prompt'),
                ({'content': []}, 'invalid_system_prompt'),
                ({'mode': 'override', 'content': []}, 'unsupported_system_prompt_mode'),
                (append()['systemPrompt'], 'invalid_system_prompt_content'),
                (append(' \n ')['systemPrompt'], 'invalid_system_prompt_text'),
                (append('\ud800')['systemPrompt'], 'invalid_unicode'),
                (append('x' * 9001)['systemPrompt'], 'system_prompt_total_too_large'),
                (append('<!-- hermes-plugin-sections:end -->')['systemPrompt'], 'invalid_system_prompt_text'),
                ({'mode': 'append', 'content': [{'type': 'resource', 'uri': 'file:///nope'}]},
                 'invalid_system_prompt_content'),
            ]
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                for value, reason in cases:
                    for method, params in [('session/new', {}), ('session/resume', {'sessionId': sid})]:
                        with self.subTest(method=method, reason=reason):
                            reply = await peer.call(method, {**params, 'systemPrompt': value})
                            self.assertEqual(reply.get('error', {}).get('code'), -32602, reply)
                            self.assertEqual(reply['error']['data']['reason'], reason)
                            self.assertTrue(reply['error']['data']['field'].startswith('systemPrompt'))
                self.assertEqual({r['id'] for r in authority.db.list_sessions_rich()}, before)
                denied = await peer.call('_hermes/submit', prompt(sid, 'not-attached'))
                self.assertEqual(denied['error']['data']['reason'], 'not_attached')
                self.assertIn('result', await peer.call('session/new', {'systemPrompt': None}))
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid, 'systemPrompt': None}))

    async def test_combined_native_and_client_prompt_is_segmented_before_new(self):
        async with model_gateway(agent_config={'system_prompt': 'p' * 4000}) as (client, authority, _, _, _):
            before = {r['id'] for r in authority.db.list_sessions_rich()}
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                created = await peer.call('session/new', append('not dropped silently'))
                self.assertIn('result', created, created)
                sid = created['result']['sessionId']
                record = authority.db.sessions.get_model_config_value(
                    sid, 'acp-hermes-dialect.systemPrompt.v1')
                self.assertEqual(len(record['segments']), 2)
                self.assertTrue(all(len(segment) <= 4000 for segment in record['segments']))
                self.assertTrue(record['section'].endswith('not dropped silently'))
                self.assertEqual({r['id'] for r in authority.db.list_sessions_rich()}, before | {sid})

    async def test_unavailable_section_withdraws_capability_and_refuses_append(self):
        async with gateway() as (client, _, manager, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                initialized = await peer.call('initialize', INITIALIZE)
                self.assertEqual(initialized['result']['capabilities'].get('session'), {'systemPrompt': {}})
                self.assertTrue(manager.unload('acp-hermes-dialect'))
                again = await peer.call('initialize', INITIALIZE)
                self.assertNotIn('systemPrompt', again['result']['capabilities'].get('session', {}))
                result = await peer.call('session/new', append('fixture'))
                self.assertEqual(result['error']['data']['reason'], 'system_prompt_unavailable')
                self.assertIn('result', await peer.call('session/new', {}))

    async def test_new_advertises_append_and_reaches_native_system_not_user(self):
        from hermes_constants import get_hermes_home

        persona = 'Fixture SOUL native persona.'
        overlay = 'Fixture native profile system instructions.'
        addendum = 'Fixture per-session addendum 独立。'
        text = '  Fixture canonical user text.  '
        async with model_gateway(agent_config={'system_prompt': overlay}) as (client, authority, _, requests, _):
            (get_hermes_home() / 'SOUL.md').write_text(persona, encoding='utf-8')
            async with socket(client) as ws:
                peer = Peer(ws)
                init = await peer.call('initialize', INITIALIZE)
                self.assertEqual(init['result']['protocolVersion'], 2)
                self.assertEqual(init['result']['capabilities'].get('session'), {'systemPrompt': {}})
                created = await peer.call('session/new', append(addendum))
                self.assertIn('result', created)
                sid = created['result']['sessionId']
                self.assertEqual(authority.db.get_messages(sid), [])
                received = await peer.call('_hermes/submit', prompt(sid, 'system-new', text))
                self.assertIn('result', received)
                self.assertEqual((await peer.event('message.complete', 'system-new'))['durableOutcome'], 'completed')
                request, = requests
                system = system_text(request)
                self.assertIn(persona, system)
                self.assertIn(overlay, system)
                self.assertEqual(system.count(addendum), 1)
                self.assertLess(system.index(persona), system.index(addendum))
                self.assertLess(system.index(overlay), system.index(addendum))
                self.assertNotIn(addendum, str([m for m in request['messages'] if m['role'] == 'user']))
                users = [m['content'] for m in authority.db.get_messages(sid) if m['role'] == 'user']
                self.assertEqual(users, [text])

    async def test_resume_replaces_only_the_session_addendum_at_idle(self):
        original = 'Fixture old appendix.'
        changed = 'Fixture replacement appendix.'
        async with model_gateway() as (client, _, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                created = await peer.call('session/new', append(original))
                self.assertIn('result', created)
                sid = created['result']['sessionId']
                before = await peer.call('_hermes/submit', prompt(sid, 'before'))
                await peer.event('message.complete', 'before')
                for supplied in (append(changed), append(changed), {}, {'systemPrompt': None}):
                    attached = await peer.call('session/resume', {'sessionId': sid, **supplied})
                    self.assertEqual(live_snapshot(attached)['sessionId'], sid, attached)
                retry = await peer.call('_hermes/submit', prompt(sid, 'before'))
                self.assertEqual(retry['result']['admissionId'], before['result']['admissionId'])
                self.assertEqual(len(requests), 1)
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid, **append(changed)}))
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'after')))
                self.assertEqual((await peer.event('message.complete', 'after'))['durableOutcome'], 'completed')
            first, later = map(system_text, requests)
            self.assertEqual(first.count(original), 1)
            self.assertNotIn(changed, first)
            self.assertEqual(later.count(changed), 1)
            self.assertNotIn(original, later)

    async def test_resume_change_refused_while_work_is_running_but_exact_attach_allowed(self):
        async with model_gateway(hold=True) as (client, _, _, requests, release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                initial = append('Fixture original running appendix.')
                sid = (await peer.call('session/new', initial))['result']['sessionId']
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'running')))
                await peer.event('message.start', 'running')
                async with socket(client) as other:
                    other = Peer(other)
                    await other.call('initialize', INITIALIZE)
                    change = await other.call('session/resume', {'sessionId': sid, **append('Refused change.')})
                    self.assertEqual(change.get('error', {}).get('data', {}).get('reason'), 'system_prompt_busy')
                    self.assertEqual((await other.call('_hermes/submit', prompt(sid, 'denied')))
                                     ['error']['data']['reason'], 'not_attached')
                    self.assertIn('result', await other.call('session/resume', {'sessionId': sid, **initial}))
                release.set()
                self.assertEqual((await peer.event('message.complete', 'running'))['durableOutcome'], 'completed')
            self.assertEqual(len(requests), 1)
            self.assertIn('Fixture original running appendix.', system_text(requests[0]))

    async def test_resume_can_apply_a_first_append_to_an_existing_session(self):
        async with model_gateway() as (client, _, _, requests, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'before-first-append')))
                await peer.event('message.complete', 'before-first-append')
                added = 'Fixture first appendix on resume.'
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid, **append(added)}))
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'after-first-append')))
                self.assertEqual((await peer.event('message.complete', 'after-first-append'))['durableOutcome'], 'completed')
            self.assertNotIn(added, system_text(requests[0]))
            self.assertEqual(system_text(requests[1]).count(added), 1)