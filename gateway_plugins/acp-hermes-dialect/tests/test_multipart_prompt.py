"""Explicit ordered layout on the real isolated dialect/authority/model path."""
import unittest

from test_dialect import INITIALIZE, Peer, extension, live_snapshot, model_gateway, prompt, socket
from test_system_prompt import append, system_text


LAYOUT = 'nb-runs-v1'


def fixed(*texts):
    wire = append(*texts)
    wire['systemPrompt']['_meta'] = {'nousresearch.com/layout': LAYOUT}
    return wire


class MultipartPromptTest(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_legacy_single_rejected_but_fixed_blocks_reach_model_once_after_resume(self):
        from hermes_constants import get_hermes_home

        a = '<session_context>opaque literal A\n' + '甲' * 3500
        b = '<decision_protocol>opaque literal B\n' + '乙' * 1010
        user = '用户正文原样  内部空格\n换行'
        persona = 'Isolated SOUL fixture.'
        profile = 'Isolated native overlay.'
        async with model_gateway(agent_config={'system_prompt': profile}) as (client, authority, _, requests, _):
            (get_hermes_home() / 'SOUL.md').write_text(persona, encoding='utf-8')
            async with socket(client) as ws:
                peer = Peer(ws)
                init = await peer.call('initialize', INITIALIZE)
                self.assertIn(LAYOUT, extension(init['result'])['systemPromptLayouts'])
                rejected = await peer.call('session/new', append(a + '\n\n' + b))
                self.assertEqual(rejected['error']['data']['reason'], 'system_prompt_too_large')
                created = await peer.call('session/new', fixed(a, b))
                self.assertIn('result', created)
                sid = created['result']['sessionId']
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                for body in (fixed(a, b), fixed(a, b), {}):
                    resumed = await peer.call('session/resume', {'sessionId': sid, **body})
                    self.assertEqual(live_snapshot(resumed)['sessionId'], sid)
                self.assertIn('result', await peer.call('_hermes/submit', prompt(sid, 'fixed', user)))
                self.assertEqual((await peer.event('message.complete', 'fixed'))['durableOutcome'], 'completed')
            request, = requests
            system = system_text(request)
            self.assertIn(persona, system)
            self.assertLess(system.index(profile), system.index(a))
            self.assertLess(system.index(a), system.index(b))
            self.assertEqual((system.count(a), system.count(b)), (1, 1))
            self.assertEqual([m['content'] for m in request['messages'] if m['role'] == 'user'], [user])
            self.assertEqual([m['content'] for m in authority.db.get_messages(sid) if m['role'] == 'user'], [user])

    async def test_invalid_layout_or_budget_preserves_prior_append_and_creates_no_session(self):
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', fixed('prior stable first', 'prior stable second')))['result']['sessionId']
                before = {row['id'] for row in authority.db.list_sessions_rich()}
                for candidate, reason in (
                    (fixed('one block'), 'invalid_system_prompt_layout'),
                    (fixed('first', 'second', 'third'), 'invalid_system_prompt_layout'),
                    (fixed('first', ' '), 'invalid_system_prompt_text'),
                    (fixed('first', ' second'), 'invalid_system_prompt_text'),
                    (fixed('first', '\ud800'), 'invalid_unicode'),
                    (fixed('first', 'x' * 4001), 'system_prompt_too_large'),
                    (fixed('甲' * 3950, '乙' * 3950), 'system_prompt_total_too_large'),
                ):
                    for method, params in [('session/new', {}), ('session/resume', {'sessionId': sid})]:
                        with self.subTest(method=method, reason=reason):
                            rejected = await peer.call(method, {**params, **candidate})
                            self.assertEqual(rejected.get('error', {}).get('data', {}).get('reason'), reason, rejected)
                self.assertEqual({row['id'] for row in authority.db.list_sessions_rich()}, before)
                await peer.call('_hermes/submit', prompt(sid, 'after-refusal'))
                await peer.event('message.complete', 'after-refusal')
            system = system_text(requests[-1])
            self.assertIn('prior stable first', system)
            self.assertIn('prior stable second', system)

    async def test_legacy_resume_replaces_the_whole_fixed_layout(self):
        async with model_gateway() as (client, _, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', fixed('first removed', 'second removed')))['result']['sessionId']
                await peer.call('_hermes/submit', prompt(sid, 'multi-turn'))
                await peer.event('message.complete', 'multi-turn')
                resumed = await peer.call('session/resume', {'sessionId': sid, **append('old format next')})
                self.assertIn('result', resumed)
                await peer.call('_hermes/submit', prompt(sid, 'legacy-turn'))
                await peer.event('message.complete', 'legacy-turn')
            first, last = map(system_text, requests)
            self.assertIn('first removed', first)
            self.assertIn('second removed', first)
            self.assertNotIn('first removed', last)
            self.assertNotIn('second removed', last)
            self.assertEqual(last.count('old format next'), 1)
