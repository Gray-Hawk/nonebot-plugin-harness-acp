"""Production host boundary: actual ACP wire and actual delivery ledger, no live services."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from tests._ledger_assertions import list_components
from tests import _bootstrap  # noqa: F401
from tests._acp_scopes import attached_scope
from tests.test_acp_v2_wire import answer, handshake, peer, update
from nonebot_plugin_harness_acp import config, mcp
from nonebot_plugin_harness_acp.core import approvals, control_intent
from nonebot_plugin_harness_acp.core import acp_client as client
from nonebot_plugin_harness_acp.core.inflight import make_inflight_key

from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger, make_scope_key
from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl


def native_deliveries(path, ledger):
    with sqlite3.connect(path) as conn:
        keys = conn.execute('SELECT delivery_id FROM delivery_ledger ORDER BY rowid').fetchall()
    return [ledger.get_delivery(row[0]) for row in keys]


class HostTests(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        close = getattr(client.acp_client, 'close_acp', None)
        if close is not None:
            await close()

    async def test_compat_mode_selects_the_standard_content_route_at_the_public_boundary(self):
        from nonebot_plugin_harness_acp.core.acp.host import ProductionHost

        key = 'io.nonebot.harness-acp/turnContext'
        dynamic = {'recentReferences': 'm:12#0', 'taskNotes': 'note-token', 'pinnedTasks': 'anchor-token'}
        cases = (
            ({}, None, None, ('m:23', 'm:12#0', 'note-token', 'anchor-token')),
            ({'prompt': {'_meta': {key: {'version': 1}}}}, True, ['recentReferences'], ('m:12#0',)),
            ({'prompt': {'_meta': {key: {'version': 1}}}}, None, [], None),
            ({'prompt': {'_meta': {key: {'version': 2}}}}, None, [], ()),
        )
        for session_caps, force, include, expected in cases:
            captured = []

            async def script(ws):
                await handshake(ws, capabilities={'session': session_caps})
                new = await ws.receive_json(timeout=2)
                await answer(ws, new, {'sessionId': 's'})
                req = await ws.receive_json(timeout=2)
                captured.append(req['params'])
                await answer(ws, req, {'messageId': 'u'})
                await update(ws, 's', 'state_update', state='running')
                await update(ws, 's', 'agent_message', messageId='a', content=[{'type': 'text', 'text': 'ok'}])
                await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')

            with self.subTest(caps=session_caps, force=force, include=include), tempfile.TemporaryDirectory() as tmp:
                async with peer(script) as url:
                    options = {} if force is None else {'agent_acp_compat_mode': force}
                    if include is not None:
                        options['agent_acp_compat_include'] = include
                    host = ProductionHost(config.Config(agent_acp_backend='standard', agent_acp_url=url, **options))
                    tracker = DeliveryLedger(Path(tmp) / 'ledger.db')
                    try:
                        result = await host.chat(tracker=tracker, session_key='compat', content='(引用：quoted m:13) human',
                            prompt_blocks=[{'type': 'text', 'text': 'fixture policy'}],
                            scope={'adapter': 'onebotv11', 'group_id': '7', 'user_id': '42',
                                'is_private': False, 'bot_self_id': '99', 'delivery_generation': 0,
                                'source_event_id': None, 'expect_structured': False},
                            approval_callback=None, activity_callback=None, turn_context=dynamic,
                            memory_block='m:23')
                        self.assertEqual(result.raw_text, 'ok')
                    finally:
                        tracker.close()
                        await host.close()
                params, = captured
                self.assertEqual(params['prompt'][0], {'type': 'text', 'text': '(引用：quoted m:13) human'})
                self.assertEqual(params['prompt'][1], {'type': 'text', 'text': '\n\nMessage Context:\nPlatform: onebotv11\nChat Type: Group\nUser ID: 42\nGroup ID: 7\n\n'})
                if expected is None:
                    self.assertEqual(len(params['prompt']), 2)
                    self.assertEqual(set(params['_meta'][key]), {'memory', *dynamic})
                    self.assertNotIn('quoted m:13', json.dumps(params['_meta']))
                else:
                    self.assertNotIn('_meta', params)
                    auxiliary = params['prompt'][2:]
                    markers = ('m:23', 'm:12#0', 'quoted m:13', 'note-token', 'anchor-token')
                    self.assertEqual(tuple(m for m in markers if any(m in b['text'] for b in auxiliary)), expected)
                    self.assertEqual(len(auxiliary), len(expected))

    def test_acp_is_explicit_and_uses_separate_credentials(self):
        for options in ({}, {'agent_api_key': 'http-only'}):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                config.Config(agent_acp_backend='standard',
                              agent_acp_url='wss://agent.example/acp', **options)

    async def test_unowned_approval_token_is_not_sent_to_http(self):
        token = 'acp-' + '7' * 32
        with patch.object(approvals, '_pending', {}), patch('httpx.AsyncClient.send') as http:
            approvals.add_pending(run_id=token, request_id=token, adapter='onebotv11', scope_desc='fixture',
                                  command='fixture', choices=['once', 'deny'])
            self.assertIsNotNone(approvals.peek_acp_permission(token))
            ok, _ = await client.ACPClient().respond_approval(run_id=token, request_id='late', choice='once')
            self.assertFalse(ok)
            http.assert_not_called()

    def test_only_a_valid_exact_route_receipt_carries_control_values(self):
        from nonebot_plugin_harness_acp.core.acp.host import _accept_control_receipt, _Request

        key = make_inflight_key('onebotv11', False, '42', '7')
        request = _Request(key)
        first = {'body': 'before tool', 'should_reply': True}
        second = {'body': 'after tool', 'should_reply': True}
        receipt = submit_control_impl(SubmitControlInput(adapter='milky', group_id='7', not_final=True),
                                      scope=attached_scope('milky'), interface='acp-standard').model_dump()
        for changes in ({'target_id': 'other'}, {'scope': 'private'}, {'domain': 'qq'}, {'pending': 2},
                        {'control': None}, {'control': {'not_final': 1}}, {'control': {'not_final': False}},
                        {'control': {'reply_to': 'broken'}, 'fields': ['reply_to']}, {'fields': ['reply_to']},
                        {'control': {'not_final': True, 'extra': 'v'}, 'fields': ['extra', 'not_final']}):
            with self.subTest(changes=changes):
                _accept_control_receipt(request, [first], {**receipt, **changes})
                self.assertEqual(request.ready.pending(key), 0)
                self.assertEqual(request.before_control, [])
        _accept_control_receipt(request, [first], receipt)
        self.assertFalse(first.get('not_final'))
        self.assertEqual(request.before_control, [first])
        control_intent.bind_control(second, key, queue=request.ready)
        self.assertTrue(second['not_final'])

    async def test_standard_chat_hands_ordered_terminal_units_to_the_durable_outbox(self):
        body = '§\nfirst\n§\n§\nsecond\n§'

        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            new = await ws.receive_json(timeout=2)
            self.assertEqual(new['method'], 'session/new')
            self.assertNotIn('_meta', new['params'])
            self.assertNotIn('_meta', new['params']['systemPrompt'])
            self.assertEqual(new['params']['systemPrompt']['content'], blocks)
            await answer(ws, new, {'sessionId': 'session'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['params']['prompt'], [
                {'type': 'text', 'text': 'human text'},
                {'type': 'text', 'text': '\n\n【记忆参考】以下为既往记录，仅在相关时参考：\nNB memory sentinel\n\n'},
            ])
            self.assertNotIn('_meta', prompt['params'])
            await answer(ws, prompt, {'messageId': 'user'})
            await update(ws, 'session', 'state_update', state='running')
            await update(ws, 'session', 'agent_message', messageId='reply',
                         content=[{'type': 'text', 'text': body}])
            await update(ws, 'session', 'state_update', state='idle', stopReason='end_turn')

        blocks = [{'type': 'text', 'text': 'core'}, {'type': 'text', 'text': 'guidance'}]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'runs.sqlite'
            tracker = DeliveryLedger(db)
            try:
                async with peer(script) as url:
                    conf = config.Config(agent_acp_backend='standard', agent_memory_enabled=True,
                                         agent_acp_url=url, agent_acp_cwd='/fixture')
                    with patch.object(config, 'plugin_config', conf), patch.object(client, 'plugin_config', conf), \
                         patch.object(mcp, 'delivery_ledger', tracker), patch('httpx.AsyncClient.send') as http:
                        result = await client.acp_client.chat(
                            text='human text', session_key='local', user_id='42', group_id=None,
                            is_private=True, adapter_name='onebotv11', bot_self_id='99',
                            expect_structured=True,
                            acp_prompt_blocks=blocks,
                            delivery_generation=0,
                            acp_memory_block='NB memory sentinel',
                        )
                        http.assert_not_called()
                self.assertEqual([unit['body'] for unit in result.terminal_decisions], ['first', 'second'])
                self.assertTrue(result.run_id)
                claim = tracker.claim_component_attempt(run_id=result.run_id, component_id='primary:0', owner='fixture')
                self.assertTrue(tracker.mark_component_sent(run_id=result.run_id, component_id='primary:0',
                                                           msg_ids=['1'], token=claim.token))
                reopened = DeliveryLedger(db)
                try:
                    row = reopened.get_delivery(result.run_id)
                    self.assertEqual((row['session_id'], row['prompt_id']), ('session', 'user'))
                    self.assertEqual([unit['cleaned_text'] for unit in json.loads(row['plan_json'])['units']],
                                     ['first', 'second'])
                    self.assertEqual(reopened.get_delivery(result.run_id)['expected_state'], 'ready')
                    self.assertEqual({c['component_id']: c['state'] for c in list_components(reopened, result.run_id)
                                      if c['kind'] == 'primary'}, {'primary:0': 'sent', 'primary:1': 'pending'})
                    self.assertTrue(reopened.is_delivery_current(result.run_id))
                    reopened.fence_scope_generation(make_scope_key('onebotv11', True, '42', None), fence_generation=1)
                    self.assertFalse(reopened.is_delivery_current(result.run_id))
                finally:
                    reopened.close()
            finally:
                tracker.close()
