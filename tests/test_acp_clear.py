"""Manual Clear through real NB handlers, SQLite and a loopback ACP peer."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests._ledger_assertions import list_components
from tests import test_acp_host_handlers as fixtures
from tests import test_acp_v2_wire as standard
from tests.test_acp_v2_wire import fail
from nonebot_plugin_harness_acp.core.session import SessionManager

commands, turns, client = fixtures.commands, fixtures.turns, fixtures.client
OLD = 'fixture-old'
NEW = 'acpd-' + 'c' * 32


class ClearTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.HostHandlerTests.asyncSetUp
    _configure = fixtures.HostHandlerTests._configure
    _run = fixtures.HostHandlerTests._run

    def bind_session(self):
        manager = SessionManager()
        manager.bind_delivery_ledger(self.tracker)
        from nonebot_plugin_harness_acp.core.acp import candidate, host
        for module in (commands, turns, candidate, host):
            self.stack.enter_context(patch.object(module, 'session_manager', manager))
        return manager

    async def clear(self, *, private=True):
        target = commands.alconna.Target('42' if private else '7', private=private)
        event = SimpleNamespace(get_user_id=lambda: '42', message_id=17)
        with patch.object(commands.alconna, 'get_target', return_value=target), \
             patch.object(commands, 'check_isolation', return_value=True), \
             patch.object(commands, 'get_adapter_name', return_value='onebotv11'), \
             patch('nonebot_plugin_harness_acp.handlers.message_perception._claim_event_db_id', return_value=17):
            await commands.handle_clear(self.bot, event, None)

    async def _idle_clear(self, *, private, reject_close=False):
        s = self.bind_session()
        scope = ('onebotv11', private, '42', None if private else '7')
        track = {}

        async def script(ws):
            await standard.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            policy = None
            for sid, body in ((OLD, 'old answer'), (NEW, 'fresh answer')):
                setup = await ws.receive_json(timeout=2)
                self.assertEqual(setup['method'], 'session/new')
                if policy is None:
                    policy = setup['params']['systemPrompt']
                    self.assertTrue(policy['content'])
                else:
                    self.assertEqual(setup['params']['systemPrompt'], policy)
                await standard.answer(ws, setup, {'sessionId': sid})
                req = await ws.receive_json(timeout=2)
                self.assertEqual(req['method'], 'session/prompt')
                self.assertEqual(req['params']['sessionId'], sid)
                await standard.answer(ws, req, {'messageId': f'u-{sid}'})
                track[sid] = body
                await standard.update(ws, sid, 'state_update', state='running')
                await standard.update(ws, sid, 'agent_message', messageId=f'a-{sid}',
                                      content=[{'type': 'text', 'text': f'§\n{body}\n§'}])
                await standard.update(ws, sid, 'state_update', state='idle', stopReason='end_turn')
                if sid == OLD:
                    close = await standard.receive(ws, 'session/close', {'sessionId': OLD})
                    self.assertEqual(s.get_delivery_generation(*scope), 1)
                    if not private:
                        self.assertEqual(s.get_push_watermark('onebotv11', '42', '7'), 17)
                    if reject_close:
                        await fail(ws, close, -32603, 'fixture close refused')
                    else:
                        await standard.answer(ws, close, {})
            await fixtures.closed(ws)

        async with standard.peer(script) as url:
            self._configure(url)
            try:
                initial = await self._run(is_private=private)
                key = s.get_session_key(*scope)
                await self.clear(private=private)
                self.assertNotEqual(s.get_session_key(*scope), key)
                candidate = client.acp_client._acp_host.candidate
                self.assertNotIn(key, candidate._session_ids)
                self.assertNotIn(key, candidate._client.sessions)
                if reject_close:
                    self.assertIn('未确认', self.sent[-1][1])
                else:
                    self.assertIn('会话已重置', self.sent[-1][1])
                fresh = await self._run(is_private=private)
            finally:
                await client.acp_client.close_acp()
        self.assertEqual(track, {OLD: 'old answer', NEW: 'fresh answer'})
        self.assertEqual(tuple(self.tracker.get_delivery(r.run_id)['session_id'] for r in (initial, fresh)), (OLD, NEW))
        self.assertEqual(self.sent[-1][1], 'fresh answer')
        self.http.assert_not_called()

    async def test_idle_private_detaches_and_next_input_creates_new(self):
        await self._idle_clear(private=True)

    async def test_idle_group_keeps_cutoff(self):
        await self._idle_clear(private=False)

    async def test_close_refusal_retires_mapping_and_reports_unconfirmed_detach(self):
        await self._idle_clear(private=True, reject_close=True)

    async def _clear_running(self, *, private=True, admin=False):
        s = self.bind_session()
        scope = ('onebotv11', private, '42', None if private else '7')
        prompt_waiting = asyncio.Event()
        notices = []

        async def notice(payload, *args, **kwargs):
            notices.append(payload)

        async def script(ws):
            await standard.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            setup = await ws.receive_json(timeout=2)
            self.assertEqual(setup['method'], 'session/new')
            await standard.answer(ws, setup, {'sessionId': OLD})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            await standard.answer(ws, prompt, {'messageId': 'u'})
            await standard.update(ws, OLD, 'state_update', state='running')
            prompt_waiting.set()
            await asyncio.wait_for(clearing.wait(), 2)
            self.assertEqual(s.get_delivery_generation(*scope), 1)
            if private or admin:
                cancel = await standard.receive(ws, 'session/cancel', {'sessionId': OLD})
                self.assertNotIn('id', cancel)
                await standard.update(ws, OLD, 'state_update', state='idle', stopReason='cancelled')
            close = await standard.receive(ws, 'session/close', {'sessionId': OLD})
            await standard.update(ws, OLD, 'agent_message', messageId='a',
                                  content=[{'type': 'text', 'text': 'old body'}])
            await standard.answer(ws, close, {})
            await fixtures.closed(ws)

        clearing = asyncio.Event()
        with patch.object(commands, '_is_admin', return_value=admin):
            async with standard.peer(script) as url:
                self._configure(url)
                # Drive the production client with an explicit notice sink.
                task = asyncio.create_task(client.acp_client.chat(
                    text='test input', session_key=s.get_session_key(*scope), user_id='42',
                    group_id=scope[3], adapter_name=scope[0], is_private=private,
                    acp_prompt_blocks=[{'type': 'text', 'text': 'fixture policy'}],
                    acp_message_id='m:11', delivery_generation=0, bot_self_id='99',
                    approval_callback=notice, expect_structured=True,
                ))
                try:
                    await asyncio.wait_for(prompt_waiting.wait(), 2)
                    async with asyncio.timeout(2):
                        candidate = client.acp_client._acp_host.candidate
                        while not candidate._can_cancel(candidate._turns.get(OLD)):
                            await asyncio.sleep(0)
                    clear_task = asyncio.create_task(self.clear(private=private))
                    await asyncio.sleep(0)  # Clear synchronously advances NB before any wire I/O.
                    clearing.set()
                    await asyncio.wait_for(clear_task, 2)
                    result = await asyncio.wait_for(task, 2)
                finally:
                    clearing.set()
                    await client.acp_client.close_acp()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(result.is_interrupted)
        self.assertFalse(result.is_transport_error)
        self.assertIsNone(result.run_id)
        self.assertEqual(notices, [])
        self.assertEqual(len(self.sent), 1)
        self.assertIn('会话已重置', self.sent[0][1])
        reopened = fixtures.DeliveryLedger(self.db)
        try:
            old, = fixtures.native_deliveries(self.db, reopened)
            self.assertEqual((old['delivery_generation'], old['expected_state']), (0, 'cancelled'))
            self.assertEqual(list_components(reopened, old['run_id']), [])
        finally:
            reopened.close()

    async def test_running_private_cancels_and_detaches(self):
        await self._clear_running()

    async def test_running_group_member_can_detach_but_not_interrupt(self):
        await self._clear_running(private=False)

    async def test_running_group_admin_can_interrupt_before_detach(self):
        await self._clear_running(private=False, admin=True)

    async def _clear_during_new(self, *, valid):
        s = self.bind_session()
        setup_waiting, release_setup = asyncio.Event(), asyncio.Event()

        async def script(ws):
            await standard.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            setup = await ws.receive_json(timeout=2)
            self.assertEqual(setup['method'], 'session/new')
            setup_waiting.set()
            await asyncio.wait_for(release_setup.wait(), 2)
            await standard.answer(ws, setup, {'sessionId': OLD} if valid else {})
            if valid:
                close = await standard.receive(ws, 'session/close', {'sessionId': OLD})
                await standard.answer(ws, close, {})
            await fixtures.closed(ws)

        async with standard.peer(script) as url:
            self._configure(url)
            old = asyncio.create_task(self._run(is_private=True))
            try:
                await asyncio.wait_for(setup_waiting.wait(), 2)
                clear = asyncio.create_task(self.clear())
                await asyncio.sleep(0)
                self.assertEqual(s.get_delivery_generation('onebotv11', True, '42'), 1)
                self.assertFalse(clear.done(), 'close must wait for the submitted setup to yield its native ID')
                release_setup.set()
                await asyncio.wait_for(clear, 2)
                result = await asyncio.wait_for(old, 2)
            finally:
                release_setup.set()
                await client.acp_client.close_acp()
                await asyncio.gather(old, return_exceptions=True)
        self.assertTrue(result.is_interrupted)
        self.assertEqual(len(self.sent), 1)
        self.assertIn('会话已重置' if valid else '未确认', self.sent[0][1])

    async def test_clear_during_new_collects_native_id_without_submitting_old_input(self):
        await self._clear_during_new(valid=True)

    async def test_unconfirmed_new_outcome_does_not_claim_detach(self):
        await self._clear_during_new(valid=False)

    async def test_retired_prompt_rpc_error_cannot_publish_on_real_handler_path(self):
        self.bind_session()
        waiting = asyncio.Event()

        async def script(ws):
            await standard.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            await standard.answer(ws, await ws.receive_json(timeout=2), {'sessionId': 'old'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            waiting.set()
            close = await standard.receive(ws, 'session/close', {'sessionId': 'old'})
            await standard.answer(ws, close, {})
            await fail(ws, prompt, -32603, 'late fixture RPC error')
            await fixtures.closed(ws)

        cfg = SimpleNamespace(group_profile_enabled=False, transport_error_fallback_text='fixture friendly error')
        with patch.object(turns, 'load_misc_config', return_value=cfg):
            async with standard.peer(script) as url:
                self._configure(url)
                old = asyncio.create_task(self._run(is_private=True))
                try:
                    await asyncio.wait_for(waiting.wait(), 2)
                    await self.clear()
                    result = await asyncio.wait_for(old, 2)
                finally:
                    await client.acp_client.close_acp()
                    await asyncio.gather(old, return_exceptions=True)
        self.assertTrue(result.is_interrupted or result.is_stale_generation)
        self.assertEqual(len(self.sent), 1)
        self.assertNotIn('fixture friendly error', self.sent[0][1])

    async def test_detached_group_tool_cannot_poison_fresh_control_receipt(self):
        self.bind_session()
        from tests._acp_scopes import attached_scope
        from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl
        from nonebot_plugin_harness_acp.core.control_intent import control_value
        stale = submit_control_impl(SubmitControlInput(adapter='onebotv11', group_id='7', reply_to='m:99'),
                                    scope=attached_scope(), interface='acp-standard').model_dump()
        live = submit_control_impl(SubmitControlInput(adapter='onebotv11', group_id='7', reply_to='m:1'),
                                   scope=attached_scope(), interface='acp-standard').model_dump()

        async def script(ws):
            await standard.handshake(ws, capabilities={'session': {'systemPrompt': {}, 'mcp': {'http': {}}}})
            for i, sid in enumerate((OLD, NEW)):
                await standard.answer(ws, await ws.receive_json(timeout=2), {'sessionId': sid})
                req = await ws.receive_json(timeout=2)
                self.assertEqual(req['method'], 'session/prompt')
                await standard.answer(ws, req, {'messageId': f'u{i}'})
                await standard.update(ws, sid, 'state_update', state='running')
                await standard.update(ws, sid, 'tool_call_update', toolCallId='tool', title='submit_control', status='in_progress')
                if i:
                    await standard.update(ws, OLD, 'tool_call_update', toolCallId='tool', status='completed', rawOutput=stale)
                    await standard.update(ws, NEW, 'tool_call_update', toolCallId='tool', status='completed', rawOutput=live)
                await standard.update(ws, sid, 'agent_message', messageId=f'a{i}', content=[
                    {'type': 'text', 'text': '§\nreply\n§'}])
                await standard.update(ws, sid, 'state_update', state='idle', stopReason='end_turn')
                if not i:
                    await standard.answer(ws, await standard.receive(ws, 'session/close', {'sessionId': OLD}), {})
            await fixtures.closed(ws)

        async with standard.peer(script) as url:
            self._configure(url, tools=True)
            try:
                await self._run(is_private=False)
                await self.clear(private=False)
                fresh = await self._run(is_private=False)
            finally:
                await client.acp_client.close_acp()
        self.assertEqual(control_value(fresh.terminal_decisions[0], 'reply_to'), 'm:1')
