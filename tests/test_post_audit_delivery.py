"""Clear during a real ACP reply's in-flight platform delivery."""
import asyncio
import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from tests import _acp_live_fixture as fixture
from tests.test_acp_v2_wire import answer, handshake, peer, receive, update
from tests.test_acp_host_handlers import closed
from tests._acp_scopes import attached_scope
from nonebot_plugin_harness_acp.core import control_intent, media_whitelist, task_notes
from nonebot_plugin_harness_acp.core.feedback_rules import FeedbackRule
from nonebot_plugin_harness_acp.handlers import message_feedback as feedback
from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl


class PostClearDeliveryTests(fixture.LiveFixture, IsolatedAsyncioTestCase):
    async def _hold_ack(self, *, private=False, hold_file=False, clear=True, exit_without_ack=False):
        self.fresh_session()
        group = None if private else '7'
        target = fixture.commands.alconna.Target('42' if private else group, private=private)
        key = feedback._feedback_scope_key('onebotv11', private, '42', group)
        self.addCleanup(task_notes.pop_plugin_notes, key)
        self.stack.enter_context(patch.object(media_whitelist, 'resolve_custom_dir', return_value=self.db.parent))
        path = self.db.parent / 'scratch' / 'late-receipt.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture file', encoding='utf-8')
        if exit_without_ack:
            fixture.mcp.active_sessions.trigger('onebotv11', group, '42', now_ms=int(time.time() * 1000))
        in_flight, release_ack = asyncio.Event(), asyncio.Event()
        primary_calls, file_calls = [], []
        original = fixture.commands.alconna.UniMessage.send
        rule = FeedbackRule(name='late-ack', where='reply', action='note', regex=None,
                            keywords=('first reply',), note='fixture note')

        async def send(message, *, target, bot, **kwargs):
            text = str(message)
            if text.startswith(('first reply', 'second reply')):
                primary_calls.append(text)
                if not hold_file and text.startswith('first'):
                    in_flight.set()
                    await asyncio.wait_for(release_ack.wait(), 3)
                if exit_without_ack:
                    raise RuntimeError('fixture platform ACK unavailable')
            return await original(message, target=target, bot=bot, **kwargs)

        async def upload(api, **kwargs):
            file_calls.append(api)
            if hold_file:
                in_flight.set()
                await asyncio.wait_for(release_ack.wait(), 3)
            return {}

        async def agent(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}, 'mcp': {'http': {}}}})
            setup = await ws.receive_json(timeout=2)
            await answer(ws, setup, {'sessionId': 's'})
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/prompt')
            await answer(ws, req, {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            if not private:
                ctl = submit_control_impl(SubmitControlInput(
                    adapter='onebotv11', group_id=group,
                    **({'should_exit_active': True} if exit_without_ack else {'pin_anchor': True}),
                ), scope=attached_scope('onebotv11', group), interface='acp-standard')
                self.assertTrue(ctl.registered)
                await update(ws, 's', 'tool_call_update', toolCallId='fixture-tool', status='in_progress', title='submit_control')
                await update(ws, 's', 'tool_call_update', toolCallId='fixture-tool', status='completed', rawOutput=ctl.model_dump())
            files = '' if exit_without_ack else f'\nMEDIA:{path}'
            await update(ws, 's', 'agent_message', messageId='a', content=[
                {'type': 'text', 'text': f'§\nfirst reply{files}\n§\n§\nsecond reply\n§'}])
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            if clear:
                await answer(ws, await receive(ws, 'session/close', {'sessionId': 's'}), {})
            await closed(ws)

        self.bot.call_api = upload
        with patch.object(fixture.commands.alconna.UniMessage, 'send', send), \
             patch.object(fixture.commands.alconna, 'get_target', return_value=target), \
             patch.multiple(fixture.commands, check_isolation=lambda *args: True,
                            get_adapter_name=lambda *args: 'onebotv11', _is_admin=lambda *args: False), \
             patch.object(feedback, 'load_rules', return_value=[rule]):
            async with peer(agent) as url:
                self._configure(url, tools=True)
                turn = asyncio.create_task(self._run(is_private=private))
                try:
                    await asyncio.wait_for(in_flight.wait(), 2)
                    if clear:
                        await asyncio.wait_for(fixture.commands.handle_clear(
                            self.bot, SimpleNamespace(get_user_id=lambda: '42'), None), 2)
                    release_ack.set()
                    result = await asyncio.wait_for(turn, 2)
                finally:
                    release_ack.set()
                    await fixture.client.acp_client.close_acp()
                    await asyncio.gather(turn, return_exceptions=True)

        if not private:
            field = 'should_exit_active' if exit_without_ack else 'pin_anchor'
            first = (result.terminal_decisions or result.streamed_decisions)[0]
            self.assertTrue(control_intent.control_value(first, field))
        history = self.store.get_recent('onebotv11', group, 10, owner_user_id='42' if private else None)
        bot_history = [row.qq_message_id for row in history if row.is_bot]
        now = int(time.time() * 1000)
        window = fixture.mcp.active_sessions.get_if_trigger_alive('onebotv11', group, now)
        anchors = fixture.mcp.active_sessions.pinned_commissioners('onebotv11', group) if not private else set()
        notes = task_notes.pop_plugin_notes(key)
        state, components = self.rows(result.run_id)
        if clear:
            self.assertEqual(len(primary_calls), 1, 'an old reply was sent or retried after Clear')
            self.assertEqual(len(file_calls), int(hold_file))
            self.assertEqual(state, 'cancelled')
            expected_base = {
                'primary:0': ('sent' if hold_file else 'cancelled', 1, ['1001'] if hold_file else []),
                'history:0': ('cancelled', 0, []),
                'file:0:0': ('cancelled', int(hold_file), []),
            }
            for cid, expected in expected_base.items():
                self.assertEqual(components.get(cid), expected, cid)
            # 若第二份正文在 /clear 前未及入账，则不应出现；若已入账也必须被完整取消且零发送。
            for extra_cid in ('primary:1', 'history:1'):
                if extra_cid in components:
                    self.assertEqual(components[extra_cid], ('cancelled', 0, []), extra_cid)
            self.assertLessEqual(set(components), set(expected_base) | {'primary:1', 'history:1'})
            self.assertEqual(bot_history, [], 'stale delivery added a bot reply to history')
            self.assertIsNone(window, 'stale delivery opened the active window')
            self.assertFalse(anchors, 'stale delivery pinned an anchor')
            self.assertFalse(notes, 'stale delivery registered feedback')
        elif exit_without_ack:
            self.assertEqual(len(primary_calls), 2)
            self.assertEqual(file_calls, [])
            self.assertEqual(state, 'terminal')
            self.assertEqual(components, {
                'primary:0': ('unknown', 1, []), 'history:0': ('not_required', 0, []),
                'primary:1': ('unknown', 1, []), 'history:1': ('not_required', 0, []),
            })
            self.assertEqual(bot_history, [])
            self.assertIsNone(window, 'a current exit control must not wait for a platform ACK')
        else:
            self.assertEqual(len(primary_calls), 2)
            self.assertEqual(len(file_calls), 1)
            self.assertEqual(state, 'terminal')
            self.assertEqual({row[0] for row in components.values()}, {'sent'})
            self.assertCountEqual(bot_history, ['1001', '1002'])
            self.assertIsNotNone(window)
            self.assertIn('42', anchors)
            self.assertTrue(notes)

    async def test_group_primary_ack_after_clear_is_fenced(self):
        await self._hold_ack()

    async def test_private_primary_ack_after_clear_is_fenced(self):
        await self._hold_ack(private=True)

    async def test_group_file_ack_after_clear_is_fenced(self):
        await self._hold_ack(hold_file=True)

    async def test_current_group_ack_applies_delivery_controls(self):
        await self._hold_ack(clear=False)

    async def test_current_group_exit_does_not_require_ack(self):
        await self._hold_ack(clear=False, exit_without_ack=True)
