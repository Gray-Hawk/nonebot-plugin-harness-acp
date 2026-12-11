"""Real NoneBot handlers, SQLite ledgers and loopback ACP; only platform I/O is stubbed."""
import asyncio
import json
import tempfile
import time
import unittest
from collections import deque
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests._ledger_assertions import list_components
from tests import _bootstrap  # noqa: F401
from tests.test_acp_production_host import native_deliveries
from tests.test_acp_permission_retirement import request_permission
from tests.test_acp_v2_wire import answer, handshake, peer, update
from nonebot_plugin_harness_acp import config, mcp
from nonebot_plugin_harness_acp.core import approvals, task_notes
from nonebot_plugin_harness_acp.core.fault_breaker import group_fault_breaker
from nonebot_plugin_harness_acp.core.bg_tasks import _bg_tasks
from nonebot_plugin_harness_acp.core import acp_client as client
from nonebot_plugin_harness_acp.core.chat_config import ChatConfig
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.feedback_rules import FeedbackRule
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage, MessageBuffer
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.handlers import commands, message_feedback as feedback
from nonebot_plugin_harness_acp.handlers import message_relay as relay, message_turns as turns
from nonebot_plugin_harness_acp.mcp import server as mcp_server
from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl


async def closed(ws):
    assert (await ws.receive(timeout=2)).type.name == 'CLOSE'


class HostHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = await self.enterAsyncContext(AsyncExitStack())
        tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.db = tmp / 'delivery_ledger.sqlite'
        self.tracker = DeliveryLedger(self.db)
        self.store = MessageStore(tmp / 'messages.sqlite')
        self.stack.callback(self.tracker.close)
        self.stack.callback(self.store.close)
        self.stack.push_async_callback(client.acp_client.close_acp)
        self.stack.enter_context(patch.multiple(
            mcp, delivery_ledger=self.tracker, message_store=self.store, inflight=InflightRegistry(),
            message_buffer=MessageBuffer(store=self.store, fetcher=None), active_sessions=ActiveSessionManager(),
        ))
        self.stack.enter_context(patch.multiple(relay, _chain_counts={}, _chain_touched={}))
        self.stack.enter_context(patch.object(approvals, '_pending', {}))
        group_fault_breaker.reset()
        self.stack.callback(group_fault_breaker.reset)
        self.sent = []
        self.bot = SimpleNamespace(self_id='99', adapter=SimpleNamespace(get_name=lambda: 'OneBot V11'))

        async def send(message, *, target, bot, **kwargs):
            self.sent.append((target.id, str(message)))
            return SimpleNamespace(msg_ids=[{'message_id': 1000 + len(self.sent)}])

        self.stack.enter_context(patch.object(commands.alconna.UniMessage, 'send', send))
        self.stack.enter_context(patch.object(turns, 'get_bot_nickname', AsyncMock(return_value='fixture bot')))
        self.stack.enter_context(patch.object(turns, 'load_chat_config', return_value=ChatConfig(reply_segment_interval_sec=0)))
        self.http = self.stack.enter_context(patch('httpx.AsyncClient.send', side_effect=AssertionError('HTTP fallback')))

    def _configure(self, url, backend='standard', *, tools=False):
        conf = config.Config(agent_acp_backend=backend, agent_acp_url=url,
                             agent_memory_enabled=config.plugin_config.agent_memory_enabled,
                             agent_api_timeout=3, agent_mcp_enabled=tools)

        for module in (config, client, turns, mcp_server):
            self.stack.enter_context(patch.object(module, 'plugin_config', conf))

    async def _run(self, *, is_private):
        now = int(time.time() * 1000)
        group = None if is_private else '7'
        row = BufferedMessage(ts=now, adapter='onebotv11', user_id='42', group_id=group,
                              nickname='human', content='human text', origin=MessageOrigin.human())
        row.id = self.store.append(row)
        self.assertIsNotNone(row.id)
        args = dict(bot=self.bot, target=commands.alconna.Target('42' if is_private else '7', private=is_private),
                    adapter_name='onebotv11', user_id='42', group_id=group, text=row.content,
                    image_urls=[], now_ms=now, current_buffered=row)
        if is_private:
            return await turns._run_passive_turn(is_private=True, **args)
        return await turns._run_reactive_turn(is_direct=True, addressed_to_bot=True, ephemeral=True, **args)

    async def _start_peer(self, ws):
        await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
        new = await ws.receive_json(timeout=2)
        self.assertEqual(new['method'], 'session/new')
        await answer(ws, new, {'sessionId': 's'})
        prompt = await ws.receive_json(timeout=2)
        self.assertEqual(prompt['method'], 'session/prompt')
        self._assert_compat_prompt(prompt, 'human text', 'm:1')
        await answer(ws, prompt, {'messageId': 'u'})
        await update(ws, 's', 'state_update', state='running')
        return new

    async def test_system_triggers_and_human_control_on_both_projection_lanes(self):
        from nonebot.adapters.onebot.v11 import GroupIncreaseNoticeEvent, PokeNotifyEvent
        from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
        from nonebot_plugin_harness_acp.handlers import notices
        from nonebot_plugin_harness_acp.tasks import proactive_activation as patrol

        key = 'io.nonebot.harness-acp/turnContext'
        cases = ((MessageSource.PATROL, '', '请自行判断是否值得发言'),
                 (MessageSource.NOTICE_POKE, '', '戳了你一下'),
                 (MessageSource.NOTICE_JOIN, '', '加入了群'),
                 (None, 'human text', None))
        stub_fields = {'time': 1700000000, 'self_id': 99, 'user_id': 42, 'group_id': 7, 'post_type': 'notice'}
        events = {
            MessageSource.NOTICE_POKE: PokeNotifyEvent.model_validate(dict(stub_fields, notice_type='notify', sub_type='poke', target_id=99)),
            MessageSource.NOTICE_JOIN: GroupIncreaseNoticeEvent.model_validate(dict(stub_fields, notice_type='group_increase', sub_type='approve', operator_id=99)),
        }
        for extension in (False, True):
            frames = []

            async def script(ws):
                caps = {'systemPrompt': {}}
                if extension:
                    caps['prompt'] = {'_meta': {key: {'version': 1}}}
                await handshake(ws, capabilities={'session': caps})
                await answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
                for i in range(len(cases)):
                    request = await ws.receive_json(timeout=2)
                    self.assertEqual(request['method'], 'session/prompt')
                    self.assertTrue(any(block.get('text', '').strip() for block in request['params']['prompt']),
                                    'the existing extension peer rejects whitespace-only prompts')
                    frames.append(request['params'])
                    await answer(ws, request, {'messageId': f'u{i}'})
                    await update(ws, 's', 'state_update', state='running')
                    await update(ws, 's', 'agent_message', messageId=f'a{i}',
                                 content=[{'type': 'text', 'text': '§\n§'}])
                    await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
                await closed(ws)

            async with peer(script) as url:
                self._configure(url)
                now = int(time.time() * 1000)
                target = commands.alconna.Target('7', private=False)
                registry = BotRegistry()
                registry.upsert('onebotv11', 'group', '7', '99', target, now)
                mcp.message_buffer.append(BufferedMessage(ts=now, adapter='onebotv11', group_id='7', user_id='42',
                    nickname='human', content='older conversation', origin=MessageOrigin.human()))
                tasks = []
                cfg = ChatConfig(proactive_interval_sec=1, greet_on_join=True)
                try:
                    with patch.multiple(mcp, active_sessions=ActiveSessionManager(), bot_registry=registry), \
                            patch.multiple(patrol, load_chat_config=lambda: cfg, _next_check_at={}, _last_check_at={},
                                           _patrol_queue=deque(), _patrol_queued=set(), _patrol_running=False,
                                           spawn_bg_task=lambda coro: tasks.append(asyncio.create_task(coro))), \
                            patch('nonebot.get_bot', return_value=self.bot), \
                            patch.multiple(notices, load_chat_config=lambda: cfg, check_isolation=lambda *_: True,
                                           _resolve_nickname=AsyncMock(return_value='访客')):
                        patrol.register_proactive_activation()
                        try:
                            await patrol.scheduler.get_job('acp_proactive_activation').func()
                            self.assertEqual(len(tasks), 1)
                            await tasks[0]
                            for event in events.values():
                                await notices.dispatch(self.bot, event)
                            await self._run(is_private=False)
                        finally:
                            patrol.scheduler.remove_job('acp_proactive_activation')
                finally:
                    await client.acp_client.close_acp()
            for params, (source, text, marker) in zip(frames, cases, strict=True):
                with self.subTest(extension=extension, source=source):
                    body, *aux = params['prompt']
                    if source:
                        self.assertEqual(body['text'], '【系统触发，非真人发言】')
                    else:
                        self.assertNotIn('<聊天消息区域起始>', body['text'])
                        self.assertIn(f':\n{text}', body['text'])
                        self.assertIn('[m:', body['text'])
                    if extension:
                        self.assertFalse(aux)
                        context = '\n'.join(params['_meta'][key].values())
                    else:
                        self.assertNotIn('_meta', params)
                        context = '\n'.join(block['text'] for block in aux)
                    self.assertIn('当前时间：', context)
                    self.assertIn('独立一行 §', context)
                    if marker:
                        self.assertIn(marker, context)
                        self.assertIn('系统通知区域起始', context)
                        self.assertNotIn('本轮消息索引', context)
                    else:
                        for _, _, system_marker in cases[:-1]:
                            self.assertNotIn(system_marker, context)
                        self.assertNotIn('本轮消息索引', context)

    def _assert_human_prompt(self, human, text, reference):
        self.assertEqual(human['type'], 'text')
        self.assertNotIn('<聊天消息区域起始>', human['text'])
        self.assertTrue(human['text'].startswith('['), human['text'])
        self.assertIn(f':\n{text}', human['text'])
        self.assertIn(f'[{reference}]', human['text'])

    def _assert_compat_prompt(self, prompt, text, reference):
        self.assertNotIn('_meta', prompt['params'])
        human, context, *_ = prompt['params']['prompt']
        self._assert_human_prompt(human, text, reference)
        self.assertEqual(context['type'], 'text')
        self.assertTrue(context['text'].startswith('\n\n【本轮系统上下文，非真人发言】\n'), context)
        self.assertIn('当前时间：', context['text'])
        self.assertNotIn('近期引用与媒体索引', context['text'])

    async def _exercise_rule_relay(self, *, is_private, allowed, control=None):
        frames = []
        finished = asyncio.Event()
        target_id = '42' if is_private else '7'
        group = None if is_private else '7'
        key = make_inflight_key('onebotv11', is_private, '42', group)
        task_count = []

        async def script(ws):
            if control == 'not_final':
                from tests._acp_scopes import attached_scope
                await handshake(ws, capabilities={'session': {'systemPrompt': {}, 'mcp': {'http': {}}}})
                await answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
                prompt = await ws.receive_json(timeout=2)
                self.assertEqual(prompt['method'], 'session/prompt')
                await answer(ws, prompt, {'messageId': 'parent-u'})
                await update(ws, 's', 'state_update', state='running')
                await update(ws, 's', 'agent_message', messageId='progress',
                             content=[{'type': 'text', 'text': '§\nprogress\n§'}])
                await update(ws, 's', 'tool_call_update', toolCallId='ctrl', title='submit_control', status='in_progress')
                receipt = submit_control_impl(SubmitControlInput(adapter='onebotv11', group_id='7', not_final=True),
                                              scope=attached_scope(), interface='acp-standard').model_dump()
                await update(ws, 's', 'tool_call_update', toolCallId='ctrl', status='completed', rawOutput=receipt)
                await update(ws, 's', 'agent_message', messageId='receipt',
                             content=[{'type': 'text', 'text': '§\nplain reply\n§'}])
                await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            else:
                await self._start_peer(ws)
                await self._finish_peer(ws)
            if allowed:
                request = await ws.receive_json(timeout=2)
                self.assertEqual(request['method'], 'session/prompt')
                self.assertEqual(request['params']['sessionId'], 's')
                self.assertEqual(self.sent, [(target_id, 'progress'), (target_id, 'plain reply')])
                frames.append(request['params'])
                await answer(ws, request, {'messageId': 'relay-u'})
                await update(ws, 's', 'state_update', state='running')
                await update(ws, 's', 'agent_message', messageId='relay-a',
                             content=[{'type': 'text', 'text': '§\nplain reply\n§'}])
                await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await closed(ws)

        original_spawn = relay.spawn_bg_task

        def observe(coro):
            task = original_spawn(coro)
            task_count.append(task)
            task.add_done_callback(lambda _: finished.set())
            return task


        rule = FeedbackRule(name='continue', regex=None, where='reply', action='relay',
                            keywords=('plain reply',), prompt='fixture relay instruction')
        with patch.object(feedback, 'load_rules', return_value=[rule]), \
             patch.object(relay, 'spawn_bg_task', side_effect=observe):
            if control == 'limit':
                relay._chain_counts[(key, 'relay')] = feedback._RELAY_CHAIN_MAX
                relay._chain_touched[(key, 'relay')] = time.time()
            if control == 'unconfirmed':
                self.stack.enter_context(patch.object(commands.alconna.UniMessage, 'send',
                    AsyncMock(return_value=SimpleNamespace(msg_ids=[]))))
            if control == 'clear':
                from nonebot_plugin_harness_acp.core.session import SessionManager
                sessions = SessionManager()
                sessions.bind_delivery_ledger(self.tracker)
                self.stack.enter_context(patch.object(turns, 'session_manager', sessions))
                original_send = commands.alconna.UniMessage.send

                async def send(message, **kwargs):
                    receipt = await original_send(message, **kwargs)
                    if str(message) == 'plain reply':
                        sessions.clear_session('onebotv11', is_private, '42', group)
                    return receipt

                self.stack.enter_context(patch.object(commands.alconna.UniMessage, 'send', send))
            async with peer(script) as url:
                self._configure(url, tools=control == 'not_final')
                parent = await self._run(is_private=is_private)
                if control == 'not_final':
                    self.assertTrue(parent.terminal_decisions[-1].get('not_final'))
                try:
                    if allowed:
                        await asyncio.wait_for(finished.wait(), 1)
                        self.assertEqual(len(task_count), 1)
                        await task_count[0]
                    else:
                        self.assertEqual(task_count, [])
                finally:
                    await client.acp_client.close_acp()
        if allowed:
            self.assertIn('fixture relay instruction', str(frames[0]['prompt']))
            body = frames[0]['prompt'][0]['text']
            if is_private:
                self.assertEqual(body, '【系统触发，非真人发言】')
            else:
                # 群聊合成轮的可见正文要么只有系统占位，要么是带 m:id 的聊天行；
                # 合成指令本身只走系统通知区，不混进聊天正文。
                self.assertNotIn('fixture relay instruction', body)
                self.assertNotIn('<聊天消息区域起始>', body)
                if body != '【系统触发，非真人发言】':
                    self.assertIn('[m:', body)
            self.assertEqual(relay._chain_counts[(key, 'relay')], 1)
        else:
            self.assertFalse(frames)

    async def test_rule_only_relays_on_the_attached_private_session(self):
        await self._exercise_rule_relay(is_private=True, allowed=True)

    async def test_rule_only_relays_on_the_attached_group_session(self):
        await self._exercise_rule_relay(is_private=False, allowed=True)

    async def test_rule_does_not_relay_without_a_platform_receipt(self):
        await self._exercise_rule_relay(is_private=True, allowed=False, control='unconfirmed')

    async def test_rule_relay_respects_chain_limit(self):
        await self._exercise_rule_relay(is_private=True, allowed=False, control='limit')

    async def test_rule_relay_does_not_cross_clear_during_platform_ack(self):
        await self._exercise_rule_relay(is_private=True, allowed=False, control='clear')

    async def test_rule_prompt_overrides_a_wire_not_final_receipt(self):
        await self._exercise_rule_relay(is_private=False, allowed=True, control='not_final')

    async def _finish_peer(self, ws):
        await update(ws, 's', 'agent_message', messageId='reply', content=[
            {'type': 'text', 'text': '§\nprogress\n§\n§\nplain reply\n§'},
        ])
        await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')

    async def _assert_no_synthetic_relay(self, is_private):
        async def script(ws):
            new = await self._start_peer(ws)
            await self._finish_peer(ws)
            request = await ws.receive(timeout=2)
            self.assertEqual(request.type.name, 'CLOSE', request)
            self.assertIn('不要设置 not_final', new['params']['systemPrompt']['content'][-1]['text'])

        relay_attempts = []
        real_spawn = relay.spawn_bg_task

        def observe_spawn(coro):
            if coro.cr_code.co_name in {'_handle_passive_path', '_handle_reactive_path'}:
                relay_attempts.append(coro.cr_code.co_name)
                coro.close()
                return None
            return real_spawn(coro)

        # Match only the last body so a subsequent plain body cannot hide an
        # incorrectly charged chain counter. The existing Rules path is real.
        rule = FeedbackRule(name='continue', regex=None, where='reply', action='relay', keywords=('unmatched reply',))
        with patch.object(feedback, 'load_rules', return_value=[rule]), \
             patch.object(relay, 'spawn_bg_task', side_effect=observe_spawn):
            async with peer(script) as url:
                self._configure(url)
                result = await self._run(is_private=is_private)
                await client.acp_client.close_acp()
        self.assertEqual(relay_attempts, [], 'a machine-only turn has no standard ACP prompt body')
        self._assert_delivery(result, is_private)

    def _assert_delivery(self, result, is_private):
        target = '42' if is_private else '7'
        self.assertEqual(self.sent, [(target, 'progress'), (target, 'plain reply')])
        key = make_inflight_key('onebotv11', is_private, '42', None if is_private else '7')
        self.assertNotIn((key, 'relay'), relay._chain_counts)
        reopened = DeliveryLedger(self.db)
        try:
            delivery = reopened.get_delivery(result.run_id)
            plan = json.loads(delivery['plan_json'])
            self.assertEqual([unit['cleaned_text'] for unit in plan['units']], ['progress', 'plain reply'])
            primary = [row for row in list_components(reopened, result.run_id) if row['kind'] == 'primary']
            self.assertEqual([(row['state'], row['attempt_count'], row['msg_ids']) for row in primary],
                             [('sent', 1, ['1001']), ('sent', 1, ['1002'])])
        finally:
            reopened.close()
        self.http.assert_not_called()

    async def test_standard_private_reply_delivers_without_synthetic_retry(self):
        await self._assert_no_synthetic_relay(True)

    async def test_standard_group_reply_delivers_without_synthetic_retry(self):
        await self._assert_no_synthetic_relay(False)

    async def test_acp_rpc_failure_does_not_replay_or_forward_diagnostic(self):
        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            new = await ws.receive_json(timeout=2)
            await answer(ws, new, {'sessionId': 's'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            await ws.send_json({'jsonrpc': '2.0', 'id': prompt['id'], 'error': {
                'code': -32603, 'message': 'private ACP diagnostic',
            }})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        cfg = SimpleNamespace(group_profile_enabled=False, transport_error_fallback_text='Try again later')
        with patch.object(turns, 'load_misc_config', return_value=cfg):
            async with peer(script) as url:
                self._configure(url)
                try:
                    result = await self._run(is_private=True)
                finally:
                    await client.acp_client.close_acp()
        self.assertTrue(result.is_transport_error)
        self.assertEqual(self.sent, [('42', 'Try again later')])
        self.http.assert_not_called()

    async def test_private_messages_refire_from_im_queue_after_terminal(self):
        first_received, release_first = asyncio.Event(), asyncio.Event()
        queued_delivered = asyncio.get_running_loop().create_future()
        target = commands.alconna.Target('42', private=True)
        entered = []

        async def script(ws):
            await self._start_peer(ws)
            first_received.set()
            await asyncio.wait_for(release_first.wait(), 2)
            await self._finish_peer(ws)
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            self._assert_compat_prompt(prompt, 'queued human text', 'm:2')
            await answer(ws, prompt, {'messageId': 'u2'})
            await update(ws, 's', 'state_update', state='running')
            await update(ws, 's', 'agent_message', messageId='reply2', content=[
                {'type': 'text', 'text': '§\nqueued answer\n§'},
            ])
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await closed(ws)

        async def submit(text, ts, event_id):
            row = BufferedMessage(ts=ts, adapter='onebotv11', user_id='42', group_id=None,
                                  nickname='human', content=text, origin=MessageOrigin.human())
            row.id = self.store.append(row)
            self.assertIsNotNone(row.id)
            await relay._handle_passive_path(
                bot=self.bot, target=target, adapter_name='onebotv11', user_id='42', group_id=None,
                text=text, image_urls=[], is_private=True, now_ms=ts, origin=row.origin,
                rows=[row], event_msg_id=event_id,
            )

        run = turns._run_passive_turn

        async def observe(**kwargs):
            entered.append(kwargs['current_rows'][0].id)
            result = await run(**kwargs)
            if len(entered) == 2:
                queued_delivered.set_result(result)
            return result

        with patch.object(relay, '_QUEUE_AGGREGATE_WINDOW_SEC', 0), patch.object(relay, '_run_passive_turn', observe):
            async with peer(script) as url:
                self._configure(url)
                now = int(time.time() * 1000)
                first = asyncio.create_task(submit('human text', now, 'im-first'))
                try:
                    await asyncio.wait_for(first_received.wait(), 2)
                    await submit('queued human text', now + 1, 'im-second')
                    self.assertEqual(len(entered), 1)
                    self.assertEqual(self.sent, [])
                finally:
                    release_first.set()
                try:
                    await first
                    queued_result = await asyncio.wait_for(queued_delivered, 2)
                finally:
                    await client.acp_client.close_acp()

        self.assertEqual(len(set(entered)), 2)
        self.assertEqual(self.sent, [('42', 'progress'), ('42', 'plain reply'), ('42', 'queued answer')])
        self.assertFalse(mcp.inflight.is_inflight(make_inflight_key('onebotv11', True, '42', None)))
        reopened = DeliveryLedger(self.db)
        try:
            receipts = [row['msg_ids'] for row in list_components(reopened, queued_result.run_id)
                        if row['kind'] == 'primary' and row['state'] == 'sent']
            self.assertEqual(receipts, [['1003']])
        finally:
            reopened.close()
        self.http.assert_not_called()

    async def test_standard_baseline_peer_without_system_prompt_delivers_plain_text(self):
        async def script(ws):
            await handshake(ws, capabilities={'session': {}, '_meta': {'example.org/ignored': True}})
            new = await ws.receive_json(timeout=2)
            self.assertEqual(new['method'], 'session/new')
            self.assertEqual(set(new['params']), {'cwd'})
            await answer(ws, new, {'sessionId': 's'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(set(prompt['params']), {'sessionId', 'prompt', 'idempotencyKey'})
            human, route, system = prompt['params']['prompt']
            self.assertIn('当前时间：', system['text'])
            self.assertEqual(route, {'type': 'text', 'text': '\n\nMessage Context:\nPlatform: onebotv11\nChat Type: Group\nUser ID: 42\nGroup ID: 7\n\n'})
            self._assert_human_prompt(human, 'human text', 'm:1')
            await answer(ws, prompt, {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            await update(ws, 's', 'agent_message', messageId='reply', content=[
                {'type': 'text', 'text': 'Plain ACP reply\n§\nNot a section\n§'},
            ])
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await closed(ws)

        async with peer(script) as url:
            self._configure(url)
            try:
                result = await self._run(is_private=False)
                self.assertEqual(self.sent, [('7', 'Plain ACP reply\n§\nNot a section\n§')])
                primary = [row['state'] for row in list_components(self.tracker, result.run_id) if row['kind'] == 'primary']
                self.assertEqual(primary, ['sent'])
            finally:
                await client.acp_client.close_acp()
        self.http.assert_not_called()

    async def test_cancelled_foreground_does_not_publish_provisional_reply(self):
        async def script(ws):
            await self._start_peer(ws)
            await update(ws, 's', 'agent_message', messageId='draft', content=[
                {'type': 'text', 'text': '§\nprogress\n§'},
            ])
            await update(ws, 's', 'state_update', state='idle', stopReason='cancelled')
            await closed(ws)

        async with peer(script) as url:
            self._configure(url)
            result = await self._run(is_private=True)
            await client.acp_client.close_acp()
        self.assertTrue(result.is_interrupted)
        self.assertIsNone(result.run_id)
        self.assertEqual(self.sent, [])
        reopened = DeliveryLedger(self.db)
        try:
            delivery, = native_deliveries(self.db, reopened)
            self.assertEqual(delivery['expected_state'], 'cancelled')
            self.assertIsNone(delivery['plan_json'])
            self.assertEqual(list_components(reopened, delivery['run_id']), [])
        finally:
            reopened.close()
        self.http.assert_not_called()

    async def test_stale_admin_notice_cannot_answer_next_live_approval(self):
        notices = asyncio.Queue()
        retired = asyncio.Event()
        verified = asyncio.Event()

        async def notify(_bot, **kwargs):
            notices.put_nowait(kwargs['text'])

        async def script(ws):
            await self._start_peer(ws)
            await request_permission(ws, 17)
            await request_permission(ws, 18)
            await retired.wait()
            await ws.send_json({'jsonrpc': '2.0', 'method': '$/cancel_request', 'params': {'requestId': 17}})
            reply = await ws.receive_json(timeout=2)
            self.assertEqual((reply['id'], reply['result']['outcome']), (17, {'outcome': 'cancelled'}))
            verified.set()
            reply = await ws.receive_json(timeout=2)
            self.assertEqual((reply['id'], reply['result']['outcome']), (18, {'outcome': 'selected', 'optionId': 'yes'}))
            await self._finish_peer(ws)

        def event(verb, tail=''):
            text = f'{commands._display_cmd(verb)} {tail}'.strip()
            return SimpleNamespace(get_user_id=lambda: '55', get_plaintext=lambda: text)

        cmd_target = commands.alconna.Target('55', private=True)
        with patch.object(feedback, 'load_user_lists', return_value=SimpleNamespace(admin_users={'onebotv11:55'})), \
             patch.object(approvals.qqtpc_api, 'send_private_text', side_effect=notify), \
             patch.object(commands.alconna, 'get_target', return_value=cmd_target), \
             patch.object(commands, 'check_isolation', return_value=True), \
             patch.object(commands, '_is_admin', return_value=True):
            async with peer(script) as url:
                self._configure(url)
                chat = asyncio.create_task(self._run(is_private=True))
                try:
                    first_notice = await asyncio.wait_for(notices.get(), 2)
                    second_notice = await asyncio.wait_for(notices.get(), 2)
                    first, second = list(approvals._pending.values())
                    retired.set()
                    await asyncio.wait_for(verified.wait(), 2)
                    self.assertIs(approvals.peek_acp_permission(second.request_id), second)
                    old_command = first_notice.split(f'{commands._display_cmd("allow")} ')[1].splitlines()[0]
                    await commands.handle_allow(self.bot, event('allow', old_command), None)
                    self.assertIs(approvals.peek_acp_permission(second.request_id), second, 'retired notice selected a different request')
                    self.assertEqual(old_command, f'#{first.approval_id}')
                    await commands.handle_allow(self.bot, event('allow'), None)
                    self.assertIs(approvals.peek_acp_permission(second.request_id), second, 'bare command selected an ACP request')
                    await commands.handle_allow(self.bot, event('allow', f'#{second.approval_id} extra'), None)
                    self.assertIs(approvals.peek_acp_permission(second.request_id), second, 'invalid extra arg consumed the approval')
                    self.assertIn(f'{commands._display_cmd("allow")} #{second.approval_id}', second_notice.splitlines())
                    await commands.handle_allow(self.bot, event('allow', f'#{second.approval_id}'), None)
                    self.assertIsNone(next(iter(approvals._pending.values()), None))
                    self.assertIsNotNone((await chat).run_id)
                finally:
                    if not chat.done():
                        chat.cancel()
                    await asyncio.gather(chat, return_exceptions=True)
        self.http.assert_not_called()
