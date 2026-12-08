"""IM relay/refire against a scripted loopback ACP peer and SQLite."""
import asyncio
from contextlib import closing
import sqlite3
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests._ledger_assertions import list_components
from tests import test_acp_host_handlers as host
from tests.test_acp_v2_wire import fail
from nonebot_plugin_harness_acp.core import inflight
from nonebot_plugin_harness_acp.core.session import SessionManager


def pending_stats(registry, key):
    slot = registry._slots.get(key)
    return (len(slot.commissions), slot.followup is not None) if slot else (0, False)


def chat_bodies(text):
    """聊天正文 → 逐条正文（旧→新）；只取行头与正文分离的消息段。"""
    bodies = []
    for block in text.split('\n\n'):
        head, sep, body = block.partition(':\n')
        if sep and head.startswith('['):
            bodies.append(body)
    return bodies


class ACPQueueFlowTests(unittest.IsolatedAsyncioTestCase):
    _configure = host.HostHandlerTests._configure

    async def asyncSetUp(self):
        await host.HostHandlerTests.asyncSetUp(self)
        self.sessions = SessionManager()
        self.sessions.bind_delivery_ledger(self.tracker)
        for mod in (host.turns, host.commands):
            self.stack.enter_context(patch.object(mod, 'session_manager', self.sessions))

    async def test_clear_reclaims_only_old_pending_work_before_acp_close(self):
        reg = host.mcp.inflight
        key = host.make_inflight_key('onebotv11', False, '42', '7')
        other = host.make_inflight_key('onebotv11', False, '42', '8')

        def enter(mid, uid, gen, *, commission=True, route=key):
            row = host.BufferedMessage(
                ts=mid, id=mid, adapter='onebotv11', group_id=route[1].split(':')[1],
                user_id=uid, nickname=uid, content=str(mid), origin=host.MessageOrigin.human(),
                delivery_generation=gen,
            )
            return reg.try_enter(route, row, now_ms=mid, is_direct=commission,
                                 original_msg_id=str(mid), commission=commission)

        self.assertEqual(enter(1, 'initial', 0), 'entered')
        self.assertEqual(enter(2, 'A', 0), 'queued')
        self.assertEqual(enter(3, 'B', 0), 'queued')
        self.assertEqual(enter(4, 'observer', 0, commission=False), 'queued')
        self.assertEqual(enter(5, 'initial', 0, route=other), 'entered')
        self.assertEqual(enter(6, 'neighbor', 0, route=other), 'queued')

        async def close(*args, **kwargs):
            self.assertEqual(self.sessions.get_delivery_generation('onebotv11', False, '42', '7'), 1)
            self.assertTrue(reg.is_inflight(key), 'Clear must not release the running turn slot')
            self.assertEqual(pending_stats(reg, key), (0, False))
            self.assertEqual(pending_stats(reg, other), (1, False))
            self.assertEqual(enter(7, 'late-old', 0), 'queued')  # retired without admission
            self.assertEqual(enter(8, 'A', 1), 'queued')
            self.assertEqual(enter(9, 'B', 1), 'queued')
            self.assertEqual(enter(10, 'A', 1), 'queued')
            self.assertEqual(enter(11, 'C', 1), 'queue_full')
            return True

        target = host.commands.alconna.Target('7', private=False)
        with patch.object(host.commands.alconna, 'get_target', return_value=target), \
             patch.multiple(host.commands, check_isolation=lambda *args: True,
                            get_adapter_name=lambda *args: 'onebotv11', _is_admin=lambda *args: False), \
             patch.object(host.commands.acp_client, 'clear_acp_session', AsyncMock(side_effect=close)):
            await host.commands.handle_clear(self.bot, SimpleNamespace(get_user_id=lambda: '42'), None)

        first = reg.pop_next_pending(key, after_ts=100)
        second = reg.pop_next_pending(key, after_ts=first.msg.ts)
        self.assertEqual([row.id for row in first.fragments], [8, 10])
        self.assertEqual([row.id for row in second.fragments], [9])
        self.assertIsNone(reg.pop_next_pending(key, after_ts=100))

    async def test_first_new_generation_refire_does_not_inherit_old_depth(self):
        target = host.commands.alconna.Target('7', private=False)
        key = host.make_inflight_key('onebotv11', False, '42', '7')
        reg = host.mcp.inflight
        old = host.BufferedMessage(ts=1, adapter='onebotv11', group_id='7', user_id='42',
                                   nickname='human', content='old', origin=host.MessageOrigin.human(),
                                   delivery_generation=0)
        reg.try_enter(key, old, is_direct=True, original_msg_id='1', now_ms=1, commission=True)
        seen, spawned = [], []

        async def run_turn(**kwargs):
            buffered = kwargs['current_buffered']
            seen.append((buffered.delivery_generation, buffered.content))
            if buffered is old:
                self.sessions.clear_session('onebotv11', False, '42', '7')
                for n in (2, 3):
                    new = host.BufferedMessage(ts=n, adapter='onebotv11', group_id='7', user_id=str(n),
                                               nickname='human', content=f'new {n}', origin=old.origin,
                                               delivery_generation=1)
                    self.assertEqual(reg.try_enter(key, new, is_direct=True, original_msg_id=str(n),
                                                   now_ms=n, commission=True,
                                                   route=inflight.PendingRoute(self.bot, target, 'reactive')), 'queued')

        def spawn(coro):
            spawned.append(asyncio.create_task(coro))

        with patch.object(host.relay, '_run_reactive_turn', side_effect=run_turn), \
             patch.object(host.relay, 'spawn_bg_task', side_effect=spawn):
            await host.relay._refire(
                key=key, trigger_msg=old, is_direct=True, addressed_to_bot=True,
                original_msg_id='1', depth=inflight.MAX_REFIRE_DEPTH, mode='reactive',
                bot=self.bot, target=target, adapter_name='onebotv11', group_id='7',
            )
            for task in spawned:
                await asyncio.wait_for(task, 2)
        self.assertEqual(seen, [(0, 'old'), (1, 'new 2'), (1, 'new 3')])
        self.assertFalse(reg.is_inflight(key))

    async def _submit(self, user, text, ts, *, group=None):
        adapter = 'onebotv11'
        row = host.BufferedMessage(
            ts=ts, adapter=adapter, user_id=user, group_id=group, nickname=user,
            content=text, origin=host.MessageOrigin.human(), delivery_generation=0,
        )
        row.id = self.store.append(row)
        self.assertIsNotNone(row.id)
        kwargs = dict(
            bot=self.bot, target=host.commands.alconna.Target(group or user, private=group is None),
            adapter_name=adapter, user_id=user, group_id=group, text=text, image_urls=[],
            now_ms=ts, origin=row.origin, rows=[row], event_msg_id=f'im-{row.id}',
            source_event_id=f'm:{row.id}', delivery_generation=0,
        )
        if group is None:
            await host.relay._handle_passive_path(is_private=True, **kwargs)
        else:
            host.mcp.active_sessions.trigger(adapter, group, user, now_ms=ts)
            await host.relay._handle_reactive_path(is_direct=True, addressed_to_bot=True, **kwargs)
        return row.id

    async def _drain(self, url, key, first, *, backend='standard'):
        self._configure(url, backend)
        spawned = []
        real_spawn = host.relay.spawn_bg_task

        def spawn(coro):
            task = real_spawn(coro)
            spawned.append(task)
            return task

        with patch.object(host.relay, 'spawn_bg_task', spawn), \
                patch.object(host.relay, '_QUEUE_AGGREGATE_WINDOW_SEC', 0):
            try:
                first_id = await asyncio.wait_for(first, 5)
                for task in spawned:  # Refires append the next hop before returning.
                    await asyncio.wait_for(task, 5)
            finally:
                await host.client.acp_client.close_acp()
        self.assertFalse(host.mcp.inflight.is_inflight(key))
        self.http.assert_not_called()
        return first_id

    def _deliveries(self):
        with closing(sqlite3.connect(self.db)) as db, closing(host.DeliveryLedger(self.db)) as ledger:
            return [
                (source, state, [r['msg_ids'] for r in list_components(ledger, delivery_id)
                                 if r['kind'] == 'primary' and r['state'] == 'sent'])
                for delivery_id, source, state in db.execute(
                    'SELECT delivery_id, source_event_id, expected_state FROM delivery_ledger ORDER BY delivery_seq'
                )
            ]

    async def test_private_input_queued_during_failed_refire_is_submitted_once(self):
        key = host.make_inflight_key('onebotv11', True, '42', None)
        prompts, queued_ids = [], []
        now = int(time.time() * 1000)

        async def script(ws):
            await host.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            new = await ws.receive_json(timeout=2)
            self.assertEqual(new['method'], 'session/new')
            await host.answer(ws, new, {'sessionId': 's'})
            async for frame in ws:
                request = frame.json()
                if request['method'] == 'session/resume':
                    await host.answer(ws, request, {'sessionId': 's', 'state': 'idle'})
                    continue
                self.assertEqual(request['method'], 'session/prompt')
                prompts.append(request['params']['prompt'])
                index = len(prompts)
                if index <= 2:
                    text = ('second input', 'third input')[index - 1]
                    queued_ids.append(await self._submit('42', text, now + index))
                    self.assertEqual(pending_stats(host.mcp.inflight, key), (1, False))
                if index == 2:
                    await fail(ws, request, -32603, 'scripted failure in refire')
                    continue
                await host.answer(ws, request, {'messageId': f'u{index}'})
                await host.update(ws, 's', 'state_update', state='running')
                await host.update(ws, 's', 'agent_message', messageId=f'a{index}', content=[
                    {'type': 'text', 'text': f'§\nanswer {index}\n§'},
                ])
                await host.update(ws, 's', 'state_update', state='idle', stopReason='end_turn')

        async with host.peer(script) as url:
            first_id = await self._drain(url, key, self._submit('42', 'first input', now))

        self.assertEqual([chat_bodies(blocks[0]['text'])[-1:] for blocks in prompts],
                         [[f'{ordinal} input'] for ordinal in ('first', 'second', 'third')])
        for blocks, row_id in zip(prompts, [first_id, *queued_ids], strict=True):
            self.assertEqual(len(blocks), 2)
            region = blocks[0]['text']
            self.assertNotIn('<聊天消息区域起始>', region)
            self.assertIn(f'[m:{row_id}]', region)
            self.assertNotIn('本轮消息索引', region)
            self.assertIn('当前时间：', blocks[1]['text'])
        self.assertEqual(self.sent, [('42', 'answer 1'), ('42', 'answer 3')])
        self.assertEqual(self._deliveries(), [
            (f'm:{first_id}', 'terminal', [['1001']]),
            (f'm:{queued_ids[0]}', 'unpublished', []),
            (f'm:{queued_ids[1]}', 'terminal', [['1002']]),
        ])

    async def _group_commissions(self, *, fail_refire=False):
        key = host.make_inflight_key('onebotv11', False, '42', '7')
        prompts, indexes, queued_ids = [], [], []
        now = int(time.time() * 1000)

        async def script(ws):
            await host.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            new = await ws.receive_json(timeout=2)
            self.assertEqual(new['method'], 'session/new')
            await host.answer(ws, new, {'sessionId': 's'})
            async for frame in ws:
                request = frame.json()
                if request['method'] == 'session/resume':
                    await host.update(ws, 's', 'state_update', state='idle')
                    await host.answer(ws, request, {})
                    continue
                self.assertEqual(request['method'], 'session/prompt')
                blocks = request['params']['prompt']
                prompts.append(chat_bodies(blocks[0]['text']))
                indexes.append(blocks[0]['text'])
                index = len(prompts)
                if index == 1:
                    for offset, (user, text) in enumerate((('43', 'A1'), ('44', 'B1'), ('43', 'A2')), 1):
                        queued_ids.append(await self._submit(user, text, now + offset, group='7'))
                    self.assertEqual(pending_stats(host.mcp.inflight, key), (2, False))
                if index == 2 and fail_refire:
                    await fail(ws, request, -32603, 'scripted failure in group refire')
                    continue
                await host.answer(ws, request, {'messageId': f'u{index}'})
                await host.update(ws, 's', 'state_update', state='running')
                await host.update(ws, 's', 'agent_message', messageId=f'a{index}',
                                  content=[{'type': 'text', 'text': f'§\nanswer {index}\n§'}])
                await host.update(ws, 's', 'state_update', state='idle', stopReason='end_turn')

        async with host.peer(script) as url:
            first_id = await self._drain(url, key, self._submit('42', 'initial', now, group='7'))
        return first_id, queued_ids, prompts, indexes

    async def test_interleaved_group_commissions_reach_native_acp_in_fifo_order(self):
        first_id, queued_ids, prompts, indexes = await self._group_commissions()
        self.assertEqual(prompts[0][-1:], ['initial'])
        self.assertEqual(prompts[1][-2:], ['A1', 'A2'])
        self.assertEqual(prompts[2][-1:], ['B1'])
        a1, b1, a2 = queued_ids
        self.assertLess(indexes[1].index(f'[m:{a1}]'), indexes[1].index(f'[m:{a2}]'))
        # B1 是排队中的委托：可在第二轮作为未推送历史行带到对端，但第二轮触发批
        # 仍是 A1→A2（见上），B1 到第三轮才成为触发批。
        self.assertIn(f'[m:{b1}]', indexes[2])
        self.assertEqual(self.sent, [('7', 'answer 1'), ('7', 'answer 2'), ('7', 'answer 3')])
        self.assertEqual(self._deliveries(), [
            (f'm:{first_id}', 'terminal', [['1001']]),
            (f'm:{a1}', 'terminal', [['1002']]),
            (f'm:{b1}', 'terminal', [['1003']]),
        ])

    async def test_failed_group_refire_is_not_replayed_and_preserves_next_commission(self):
        first_id, (a1, b1, a2), prompts, indexes = await self._group_commissions(fail_refire=True)
        self.assertEqual(prompts[0][-1:], ['initial'])
        self.assertEqual(prompts[1][-2:], ['A1', 'A2'])
        self.assertEqual(prompts[2][-1:], ['B1'])
        self.assertIn(f'[m:{a2}]', indexes[1])
        self.assertIn(f'[m:{b1}]', indexes[2])
        # 第二轮准入失败不推进水位：第三轮把未成功的 A1/A2 作为未推送历史重带一遍。
        self.assertIn(f'[m:{a1}]', indexes[2])
        self.assertEqual(self.sent, [('7', 'answer 1'), ('7', 'answer 3')])
        self.assertEqual(self._deliveries(), [
            (f'm:{first_id}', 'terminal', [['1001']]),
            (f'm:{a1}', 'unpublished', []),
            (f'm:{b1}', 'terminal', [['1002']]),
        ])

    async def test_failed_group_refire_still_respects_refire_depth_cap(self):
        with patch.object(inflight, 'MAX_REFIRE_DEPTH', 1):
            first_id, (a1, _, _), prompts, _ = await self._group_commissions(fail_refire=True)
        self.assertEqual(prompts[0][-1:], ['initial'])
        self.assertEqual(prompts[1][-2:], ['A1', 'A2'])
        self.assertEqual(self._deliveries(), [
            (f'm:{first_id}', 'terminal', [['1001']]),
            (f'm:{a1}', 'unpublished', []),
        ])
