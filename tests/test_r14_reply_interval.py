"""Real turn handlers must pace visible batches and fence cleared segments."""
import unittest
from unittest.mock import patch

from tests import test_acp_host_handlers as fixture
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config


class SegmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixture.HostHandlerTests.asyncSetUp(self)
        self.waits = []

    async def drive(self, *, private, config, interrupt=False):
        turns = fixture.turns
        cfg = parse_chat_config(config)
        time_elapsed = 0.0
        route = 'onebotv11', private, '42', None if private else '7'

        async def wait(seconds):
            nonlocal time_elapsed
            self.assertEqual(len(self.sent), 1, 'first segment must be sent before sleep')
            self.waits.append(seconds)
            time_elapsed += seconds
            if interrupt:
                turns.session_manager.clear_session(*route)

        async def script(ws):
            await self._start_peer(ws)
            await self._finish_peer(ws)
            await fixture.closed(ws)

        with patch.object(turns, 'load_chat_config', return_value=cfg), \
             patch.object(turns, 'asyncio', wraps=turns.asyncio) as clock, \
             patch.object(turns, 'monotonic', create=True, side_effect=lambda: time_elapsed):
            clock.sleep = wait
            async with fixture.peer(script) as url:
                self._configure(url)
                await self._run(is_private=private)
                await fixture.client.acp_client.close_acp()

    _start_peer = fixture.HostHandlerTests._start_peer
    _assert_compat_prompt = fixture.HostHandlerTests._assert_compat_prompt
    _assert_human_prompt = fixture.HostHandlerTests._assert_human_prompt
    _finish_peer = fixture.HostHandlerTests._finish_peer
    _configure = fixture.HostHandlerTests._configure
    _run = fixture.HostHandlerTests._run

    async def test_default_private(self):
        await self.drive(private=True, config={})
        self.assertEqual(self.waits, [3.0])
        self.assertEqual([text for _, text in self.sent], ['progress', 'plain reply'])

    async def test_custom_group(self):
        await self.drive(private=False, config={'reply_segment_interval_sec': 0.25})
        self.assertEqual(self.waits, [0.25])
        self.assertEqual([text for _, text in self.sent], ['progress', 'plain reply'])

    async def test_zero(self):
        await self.drive(private=True, config={'reply_segment_interval_sec': 0})
        self.assertEqual(self.waits, [])
        self.assertEqual([text for _, text in self.sent], ['progress', 'plain reply'])

    async def test_clear_during_wait(self):
        await self.drive(private=False, config={}, interrupt=True)
        self.assertEqual(self.waits, [3.0])
        self.assertEqual([text for _, text in self.sent], ['progress'])

    async def test_native_command_uses_same_pacer(self):
        turns = fixture.turns
        from nonebot_plugin_harness_acp.core.session import SessionManager

        route = ('onebotv11', True, '42', None)
        manager = SessionManager()
        manager.bind_delivery_ledger(self.tracker)
        key = manager.get_session_key(*route)

        async def script(ws):
            await fixture.handshake(ws)
            await fixture.answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's',
                'availableCommands': [{'name': 'status', 'description': 'status'}]})
            seed = await ws.receive_json(timeout=2)
            await fixture.answer(ws, seed, {'messageId': 'seed'})
            await fixture.update(ws, 's', 'state_update', state='running')
            await fixture.update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            command = await ws.receive_json(timeout=2)
            self.assertEqual(command['params']['prompt'], [{'type': 'text', 'text': '/status'}])
            await fixture.answer(ws, command, {'messageId': 'command'})
            await fixture.update(ws, 's', 'state_update', state='running')
            await self._finish_peer(ws)
            await fixture.closed(ws)

        async def wait(seconds):
            self.assertEqual(self.sent, [('42', 'progress')])
            self.waits.append(seconds)

        with patch.object(turns, 'session_manager', manager), \
             patch.object(turns, 'load_chat_config', return_value=parse_chat_config({})), \
             patch.object(turns, 'monotonic', return_value=25.0), \
             patch.object(turns, 'asyncio', wraps=turns.asyncio) as clock:
            clock.sleep = wait
            async with fixture.peer(script) as url:
                self._configure(url)
                client = fixture.client.acp_client
                try:
                    await client._get_acp_host().candidate.chat(session_key=key, content='seed',
                                                               system_prompt='', idempotency_key='seed')
                    await turns.run_native_slash(bot=self.bot, target=fixture.commands.alconna.Target('42', private=True),
                        client=client, route=route, session_key=key, source_event_id=None, text='/status', name='status')
                finally:
                    await client.close_acp()
        self.assertEqual(self.waits, [3.0])
        self.assertEqual(self.sent, [('42', 'progress'), ('42', 'plain reply')])
