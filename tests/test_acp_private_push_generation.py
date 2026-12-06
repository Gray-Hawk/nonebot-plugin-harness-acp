"""Push history respects Clear at both asynchronous boundaries."""
import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from tests._acp_live_fixture import LiveFixture, CallerScope, commands, mcp
from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
from nonebot_plugin_harness_acp.mcp.tools import push_message as push


class PrivatePushGenerationTests(LiveFixture, IsolatedAsyncioTestCase):
    async def _race(self, *, at, cleared_owner='42'):
        sessions = self.fresh_session()
        target = commands.alconna.Target('42', private=True)
        clear_target = commands.alconna.Target(cleared_owner, private=True)
        reached, release = asyncio.Event(), asyncio.Event()
        original = commands.alconna.UniMessage.send

        async def hold():
            reached.set()
            await asyncio.wait_for(release.wait(), 2)

        async def send(message, **kwargs):
            if at == 'ack' and str(message) == 'private checkpoint':
                await hold()
            return await original(message, **kwargs)

        async def nickname(bot):
            if at == 'nickname':
                await hold()
            return 'Fixture Bot'

        name_lookup = AsyncMock(side_effect=nickname)
        with patch.object(commands.alconna.UniMessage, 'send', send), \
             patch.object(commands.alconna, 'get_target', return_value=clear_target), \
             patch.multiple(commands, check_isolation=lambda *args: True,
                            get_adapter_name=lambda *args: 'onebotv11'), \
             patch.object(push, 'session_manager', sessions), \
             patch.object(push, 'logger') as log, \
             patch.object(push, '_resolve_private_push', return_value=(self.bot, target, '99')), \
             patch.object(push, 'validate_push_context'), patch.object(push, 'get_bot_nickname', name_lookup):
            task = asyncio.create_task(push.push_message_impl(
                push.PushMessageInput(adapter='onebotv11', user_id='42', text='private checkpoint', task_id='card-fixture'),
                active_sessions=mcp.active_sessions, bot_registry=BotRegistry(),
                scope=CallerScope.dev(), message_buffer=mcp.message_buffer,
            ))
            try:
                await asyncio.wait_for(reached.wait(), 2)
                await commands.handle_clear(self.bot, SimpleNamespace(get_user_id=lambda: cleared_owner), None)
            finally:
                release.set()
                result = await asyncio.wait_for(task, 2)

        self.assertTrue(result.ok)
        self.assertIn("task_id='card-fixture'", str(log.info.call_args_list))
        self.assertEqual(self.sent.count(('42', 'private checkpoint')), 1)
        history = mcp.message_buffer.get_recent('onebotv11', None, 10, owner_user_id='42')
        self.assertEqual([(row.content, row.nickname) for row in history],
                         [] if cleared_owner == '42' else [('private checkpoint', 'Fixture Bot')])
        self.assertEqual(name_lookup.await_count, int(at == 'nickname' or cleared_owner != '42'))

    async def test_clear_during_private_push_ack_does_not_retry_or_lookup_nickname(self):
        await self._race(at='ack')

    async def test_clear_during_nickname_lookup_does_not_write_private_history(self):
        await self._race(at='nickname')

    async def test_clear_of_another_owner_does_not_fence_the_private_ack(self):
        await self._race(at='ack', cleared_owner='43')
