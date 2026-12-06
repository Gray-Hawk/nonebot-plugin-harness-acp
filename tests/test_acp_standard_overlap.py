"""Standard-only overlap probe using the real handlers and reopened NB delivery ledger."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_acp_v2_wire as wire
from tests._acp_live_fixture import LiveFixture, CallerScope, client, commands, mcp
from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
from nonebot_plugin_harness_acp.mcp.tools import push_message as push


class OverlapEvidence(LiveFixture, unittest.IsolatedAsyncioTestCase):
    async def test_same_body_does_not_prove_which_reply_a_prior_push_represented(self):
        sessions = self.fresh_session()
        target = commands.alconna.Target('7', private=False)
        import time
        now = int(time.time()*1000)
        mcp.active_sessions.trigger('onebotv11', '7', '42', now_ms=now)
        registry = BotRegistry()
        registry.upsert('onebotv11', 'group', '7', '99', target, now)
        send_entered, release_ack, prompted, release_reply = (asyncio.Event() for _ in range(4))
        body = 'synthetic overlapping notification'
        original_send = commands.alconna.UniMessage.send

        async def platform_ack(message, *, target, bot, **kw):
            if not send_entered.is_set():
                send_entered.set()
                await asyncio.wait_for(release_ack.wait(), 2)
            return await original_send(message, target=target, bot=bot, **kw)

        async def agent(ws):
            await wire.handshake(ws)
            new = await ws.receive_json(timeout=2)
            await wire.answer(ws, new, {'sessionId': 'standard'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            self.assertNotIn('_meta', prompt['params'])
            await wire.answer(ws, prompt, {'messageId': 'ordinary-input'})
            await wire.update(ws, 'standard', 'user_message', messageId='ordinary-input', content=prompt['params']['prompt'])
            await wire.update(ws, 'standard', 'state_update', state='running')
            prompted.set()
            await asyncio.wait_for(release_reply.wait(), 2)
            await wire.update(ws, 'standard', 'agent_message', messageId='ordinary-output', content=[{'type':'text', 'text':body}])
            await wire.update(ws, 'standard', 'state_update', state='idle', stopReason='end_turn')
            await ws.receive(timeout=2)

        self.bot.call_api = AsyncMock(return_value={})
        with patch.object(commands.alconna.UniMessage, 'send', platform_ack), \
             patch.object(push, 'get_bot', return_value=self.bot), patch.object(push, 'session_manager', sessions), \
             patch.object(push, 'get_bot_nickname', AsyncMock(return_value='fixture bot')):
            async with wire.peer(agent) as url:
                self._configure(url)
                outbound = asyncio.create_task(push.push_message_impl(
                    push.PushMessageInput(adapter='onebotv11', group_id='7', text=body), active_sessions=mcp.active_sessions,
                    bot_registry=registry, scope=CallerScope.dev(), message_buffer=mcp.message_buffer))
                try:
                    await asyncio.wait_for(send_entered.wait(), 2)
                    turn = asyncio.create_task(self._run(is_private=False))
                    await asyncio.wait_for(prompted.wait(), 2)
                    release_ack.set()
                    pushed = await asyncio.wait_for(outbound, 2)
                    self.assertTrue(pushed.ok)
                    self.assertNotIn('push_ack_ref', pushed.model_dump())
                    release_reply.set()
                    result = await asyncio.wait_for(turn, 2)
                finally:
                    await client.acp_client.close_acp()
        self.assertEqual(self.sent, [('7', body), ('7', body)])
        state, components = self.rows(result.run_id)
        self.assertEqual(state, 'terminal')
        self.assertEqual(components['primary:0'][0:2], ('sent', 1))
        self.assertNotEqual(components['primary:0'][2], [])