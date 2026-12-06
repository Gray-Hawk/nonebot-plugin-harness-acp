"""The admin response acknowledges local selection, not native ACP settlement."""
import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from tests import test_acp_host_handlers as fixture
from tests.test_acp_permission_retirement import request_permission
from tests.test_acp_v2_wire import answer, handshake, peer, update


class ApprovalAcknowledgementTests(IsolatedAsyncioTestCase):
    asyncSetUp = fixture.HostHandlerTests.asyncSetUp
    _configure = fixture.HostHandlerTests._configure
    _run = fixture.HostHandlerTests._run

    async def test_local_ack_does_not_claim_native_approval_settlement(self):
        commands = fixture.commands
        notices = asyncio.Queue()
        native_request, release_rejection = asyncio.Event(), asyncio.Event()
        target = commands.alconna.Target('55', private=True)

        async def notify(_bot, **kwargs):
            notices.put_nowait(kwargs['text'])

        async def agent(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            await answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            await answer(ws, prompt, {'messageId': 'u'})
            await update(ws, 's', 'state_update', state='running')
            await request_permission(ws, 71)
            response = await ws.receive_json(timeout=2)
            self.assertEqual(response['id'], 71)
            self.assertEqual(response['result']['outcome']['outcome'], 'selected')
            native_request.set()
            await asyncio.wait_for(release_rejection.wait(), 3)
            await update(ws, 's', 'agent_message', messageId='a', content=[{'type':'text','text':'§\nturn finished\n§'}])
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await fixture.closed(ws)

        with patch.object(fixture.feedback, 'load_user_lists',
                          return_value=SimpleNamespace(admin_users={'onebotv11:55'})), \
             patch.object(fixture.approvals.qqtpc_api, 'send_private_text', side_effect=notify), \
             patch.object(commands.alconna, 'get_target', return_value=target), \
             patch.object(commands, 'check_isolation', return_value=True), \
             patch.object(commands, '_is_admin', return_value=True):
            async with peer(agent) as url:
                self._configure(url)
                turn = asyncio.create_task(self._run(is_private=True))
                try:
                    notice = await asyncio.wait_for(notices.get(), 2)
                    prefix = f'{commands._display_cmd("approve")} once '
                    command = next(line for line in notice.splitlines() if line.startswith(prefix))
                    event = SimpleNamespace(get_user_id=lambda: '55', get_plaintext=lambda: command)
                    # Must return to the admin while the real native RPC still has no response.
                    await asyncio.wait_for(commands.handle_approve(self.bot, event, None), 2)
                    await asyncio.wait_for(native_request.wait(), 2)
                    (admin_reply,) = [text for recipient, text in self.sent if recipient == '55']
                    self.assertIsNone(next(iter(fixture.approvals._pending.values()), None))
                    release_rejection.set()
                    await asyncio.wait_for(turn, 2)
                finally:
                    release_rejection.set()
                    await fixture.client.acp_client.close_acp()
                    await asyncio.gather(turn, return_exceptions=True)

        self.assertIn('已在本地记录选择: once', admin_reply)
        self.assertIn('未确认 ACP 处理结果', admin_reply)
        self.assertEqual([text for recipient, text in self.sent if recipient == '55'], [admin_reply])
        self.http.assert_not_called()
