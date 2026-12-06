"""Actual QQ SDK parser/matcher plus ACP, with platform send as the only I/O double."""
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import test_acp_v2_wire as wire
from tests import test_milky_file_transfer as qq
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core import acp_client as client_module
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.handlers import message_turns

COMMAND = '/native-probe   Keep  --flag\nsecond line'
SID = 'bound-command-session'
RESULT = 'native command receipt'

class NativeCommandIngress(unittest.IsolatedAsyncioTestCase):
    GROUP = qq.CommandReplayMatrixTests.GROUP

    def setUp(self):
        qq.CommandReplayMatrixTests.setUp(self)
        root = Path(self.enterContext(qq.tempfile.TemporaryDirectory()))
        self.ledger = DeliveryLedger(root / 'deliveries.db')
        self.addCleanup(self.ledger.close)
        self.session.bind_delivery_ledger(self.ledger)
        self.enterContext(patch.object(qq.mcp, 'delivery_ledger', self.ledger))
        self.enterContext(patch.object(message_turns, 'session_manager', self.session))
        if matcher := getattr(qq.commands, 'native_slash_command', None):
            self.enterContext(patch.dict(qq.nb_message.matchers, {90: [matcher]}))
        self.sends = []
        async def send(_self, **kwargs):
            self.sends.append(str(_self))
            return None
        self.enterContext(patch.object(qq.UniMessage, 'send', send))
        async def platform_send(**kwargs):
            self.sends.append(kwargs['text'])
        self.enterContext(patch.object(message_turns, 'send_text_with_media', platform_send))

    async def test_same_exact_native_command_and_redelivery_on_both_qq_adapters(self):
        scripted = []
        async def agent(ws):
            await wire.handshake(ws)
            for i in range(2):
                setup = await wire.receive(ws, 'session/new', {'cwd': '/workspace'})
                sid = f'{SID}-{i}'
                opts = {'availableCommands': [{'name': 'native-probe', 'description': 'test command'}]}
                await wire.answer(ws, setup, {'sessionId': sid, **opts})
                for j, expected in enumerate(('seed', COMMAND)):
                    request = await ws.receive_json(timeout=2)
                    self.assertEqual('session/prompt', request['method'])
                    self.assertEqual(sid, request['params']['sessionId'])
                    self.assertEqual([{'type':'text', 'text': expected}], request['params']['prompt'])
                    scripted.append((sid, expected))
                    await wire.answer(ws, request, {'messageId': f'u-{i}-{j}'})
                    await wire.update(ws, sid, 'state_update', state='running')
                    await wire.update(ws, sid, 'agent_message', messageId=f'a-{i}-{j}',
                                      content=[{'type':'text', 'text': RESULT if j else 'seeded'}])
                    await wire.update(ws, sid, 'state_update', state='idle', stopReason='end_turn')
            await ws.receive(timeout=2)
        async with wire.peer(agent) as url:
            cfg = Config(agent_acp_backend='standard', agent_acp_url=url, agent_acp_cwd='/workspace', agent_api_timeout=2)
            client = client_module.ACPClient()
            with patch.object(qq.commands, 'acp_client', client), patch.object(message_turns, 'acp_client', client), \
                 patch.object(client_module, 'plugin_config', cfg):
                try:
                    for i, adapter in enumerate(self.bots):
                        scope = qq.CommandReplayMatrixTests.scope(self, adapter, True, user=qq.PEER + i)
                        if i:
                            self.lists.allow_users.add(f'{adapter}:{qq.PEER + i}')
                            self.lists.admin_users.add(f'{adapter}:{qq.PEER + i}')
                        before = len(self.sends)
                        text = ((f'/{qq.commands.CMD_PREFIX} ' + COMMAND[1:]) if qq.commands.CMD_PREFIX else COMMAND)
                        key = self.session.get_session_key(*scope)
                        await client._get_acp_host().candidate.chat(session_key=key, content='seed',
                                                                     system_prompt='', idempotency_key=f'seed-{i}')
                        payload = qq.CommandReplayMatrixTests.wire(self, adapter, True, text, seq=700 + i, user=qq.PEER + i)
                        await qq.CommandReplayMatrixTests.deliver_wire(self, self.bots[adapter], payload)
                        self.assertEqual(self.sends[before:], [RESULT])
                        await qq.CommandReplayMatrixTests.deliver_wire(self, self.bots[adapter], payload)
                        self.assertEqual(self.sends[before:], [RESULT])
                    self.dispatch.assert_not_awaited()
                    self.assertEqual([text for _, text in scripted], ['seed', COMMAND, 'seed', COMMAND])
                finally:
                    await client.close_acp()

    parse_wire = qq.CommandReplayMatrixTests.parse_wire
