"""Run the same outbound contracts through real adapter serializers, with only I/O replaced."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from tests.test_poke_tool import _real_bot, _StubDriver
from tests.test_sticker_outbound import PNG
from tests.test_attempt_token_stale_write import land_run
from nonebot.adapters.milky import Adapter as MilkyAdapter, Bot as MilkyBot
from nonebot.adapters.milky.config import ClientInfo
from nonebot.drivers import Response
from nonebot_plugin_alconna import Target
from nonebot_plugin_harness_acp.core import outbound, platform_compat
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.handlers.message_feedback import _emoji_like_quiet


def wire_peer(tag, reply):
    if tag == 'onebotv11':
        bot, socket = _real_bot(reply)
        frames = []
        send = socket.send

        async def record(payload):
            frame = json.loads(payload)
            frames.append({key: frame[key] for key in ('action', 'params')})
            if reply is not None:
                await send(payload)

        socket.send = record
        return bot, frames
    adapter = MilkyAdapter(_StubDriver())
    frames = []

    async def request(req):
        frames.append({'action': req.url.path.rsplit('/', 1)[-1], 'params': json.loads(req.content)})
        if reply is None:
            raise TimeoutError('fixture lost acknowledgement')
        return Response(200, content=json.dumps(reply))

    adapter.request = request
    bot = MilkyBot(adapter, '4242', ClientInfo(host='127.0.0.1', port=9))
    return bot, frames


def accepted(data=None):
    return {'status': 'ok', 'retcode': 0, 'data': data}


class QQTPCOutboundTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_receipt_is_not_addressable_from_another_transport(self):
        from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
        from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
        from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore

        with TemporaryDirectory() as directory:
            store = MessageStore(Path(directory) / 'messages.db')
            self.addCleanup(store.close)
            for group_id in ('54321', None):
                owner = '8888' if group_id is None else None
                for tag, other in (('onebotv11', 'milky'), ('milky', 'onebotv11')):
                    with self.subTest(tag=tag, group_id=group_id):
                        mid = store.append(BufferedMessage(
                            ts=123, adapter=tag, group_id=group_id, user_id='8888',
                            nickname='fixture', content='fixture message', origin=MessageOrigin.human(),
                            qq_message_id='321',
                        ))
                        self.assertEqual(store.get_reply_target(tag, group_id, mid, owner_user_id=owner),
                                         ('321', '8888'))
                        self.assertIsNone(store.get_reply_target(other, group_id, mid, owner_user_id=owner))

    async def sticker(self, tag, private, case):
        row = {'message_id': 321} if tag == 'onebotv11' else {'message_seq': 321, 'time': 123}
        reply = {
            'id': accepted(row), 'no_id': accepted({}),
            'rejected': {'status': 'failed', 'retcode': 1400, 'data': None},
            'timeout': None,
        }[case]
        bot, frames = wire_peer(tag, reply)
        if case == 'timeout' and tag == 'onebotv11':
            async def lose_ack(seq, timeout):
                raise TimeoutError('fixture lost acknowledgement')
            patcher = patch.object(bot.adapter._result_store, 'fetch', lose_ack)
            patcher.start()
            self.addCleanup(patcher.stop)
        with TemporaryDirectory() as dir_name:
            ledger = DeliveryLedger(Path(dir_name) / 'state.db')
            self.addCleanup(ledger.close)
            land_run(ledger, run_id='sticker')
            ctx = outbound.DeliveryContext(ledger, 'sticker', 'primary:0')
            payload = dict(bot=bot, target=Target('54321', private=private), text='表情=fixture',
                           adapter_name=tag, sticker_library=SimpleNamespace(read=lambda _: (PNG, 'image/png')),
                           delivery=ctx)
            expected_ok, expected_ids, expected_state = {
                'id': (True, ['321'], 'sent'), 'no_id': (True, [], 'sent'),
                'rejected': (False, [], 'failed'), 'timeout': (False, [], 'unknown'),
            }[case]
            with patch.object(outbound, 'sticker_feature_enabled', return_value=True):
                for _ in range(2):
                    result = await outbound.send_text_with_media(**payload)
                    self.assertEqual((result.ok, result.msg_ids), (expected_ok, expected_ids))
                    if expected_ok:
                        self.assertEqual(result.history_content(payload['text']), '[表情包]')
            component = ledger.get_component(run_id='sticker', component_id='primary:0')
            self.assertEqual((component['state'], component['attempt_count'], component['msg_ids']),
                             (expected_state, 1, expected_ids))
            ledger.close()
        if case == 'timeout' and tag == 'onebotv11':
            patcher.stop()
        self.assertEqual(len(frames), 1)
        scope = 'private' if private else 'group'
        self.assertEqual(frames[0]['action'], f'send_{scope}_' + ('msg' if tag == 'onebotv11' else 'message'))
        args = frames[0]['params']
        self.assertEqual(args['user_id' if private else 'group_id'], 54321)
        data = args['message'][0]['data']
        self.assertEqual(data['sub_type'], 1 if tag == 'onebotv11' else 'sticker')
        if tag == 'milky':
            self.assertIsNone(data.get('summary'))
        self.assertEqual(base64.b64decode(data['file' if tag == 'onebotv11' else 'uri'].removeprefix('base64://')), PNG)

    async def test_sticker_receipts_and_one_attempt(self):
        for tag in ('onebotv11', 'milky'):
            with self.subTest(protocol=tag, capability='sticker'):
                self.assertTrue(platform_compat.capabilities(tag).sticker_library)
            for private in (False, True):
                cases = ('id', 'rejected', 'timeout') if tag == 'milky' else ('id', 'no_id', 'rejected', 'timeout')
                for case in cases:
                    with self.subTest(protocol=tag, private=private, case=case):
                        await self.sticker(tag, private, case)

    async def test_reaction_checks_outer_and_inner_results(self):
        cases = (
            ('success', accepted({'result': 0, 'errMsg': ''}), True),
            ('success_missing_data', accepted(), True),
            ('outer_failed', {'status': 'failed', 'retcode': 1400, 'data': None}, False),
            ('inner_result', accepted({'result': 65011}), False),
            ('inner_message', accepted({'result': '0', 'errMsg': 'not applied'}), False),
        )
        for tag in ('onebotv11', 'milky'):
            native_cases = cases if tag == 'onebotv11' else (
                ('success', accepted(), True), cases[2],
            )
            for case, reply, expected in native_cases:
                with self.subTest(protocol=tag, case=case):
                    bot, frames = wire_peer(tag, reply)
                    self.assertIs(await _emoji_like_quiet(bot, 321, 14, group_id='54321'), expected)
                    self.assertEqual(frames, ([{'action': 'set_msg_emoji_like',
                                                'params': {'message_id': 321, 'emoji_id': 14}}]
                                              if tag == 'onebotv11' else
                                              [{'action': 'send_group_message_reaction', 'params': {
                                                  'group_id': 54321, 'message_seq': 321, 'reaction': '14',
                                                  'reaction_type': 'face', 'is_add': True}}]))
            bot, frames = wire_peer(tag, accepted())
            self.assertFalse(await _emoji_like_quiet(bot, 321, 14))
            self.assertEqual(frames, [])

    async def test_local_file_upload_keeps_platform_arguments(self):
        from nonebot_plugin_harness_acp.core import media_whitelist
        with TemporaryDirectory() as dir_name:
            path = Path(dir_name) / 'sample.zip'
            path.write_bytes(b'fixture')
            for tag in ('onebotv11', 'milky'):
                for private in (False, True):
                    with self.subTest(protocol=tag, private=private):
                        bot, frames = wire_peer(tag, accepted({'file_id': 'file-ref'}))
                        with patch.object(media_whitelist, 'validate_local_file', return_value=path):
                            count = await outbound.send_local_files(bot=bot, target=Target('54321', private=private),
                                                                   file_paths=[str(path)], adapter_name=tag)
                        self.assertEqual(count, 1)
                        args = {'user_id' if private else 'group_id': 54321}
                        args.update({'file': str(path), 'name': 'sample.zip'} if tag == 'onebotv11' else
                                    {'file_uri': path.as_uri(), 'file_name': 'sample.zip'})
                        scope = 'private' if private else 'group'
                        self.assertEqual(frames, [{'action': f'upload_{scope}_file', 'params': args}])

    async def test_outbound_rejects_transport_mismatch_before_sending(self):
        for tag, other in (('onebotv11', 'milky'), ('milky', 'onebotv11')):
            with self.subTest(connected=tag, requested=other):
                bot, frames = wire_peer(tag, accepted({'message_id': 321, 'message_seq': 321, 'time': 123}))
                payload = dict(bot=bot, target=Target('54321'), text='表情=fixture', adapter_name=other,
                               sticker_library=SimpleNamespace(read=lambda _: (PNG, 'image/png')))
                with patch.object(outbound, 'sticker_feature_enabled', return_value=True):
                    self.assertFalse((await outbound.send_text_with_media(**payload)).ok)
                self.assertEqual(frames, [])

    async def test_long_group_reply_forward_or_safe_truncation(self):
        for tag in ('onebotv11', 'milky'):
            for fail in (False, True) if tag == 'onebotv11' else (False,):
                with self.subTest(protocol=tag, failed_forward=fail):
                    bot, frames = wire_peer(tag, accepted({'message_seq': 321, 'time': 123}))
                    sent = []

                    async def send(msg, **kwargs):
                        sent.append(msg)
                        if fail:
                            raise TimeoutError('fixture uncertain forward')
                        return ['321']

                    with patch.object(outbound, '_send_unimsg', send), patch.object(
                        outbound, 'get_bot_nickname', return_value='Fixture bot'
                    ), patch.object(outbound, 'load_misc_config', return_value=SimpleNamespace(max_length=20)), patch.object(
                        outbound, 'load_chat_config', return_value=SimpleNamespace(long_reply_forward=True)
                    ):
                        result = await outbound.send_text_with_media(
                            bot=bot, target=Target('54321'), text='@12345 ' + 'sample ' * 20,
                            media_urls=['https://fixture.invalid/img.png'], reply_qq_message_id='77',
                            reply_at_user_id='99999', adapter_name=tag,
                        )
                    self.assertEqual(len(sent), 1, 'an uncertain forward must not trigger a second send')
                    self.assertIs(result.ok, not fail)
                    if tag == 'onebotv11':
                        self.assertEqual(sent[0][0].type, 'reference')
                        self.assertEqual([s.type for s in sent[0][0].children[0].content][:2], ['reply', 'at'])
                        self.assertEqual(sent[0][0].children[-1].content[-1].type, 'image')
                    else:
                        self.assertEqual([s.type for s in sent[0]][:2], ['reply', 'at'])
                        self.assertEqual(sent[0][-1].type, 'image')
                        self.assertNotIn('reference', [s.type for s in sent[0]])
                    self.assertEqual(frames, [])

    async def test_long_group_reply_uses_real_exporter_on_pinned_route(self):
        for tag in ('onebotv11', 'milky'):
            with self.subTest(protocol=tag):
                receipt = {'message_id': 321} if tag == 'onebotv11' else {'message_seq': 321, 'time': 123}
                bot, frames = wire_peer(tag, accepted(receipt))
                with patch.object(outbound, 'get_bot_nickname', return_value='Fixture bot'), patch.object(
                    outbound, 'load_misc_config', return_value=SimpleNamespace(max_length=24)
                ), patch.object(outbound, 'load_chat_config', return_value=SimpleNamespace(long_reply_forward=True)):
                    result = await outbound.send_text_with_media(
                        bot=bot, target=Target('54321'), text='@12345 ' + 'sample ' * 20,
                        media_urls=['https://fixture.invalid/img.png'], reply_qq_message_id='77',
                        reply_at_user_id='99999', adapter_name=tag,
                    )
                self.assertTrue(result.ok)
                self.assertEqual(result.msg_ids, ['321'])
                self.assertEqual(len(frames), 1)
                frame, = frames
                self.assertEqual(frame['params']['group_id'], 54321)
                if tag == 'onebotv11':
                    self.assertEqual(frame['action'], 'send_group_forward_msg')
                    nodes = frame['params']['messages']
                    self.assertEqual([s['type'] for s in nodes[0]['data']['content']][:4],
                                     ['reply', 'at', 'text', 'at'])
                    self.assertEqual(nodes[-1]['data']['content'][-1]['type'], 'image')
                else:
                    self.assertEqual(frame['action'], 'send_group_message')
                    segments = frame['params']['message']
                    self.assertEqual([s['type'] for s in segments[:4]], ['reply', 'mention', 'text', 'mention'])
                    self.assertEqual(segments[-1]['type'], 'image')
                    self.assertNotIn('forward', [s['type'] for s in segments])
