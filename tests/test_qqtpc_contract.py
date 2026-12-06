"""Independent synthetic contract regressions; real adapters, all I/O stubbed."""
import asyncio
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from tests import _bootstrap
from tests import test_milky_file_transfer as transfer
from tests import test_qqtpc_files as files
from tests import test_qqtpc_inbound_media as native
from tests.test_qqtpc_inbound_media import (
    _native_forward, _native_message, _seg, FORWARD_ID, PEER, VIDEO_URL,
)
from nonebot.adapters.milky.model.message import IncomingMessage
from nonebot.adapters.onebot.v11 import GroupMessageEvent, MessageSegment
from nonebot_plugin_harness_acp import mcp
from nonebot_plugin_harness_acp.core.active_session import AnchorRecord, Participant
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.core import outbound
from nonebot_plugin_harness_acp.handlers import message, message_turns


class FileContract(files.FileFixture):
    async def test_video_reference_cannot_recover_an_ordinary_file(self):
        bot, _ = _native_message('onebotv11', [_seg('text', text='setup')])
        video = _seg('video', file='native-video', url=files.EXPIRED)
        # A regular uploaded file named video.mp4 is not the adjacent Video segment.
        ordinary = _seg('file', file_id='ordinary-file', file_name='video.mp4', url=files.FRESH)
        source_event = GroupMessageEvent.model_validate({
            'post_type': 'message', 'message_type': 'group', 'sub_type': 'normal',
            'self_id': transfer.SELF, 'user_id': PEER, 'group_id': files.GROUP,
            'time': 1700000000, 'message_id': files.MSG, 'message': [ordinary, video],
            'original_message': [ordinary, video], 'raw_message': '', 'sender': {'user_id': PEER}, 'font': 0,
        })
        from nonebot.matcher import current_bot, current_event
        from nonebot_plugin_harness_acp.core.message_buffer import MessageBuffer
        from nonebot_plugin_harness_acp.handlers import message_perception
        from unittest.mock import Mock
        self.enterContext(patch.object(mcp, 'message_buffer', MessageBuffer(store=self.store, fetcher=Mock())))
        self.enterContext(patch.object(mcp, 'message_store', self.store))
        self.enterContext(patch.object(mcp, 'bot_registry', Mock()))
        self.enterContext(patch.object(message_perception, '_event_db_id_cache', {}))
        bot_token, event_token = current_bot.set(bot), current_event.set(source_event)
        try:
            await message_perception.handle_perception(bot, source_event)
        finally:
            current_event.reset(event_token)
            current_bot.reset(bot_token)
        row, = self.store.get_recent('onebotv11', str(files.GROUP), 10)
        rows = self.store.get_message_files([row.id])[row.id]
        self.assertEqual([(r['idx'], r['file_id'], r['name']) for r in rows],
                         [(0, 'ordinary-file', 'video.mp4'), (1, 'native-video', 'video.mp4')])
        self.stub('onebotv11', {
            ('get_group_file_url', (('file_id', 'native-video'), ('group_id', files.GROUP))): {},
            ('get_msg', (('message_id', files.MSG),)): {
                'message_id': files.MSG, 'message_type': 'group', 'group_id': files.GROUP,
                'message': [ordinary, video],
            },
        })
        inp = files.GetMessageFilesInput(refs=[{'message_id': row.id, 'idx': 1}])
        response = await files.get_message_files_impl(inp, store=self.store, cache=self.cache,
            downloader=self.downloader, bot_resolver=lambda *_: self.bots['onebotv11'], scope=files.SCOPE)
        got, = response.results
        reopened = files.MessageStore(self.store._db_path)
        self.addCleanup(reopened.close)
        actual = reopened.get_message_files([row.id])[row.id][1]
        print('source:', row.content, 'available:', got.available, 'rewritten file id:', actual['file_id'],
              'downloaded ordinary bytes:', got.local_path is not None and Path(got.local_path).read_bytes() == files.DATA,
              flush=True)
        self.assertEqual((got.available, actual['file_id']), (False, 'native-video'))


class ForwardContract(unittest.IsolatedAsyncioTestCase):
    setUp = native.ForwardTests.setUp
    wire = native.ForwardTests.wire
    extract = native.ForwardTests.extract

    async def test_mismatched_live_bot_cannot_use_cached_reference(self):
        origin, uni = _native_forward('onebotv11')
        calls = self.wire(origin, 'onebotv11', 'origin-only')
        other, _ = _native_forward('milky')  # same numeric self_id, different transport
        self.assertEqual(origin.self_id, other.self_id)
        request = self.enterContext(patch.object(other.adapter, 'request', new_callable=AsyncMock))
        options = {'number_base': 3, 'cap': 1, 'file_message_id': 41}
        cold = await self.extract('onebotv11', other, uni, **options)
        self.assertIn('fetch_failed', cold[0])
        warm = await self.extract('onebotv11', origin, uni, **options)
        got = await self.extract('onebotv11', other, uni, **options)
        self.assertEqual(len(calls), 1)
        request.assert_not_awaited()
        print('cold rejected:', cold[0], 'warm mismatched equals origin:', got == warm, flush=True)
        self.assertEqual(got, cold)

    async def test_equivalent_native_forward_mentions_stay_in_original_position(self):
        for adapter in ('onebotv11', 'milky'):
            with self.subTest(adapter=adapter):
                bot, uni = _native_forward(adapter)
                mention = _seg('at', qq=str(PEER)) if adapter == 'onebotv11' else _seg('mention', user_id=PEER)
                segs = [_seg('text', text='before '), mention, _seg('text', text=' after')]
                node = ({'sender': {'nickname': 'Author'}, 'content': segs} if adapter == 'onebotv11'
                        else {'sender_name': 'Author', 'avatar_url': '', 'time': 1700000000, 'segments': segs})
                self.wire(bot, adapter, None, messages=[node])
                block, _, _ = await self.extract(adapter, bot, uni)
                print(adapter, repr(block), flush=True)
                self.assertIn(f'before @{PEER} after', block)


class IngressContract(unittest.IsolatedAsyncioTestCase):
    setUp = transfer.MilkyFileTransferTests.setUp
    ingest = transfer.MilkyFileTransferTests.ingest

    async def test_quote_from_later_other_transport_cannot_attach_to_first_transport_anchor(self):
        group = 1000000121
        peer, sequence = transfer.PEER, 412
        onebot, _ = _native_message('onebotv11', [_seg('text', text='setup')])

        def ob(mid, text):
            return GroupMessageEvent.model_validate({
                'post_type': 'message', 'message_type': 'group', 'sub_type': 'normal',
                'self_id': transfer.SELF, 'user_id': peer, 'group_id': group, 'time': 1700000000,
                'message_id': mid, 'message': [MessageSegment.text(text)], 'original_message': text,
                'raw_message': text, 'sender': {'user_id': peer}, 'font': 0, 'to_me': True,
            })

        await self.ingest(ob(sequence, 'OneBot anchor'), bot=onebot, trigger=False)
        row, = self.store.get_recent('onebotv11', str(group), 10)
        session = mcp.active_sessions.trigger('onebotv11', str(group), str(peer), now_ms=message._now_ms())
        session.anchor_guest = AnchorRecord([Participant(str(peer), 'Peer', 1)], 'OneBot anchor', 1,
                                           m_id=row.id, platform_message_id=str(sequence))
        native_milky = transfer.group_event(_seg('text', text='Milky reply'), seq=714, group=group)
        native_milky.to_me = True
        native_milky.reply = IncomingMessage.model_validate({
            'message_scene': 'group', 'peer_id': group, 'sender_id': peer, 'message_seq': sequence,
            'time': 1700000000, 'segments': [_seg('text', text='Different Milky message')],
        })
        self.assertIsNone(message_turns._quote_anchor_starter('milky', str(group), sequence))
        cfg = parse_chat_config({'reply_debounce_sec': .3})
        with patch.object(message, 'load_chat_config', return_value=cfg), patch.object(message, '_debounce_states', {}):
            self.assertGreater(cfg.reply_debounce_sec, 0)
            first = asyncio.create_task(self.ingest(ob(713, 'OneBot trigger'), bot=onebot))
            try:
                for _ in range(50):
                    if message._debounce_states:
                        break
                    await asyncio.sleep(.002)
                self.assertEqual(len(message._debounce_states), 1)
                await self.ingest(native_milky)
            finally:
                await first
        self.dispatch.assert_awaited_once()
        payload = self.dispatch.call_args.kwargs
        self.assertEqual([f.adapter for f in payload['fragments']], ['onebotv11', 'milky'])
        picked = message_turns._quote_anchor_starter(payload['adapter_name'], payload['group_id'], payload['replied_msg_id'])
        print('trigger transport:', payload['adapter_name'], 'adopted quote:', payload['replied_msg_id'],
              'inferred commissioner:', picked, flush=True)
        self.assertIsNone(picked)

    async def test_second_forward_read_cannot_rebind_committed_video_reference(self):
        group = 1000000121
        event = transfer.group_event(_seg('forward', forward_id=FORWARD_ID), seq=714, group=group)
        event.to_me = True
        clips = iter([('v-first', 'first clip', VIDEO_URL),
                      ('v-next', 'different clip', 'https://media.example.invalid/other.mp4')])

        async def call(action, params):
            self.assertEqual(action, 'get_forwarded_messages')
            file_id, caption, url = next(clips)
            return {'messages': [{'sender_name': 'Author', 'avatar_url': '', 'time': 1700000000,
                                  'segments': [_seg('text', text=caption), _seg('video', resource_id=file_id, temp_url=url)]}]}

        self.api.side_effect = call
        await self.ingest(event)
        row, = self.store.get_recent('milky', str(group), 10)
        attachment, = self.store.get_message_files([row.id])[row.id]
        self.dispatch.assert_awaited_once()
        payload = self.dispatch.call_args.kwargs
        current, = payload['fragments']
        self.assertIn(f'm:{row.id}#f0', payload['msg_text'])
        print('native forward reads:', self.api.await_count, 'stored URL:', attachment['url'],
              'current labelled URL:', current.file_entries[0]['url'], 'current text:', repr(payload['msg_text']), flush=True)
        self.assertEqual((self.api.await_count, current.file_entries[0]['url']), (1, attachment['url']))
