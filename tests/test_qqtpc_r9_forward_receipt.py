"""Offline controls for the committed forward and direct-media presentation."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from tests import test_milky_file_transfer as transfer
from tests import test_qqtpc_inbound_media as native

from nonebot_plugin_harness_acp.core import prompt_builder
from scripts import _prompt_probe as prompt_probe
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.core.file_config import FileConfig
from nonebot_plugin_harness_acp.core.message_buffer import iter_message_media
from nonebot_plugin_harness_acp.handlers import message, message_media as media

seg = native._seg
GROUP = 1000000121
DIRECT_IMAGE = 'https://media.example.invalid/direct.png'
DIRECT_STICKER = 'https://media.example.invalid/sticker.png'
QUOTE_IMAGE = 'https://media.example.invalid/quote.png'
QUOTE_STICKER = 'https://media.example.invalid/quote-sticker.png'
DIRECT_VIDEO = 'https://media.example.invalid/direct.mp4'


class InlineMention(IsolatedAsyncioTestCase):
    async def test_milky_inline_native_mention_all_keeps_its_position(self):
        bot, uni = native._native_message('milky', [seg('forward', messages=[{
            'user_id': native.PEER, 'name': 'Inline', 'segments': [
                seg('text', text='before '), seg('mention_all'),
                seg('image', resource_id='img', temp_url=native.IMAGE_URL, sub_type='normal'),
                seg('text', text=' after'),
            ],
        }])])
        with patch.object(bot.adapter, 'request', new_callable=AsyncMock) as request:
            block, images, entries = await media._extract_forward_full(uni, bot, adapter_name='milky', number_base=3)
        self.assertIn('Inline: before @all[转发图#3] after', block)
        self.assertEqual((images, entries), ([native.IMAGE_URL], []))
        request.assert_not_awaited()


class ForwardReceipt(IsolatedAsyncioTestCase):
    setUp = transfer.MilkyFileTransferTests.setUp
    ingest = transfer.MilkyFileTransferTests.ingest

    def event(self, *parts):
        ev = transfer.group_event(*parts, seg('forward', forward_id=native.FORWARD_ID), group=GROUP)
        ev.to_me = True
        self.enterContext(patch.object(media, '_forward_full_cache', {}))
        return ev

    def node(self, *parts):
        return dict(sender_name='Fixture', avatar_url='', time=1700000000, segments=list(parts))

    def forward_parts(self):
        return (seg('image', resource_id='forward-image', temp_url=native.IMAGE_URL),
                seg('video', resource_id='forward-video', temp_url=native.VIDEO_URL))

    async def test_growth_cannot_insert_uncommitted_direct_media_or_shift_forward(self):
        event = self.event(transfer.milky_file('one'), seg('video', resource_id='direct', temp_url=DIRECT_VIDEO))
        self.api.return_value = {'messages': [self.node(seg('text', text='forwarded'), *self.forward_parts())]}
        self.api.side_effect = None
        quote = media._RepliedMedia(text='Quoted', image_urls=[QUOTE_IMAGE], sticker_urls=[QUOTE_STICKER])
        with (patch.object(media, 'load_file_config', return_value=FileConfig(max_files_per_message=2)),
              patch('nonebot_plugin_harness_acp.handlers.message_perception._extract_replied_media', return_value=quote),
              patch('nonebot_plugin_harness_acp.handlers.message_perception._extract_image_urls', return_value=[DIRECT_IMAGE]),
              patch('nonebot_plugin_harness_acp.handlers.message_perception._extract_sticker_urls', return_value=[DIRECT_STICKER])):
            await self.ingest(event, trigger=False)
        media._forward_full_cache.clear()
        self.api.side_effect = AssertionError('a committed forward must not be read again')
        with (patch.object(media, 'load_file_config', return_value=FileConfig(max_files_per_message=3)),
              patch.object(media, 'load_chat_config', return_value=parse_chat_config({'forward_extract_max_chars': 1})),
              patch.object(message, '_extract_replied_media', return_value=media._RepliedMedia(text='Quoted'))):
            await self.ingest(event, perceive=False)
        row, = self.store.get_recent('milky', str(GROUP), 10)
        payload = self.dispatch.call_args.kwargs
        fragment, = payload['fragments']
        self.assertEqual(iter_message_media(fragment), iter_message_media(row))
        stored_files = self.store.get_message_files([row.id])[row.id]
        self.assertEqual([entry['url'] for entry in fragment.file_entries], [entry['url'] for entry in stored_files])
        self.assertEqual(fragment.file_entries[0]['qq_message_id'], stored_files[0]['qq_message_id'])
        self.assertIn('(引用图#2) (引用表情#3)', payload['msg_text'])
        self.assertIn('forwarded[转发图#4][视频]', payload['msg_text'])
        self.assertNotIn('#f2', prompt_builder.render_current_rows([fragment], is_private=False))
        self.api.assert_awaited_once()

    async def test_hidden_node_media_does_not_reach_sqlite_or_prompt(self):
        event = self.event()
        self.api.side_effect = None
        self.api.return_value = {'messages': [
            self.node(seg('text', text='visible'), *self.forward_parts()),
            self.node(seg('text', text='hidden caption'),
                      seg('image', resource_id='hidden-img', temp_url=DIRECT_IMAGE),
                      seg('video', resource_id='hidden-vid', temp_url=DIRECT_VIDEO)),
        ]}
        with patch.object(media, 'load_chat_config', return_value=parse_chat_config({'forward_extract_max_chars': 30})):
            await self.ingest(event)
        row, = self.store.get_recent('milky', str(GROUP), 10)
        payload = self.dispatch.call_args.kwargs
        fragment, = payload['fragments']
        self.assertEqual(row.forward_image_urls, [native.IMAGE_URL])
        self.assertEqual(fragment.forward_image_urls, row.forward_image_urls)
        self.assertEqual([i['url'] for i in fragment.file_entries], [native.VIDEO_URL])
        self.assertEqual([i['url'] for i in self.store.get_message_files([row.id])[row.id]], [native.VIDEO_URL])
        self.assertIn(f'visible[转发图#0][视频 m:{row.id}#f0]', payload['msg_text'])
        self.assertIn('字符上限截断', payload['msg_text'])
        self.assertNotIn('#f1', payload['msg_text'])

    async def test_direct_video_placeholders_reuse_the_committed_classification(self):
        event = self.event(seg('video', resource_id='direct-video', temp_url=DIRECT_VIDEO))
        self.api.side_effect = None
        self.api.return_value = {'messages': [self.node(seg('text', text='forwarded'))]}
        await self.ingest(event, trigger=False)
        row, = self.store.get_recent('milky', str(GROUP), 10)
        with patch.object(media, '_video_file_entry', return_value=None):
            await self.ingest(event, perceive=False)
        body = self.dispatch.call_args.kwargs['msg_text']
        self.assertIn(f'[视频 m:{row.id}#f0]', body)
        self.assertNotIn('[视频]', body)

    async def test_no_receipt_keeps_direct_and_forward_labels_display_only(self):
        event = self.event(transfer.milky_file('direct-file'),
                           seg('image', resource_id='direct-image', temp_url=DIRECT_IMAGE, sub_type='normal'))
        self.api.side_effect = None
        self.api.return_value = {'messages': [self.node(seg('text', text='forwarded'), *self.forward_parts())]}
        with patch.object(message, '_extract_replied_media', return_value=media._RepliedMedia(image_urls=[QUOTE_IMAGE])):
            await self.ingest(event, perceive=False)
        payload = self.dispatch.call_args.kwargs
        fragment, = payload['fragments']
        self.assertIsNone(fragment.id)
        self.assertIn('(引用图)', payload['msg_text'])
        self.assertIn('[文件:fixture-archive.zip]', payload['msg_text'])
        self.assertIn('forwarded[图片][视频]', payload['msg_text'])
        self.assertNotIn('#', payload['msg_text'])
        self.assertEqual(fragment.file_entries, [])
        self.assertEqual(iter_message_media(fragment), [])
        self.assertEqual(payload['image_urls'], [DIRECT_IMAGE, QUOTE_IMAGE])
        self.assertNotIn('#', prompt_probe.render_current_rows([fragment], is_private=False))
        self.assertEqual(self.store.get_recent('milky', str(GROUP), 10), [])

    async def test_wrong_native_route_has_no_forward_media_even_without_receipt(self):
        event = self.event()
        with patch.object(media.platform_compat, 'native_route_matches', return_value=False):
            await self.ingest(event, perceive=False)
        payload = self.dispatch.call_args.kwargs
        fragment, = payload['fragments']
        self.assertIn('status="fetch_failed"', payload['msg_text'])
        self.assertEqual((iter_message_media(fragment), fragment.file_entries), ([], []))
        self.api.assert_not_awaited()
