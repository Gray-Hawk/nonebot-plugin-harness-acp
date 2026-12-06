"""Independent controls around committed forward ownership and debounce routing."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from tests import test_milky_file_transfer as transfer
from tests.test_qqtpc_inbound_media import FORWARD_ID, VIDEO_URL, _seg
from nonebot_plugin_harness_acp.handlers import message_media, message_perception


class SnapshotControls(IsolatedAsyncioTestCase):
    setUp = transfer.MilkyFileTransferTests.setUp
    ingest = transfer.MilkyFileTransferTests.ingest

    def forward(self, caption, url):
        return {'messages': [{'sender_name': 'Fixture', 'avatar_url': '', 'time': 1700000000,
                              'segments': [_seg('text', text=caption), _seg('video', resource_id='video', temp_url=url)]}]}

    async def test_committed_binding_survives_transport_cache_eviction(self):
        self.enterContext(patch.object(message_media, '_forward_full_cache', {}))
        group = 1000000121
        event = transfer.group_event(_seg('forward', forward_id=FORWARD_ID), seq=714, group=group)
        event.to_me = True
        self.api.side_effect = [self.forward('first clip', VIDEO_URL),
                                self.forward('wrong clip', 'https://media.example.invalid/changed.mp4')]
        await self.ingest(event, trigger=False)
        message_media._forward_full_cache.clear()
        await self.ingest(event, perceive=False)
        self.assertEqual(self.api.await_count, 1)
        payload = self.dispatch.call_args.kwargs
        row, = self.store.get_recent('milky', str(group), 10)
        cached, = self.store.get_message_files([row.id])[row.id]
        entry, = payload['fragments'][0].file_entries
        self.assertEqual((entry['url'], cached['url'], cached['kind']), (VIDEO_URL, VIDEO_URL, 'forward_video'))
        self.assertIn(f'first clip[视频 m:{row.id}#f0]', payload['msg_text'])

    async def test_without_receipt_forward_is_display_only_even_when_read_succeeds(self):
        self.enterContext(patch.object(message_media, '_forward_full_cache', {}))
        group = 1000000121
        event = transfer.group_event(_seg('forward', forward_id=FORWARD_ID), seq=714, group=group)
        event.to_me = True
        self.api.side_effect = [self.forward('display clip', VIDEO_URL)]
        await self.ingest(event, perceive=False)
        payload = self.dispatch.call_args.kwargs
        self.assertIn('display clip[视频]', payload['msg_text'])
        self.assertNotIn('#f', payload['msg_text'])
        self.assertEqual(payload['fragments'][0].file_entries, [])
        self.assertEqual(self.store.get_recent('milky', str(group), 10), [])

    async def test_same_transport_quote_is_retained_when_fragments_join(self):
        common = dict(adapter_name='milky', is_direct=True, addressed_to_bot=True, ephemeral=False, now_ms=1)
        old = dict(common, replied_msg_id=None, msg_text='first')
        new = dict(common, replied_msg_id=412, msg_text='second')
        message_perception._merge_fragment_payload(old, new)
        self.assertEqual((old['replied_msg_id'], old['msg_text']), (412, 'first\nsecond'))
