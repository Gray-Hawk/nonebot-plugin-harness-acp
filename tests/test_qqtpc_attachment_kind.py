"""Persistence and expiry controls for distinct attachment kinds (offline)."""
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import call

from tests import test_qqtpc_files as files

from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.handlers.message_media import _collect_file_placeholders


class AttachmentKindTests(files.FileFixture):
    def record(self, *entries, adapter='onebotv11'):
        return self.store.append(BufferedMessage(
            ts=1700000000, adapter=adapter, group_id=str(files.GROUP), user_id=str(files.PEER),
            nickname='fixture', content='attachments', origin=MessageOrigin.human(),
            qq_message_id=str(files.MSG), file_entries=[{
                'file_id': files.FILE_ID, 'name': 'video.mp4', 'url': files.EXPIRED,
                'qq_message_id': str(files.MSG), **entry,
            } for entry in entries],
        ))

    def rows(self, mid):
        with closing(files.MessageStore(self.store._db_path)) as reader:
            return reader.get_message_files([mid])[mid]

    def reopen(self, *, legacy=False):
        path = self.store._db_path
        self.store.close()
        if legacy:
            with closing(sqlite3.connect(path)) as conn:
                conn.execute('ALTER TABLE message_files DROP COLUMN kind')
        self.store = files.MessageStore(path)
        self.addCleanup(self.store.close)

    async def fetch(self, mid, idx=0, *, route='onebotv11'):
        result = await files.get_message_files_impl(
            files.GetMessageFilesInput(refs=[files.FileRef(message_id=mid, idx=idx)]),
            store=self.store, cache=self.cache, downloader=self.downloader,
            bot_resolver=lambda *_: self.bots[route], milky_bot_resolver=lambda _: self.bots['milky'],
            scope=files.SCOPE,
        )
        return result.results[0]

    def stub_message(self, *segments, file_url=None, **envelope):
        self.stub('onebotv11', {
            ('get_group_file_url', (('file_id', files.FILE_ID), ('group_id', files.GROUP))):
                {'url': file_url},
            ('get_msg', (('message_id', files.MSG),)): {
                'message_id': files.MSG, 'message_type': 'group', 'group_id': files.GROUP,
                'message': list(segments), **envelope,
            },
        })

    async def test_video_uses_exact_native_video_id_not_the_file_rpc_or_position(self):
        mid = self.record({'kind': 'video'})
        self.stub_message(
            {'type': 'file', 'data': {'file_id': files.FILE_ID, 'name': 'video.mp4', 'url': files.EXPIRED}},
            {'type': 'video', 'data': {'file': 'different-video', 'name': 'video.mp4', 'url': files.EXPIRED}},
            {'type': 'video', 'data': {'file': files.FILE_ID, 'url': files.FRESH}},
            file_url=files.EXPIRED,
        )
        result = await self.fetch(mid)
        self.assertTrue(result.available, result.error)
        self.assertEqual(Path(result.local_path).read_bytes(), files.DATA)
        self.assertEqual(self.apis['onebotv11'].await_args_list, [call('get_msg', {'message_id': files.MSG})])
        self.assertEqual(self.http, [files.EXPIRED, files.FRESH])
        row, = self.rows(mid)
        self.assertEqual((row['kind'], row['file_id'], row['url'], row['status']),
                         ('video', files.FILE_ID, files.FRESH, 'cached'))

    async def test_video_requires_one_exact_id_from_the_pinned_message(self):
        exact = {'type': 'video', 'data': {'file': files.FILE_ID, 'url': files.FRESH}}
        cases = [
            ('different-video-id', [
                {'type': 'video', 'data': {'file': 'other', 'name': 'video.mp4', 'url': files.FRESH}},
                {'type': 'file', 'data': {'file_id': files.FILE_ID, 'url': files.FRESH}},
            ], {}),
            ('duplicate-id', [exact, exact], {}),
            ('unverified-message', [exact], {'message_id': None}),
            ('different-message', [exact], {'message_id': files.MSG + 1}),
            ('different-scene', [exact], {'message_type': 'private'}),
            ('different-group', [exact], {'group_id': files.GROUP + 1}),
            ('different-sender', [exact], {'sender': {'user_id': files.PEER + 1}}),
        ]
        for label, segments, envelope in cases:
            with self.subTest(label=label):
                mid = self.record({'kind': 'video'})
                self.http.clear()
                self.stub_message(*segments, file_url=files.FRESH, **envelope)
                result = await self.fetch(mid)
                self.assertEqual((result.available, result.reason, result.local_path),
                                 (False, 'download_failed', None))
                self.assertEqual(self.apis['onebotv11'].await_args_list,
                                 [call('get_msg', {'message_id': files.MSG})])
                self.assertEqual(self.http, [files.EXPIRED])
                row, = self.rows(mid)
                self.assertEqual((row['kind'], row['file_id'], row['url'], row['qq_message_id'], row['sha256']),
                                 ('video', files.FILE_ID, files.EXPIRED, str(files.MSG), None))

    async def test_failed_exact_video_download_does_not_publish_the_url(self):
        mid = self.record({'kind': 'video', 'size': len(files.DATA) + 1})
        self.stub_message({'type': 'video', 'data': {'file': files.FILE_ID, 'url': files.FRESH}})
        result = await self.fetch(mid)
        self.assertFalse(result.available)
        self.assertIn('size mismatch', result.error)
        self.assertEqual(self.http, [files.EXPIRED, files.FRESH])
        row, = self.rows(mid)
        self.assertEqual((row['file_id'], row['url'], row['local_path'], row['status']),
                         (files.FILE_ID, files.EXPIRED, None, 'failed'))

    async def test_video_with_missing_id_or_wrong_transport_stays_pinned(self):
        # Both bots intentionally have the same numeric self_id.
        for route, file_id in [('onebotv11', None), ('milky', files.FILE_ID)]:
            with self.subTest(route=route, file_id=file_id):
                mid = self.record({'kind': 'video', 'file_id': file_id})
                self.http.clear()
                result = await self.fetch(mid, route=route)
                self.assertEqual((result.available, result.reason), (False, 'download_failed'))
                self.apis['onebotv11'].assert_not_awaited()
                self.apis['milky'].assert_not_awaited()
                self.assertEqual(self.http, [files.EXPIRED])
                row, = self.rows(mid)
                self.assertEqual((row['file_id'], row['url']), (file_id, files.EXPIRED))

    async def test_forwarded_video_does_not_use_outer_message_or_native_file_rpc(self):
        mid = self.record({'kind': 'video', 'source': 'forward'})
        self.reopen()
        self.stub_message({'type': 'video', 'data': {'file': files.FILE_ID, 'url': files.FRESH}},
                          file_url=files.FRESH)
        result = await self.fetch(mid)
        self.assertEqual((result.available, result.reason), (False, 'download_failed'))
        self.apis['onebotv11'].assert_not_awaited()
        self.assertEqual(self.http, [files.EXPIRED])
        row, = self.rows(mid)
        self.assertEqual((row['kind'], row['file_id'], row['url'], row['qq_message_id']),
                         ('forward_video', files.FILE_ID, files.EXPIRED, str(files.MSG)))

    async def test_migration_reopens_legacy_rows_without_inventing_kind(self):
        ambiguous = self.record({'kind': 'video'}, {'kind': 'file'})
        cache_mid = self.record({'kind': 'video'})
        cached_path = self.store._db_path.parent / 'old-cache'
        cached_path.write_bytes(files.DATA)
        self.store.update_file_download(cache_mid, 0, sha256='old-sha', local_path=str(cached_path),
                                        actual_size=len(files.DATA))
        self.reopen(legacy=True)
        self.reopen()  # The additive migration is idempotent.
        self.stub_message(
            {'type': 'file', 'data': {'file_id': 'wrong-by-position', 'name': 'video.mp4', 'url': files.FRESH}},
            {'type': 'file', 'data': {'file_id': 'wrong-by-name', 'name': 'video.mp4', 'url': files.FRESH}},
            file_url=files.FRESH,
        )
        for idx in range(2):
            with self.subTest(idx=idx):
                result = await self.fetch(ambiguous, idx)
                self.assertEqual((result.available, result.reason, result.local_path),
                                 (False, 'download_failed', None))
        cached = await self.fetch(cache_mid)
        self.assertEqual((cached.available, cached.sha256, Path(cached.local_path).read_bytes()),
                         (True, 'old-sha', files.DATA))
        self.apis['onebotv11'].assert_not_awaited()
        self.assertEqual(self.http, [files.EXPIRED, files.EXPIRED])
        self.assertEqual([(r['kind'], r['file_id'], r['url'], r['qq_message_id']) for r in self.rows(ambiguous)],
                         [(None, files.FILE_ID, files.EXPIRED, str(files.MSG))] * 2)
        records = self.store.get_recent('onebotv11', str(files.GROUP), 10)
        record = next(item for item in records if item.id == ambiguous)
        self.assertEqual([e['kind'] for e in record.file_entries], [None, None])
        copied = self.record(*record.file_entries)
        self.assertEqual([r['kind'] for r in self.rows(copied)], [None, None])

    async def test_legacy_milky_receiving_bot_is_existing_file_evidence(self):
        mid = self.record({'kind': 'file', 'milky_bot_id': str(files.SELF)}, adapter='milky')
        self.reopen(legacy=True)
        self.stub('milky', {
            ('get_group_file_download_url', (('file_id', files.FILE_ID), ('group_id', files.GROUP))):
                {'download_url': files.FRESH},
        })
        result = await self.fetch(mid)
        self.assertTrue(result.available, result.error)
        self.assertEqual(Path(result.local_path).read_bytes(), files.DATA)
        self.apis['milky'].assert_awaited_once_with(
            'get_group_file_download_url', {'group_id': files.GROUP, 'file_id': files.FILE_ID},
        )
        self.apis['onebotv11'].assert_not_awaited()
        row, = self.rows(mid)
        self.assertEqual((row['kind'], row['file_id'], row['url']), (None, files.FILE_ID, files.FRESH))

    async def test_reopened_kinds_preserve_labels_and_confirmed_file_recovery(self):
        mid = self.record({'kind': 'file'}, {'kind': 'video'},
                          {'kind': 'video', 'source': 'forward', 'url': files.FRESH})
        self.reopen()
        self.stub_message({'type': 'file', 'data': {'file_id': files.FILE_ID, 'url': files.FRESH}})
        result = await self.fetch(mid)
        self.assertTrue(result.available, result.error)
        self.assertEqual(Path(result.local_path).read_bytes(), files.DATA)
        self.assertEqual(self.apis['onebotv11'].await_args_list, [
            call('get_group_file_url', {'group_id': files.GROUP, 'file_id': files.FILE_ID}),
            call('get_msg', {'message_id': files.MSG}),
        ])
        forwarded = await self.fetch(mid, 2)
        self.assertTrue(forwarded.available, forwarded.error)
        self.assertEqual(Path(forwarded.local_path).read_bytes(), files.DATA)
        self.assertEqual(self.apis['onebotv11'].await_count, 2)
        self.assertEqual([(r['idx'], r['kind'], r['file_id']) for r in self.rows(mid)], [
            (0, 'file', files.FILE_ID), (1, 'video', files.FILE_ID), (2, 'forward_video', files.FILE_ID),
        ])
        record, = self.store.get_recent('onebotv11', str(files.GROUP), 10)
        self.assertEqual([(e['kind'], e.get('source')) for e in record.file_entries],
                         [('file', None), ('video', None), ('video', 'forward')])
        self.assertEqual(_collect_file_placeholders(record.file_entries, mid), [
            f'[文件 m:{mid}#f0:video.mp4]', f'[视频 m:{mid}#f1]', f'[视频 m:{mid}#f2]',
        ])
