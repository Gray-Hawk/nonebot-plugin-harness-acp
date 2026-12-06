"""Offline file retrieval through the real adapters and shared download stack."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call, patch

from tests import _bootstrap  # noqa: F401

import httpx
import nonebot
from nonebot.adapters.milky import Adapter as MilkyAdapter, Bot as MilkyBot
from nonebot.adapters.milky.config import ClientInfo
from nonebot.adapters.onebot.v11 import Adapter as OneBotAdapter, Bot as OneBot
from nonebot.adapters.onebot.v11.exception import ActionFailed

from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.storage.file_cache import FileCache
from nonebot_plugin_harness_acp.core.storage.file_downloader import FileDownloader
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.mcp.tools.get_message_files import (
    FileRef, GetMessageFilesInput, get_message_files_impl,
)
from nonebot_plugin_harness_acp.mcp.tools.group_files import (
    BrowseGroupFilesInput, DownloadGroupFileInput, browse_group_files_impl, download_group_file_impl,
)

ADAPTERS = ('onebotv11', 'milky')
SELF, PEER, GROUP, MSG = 1000000101, 1000000111, 1000000121, 713
FILE_ID, NEW_ID = 'stored-file', 'recovered-file'
NAME = 'fixture.txt'
DATA = b'offline file fixture\n'
HASH = 'a' * 40
EXPIRED = 'https://cdn.example.invalid/expired'
FRESH = 'https://cdn.example.invalid/fresh'
SCOPE = CallerScope.uniform()


class FileFixture(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = MessageStore(root / 'messages.db')
        self.addCleanup(self.store.close)
        self.cache = FileCache(root / 'files', quota_bytes=4096)
        self.downloader = FileDownloader(cache=self.cache, max_size_bytes=4096, max_attempts=1)
        self.http = []
        self.bots = {
            'onebotv11': OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF)),
            'milky': MilkyBot(MilkyAdapter(nonebot.get_driver()), str(SELF), ClientInfo()),
        }
        self.apis = {adapter: AsyncMock() for adapter in ADAPTERS}

        async def onebot_wire(bot, action, **params):
            self.assertIs(bot, self.bots['onebotv11'])
            return await self.apis['onebotv11'](action, params)

        async def milky_wire(action, params):
            return await self.apis['milky'](action, {k: v for k, v in params.items() if k != 'self'})

        self.enterContext(patch.object(self.bots['onebotv11'].adapter, '_call_api', onebot_wire))
        self.enterContext(patch.object(self.bots['milky'], '_call', milky_wire))
        client = httpx.AsyncClient
        self.enterContext(patch.object(httpx, 'AsyncClient', side_effect=lambda **kwargs: client(
            transport=httpx.MockTransport(self.serve), **kwargs,
        )))

    def serve(self, request):
        url = str(request.url)
        self.http.append(url)
        if url == EXPIRED:
            return httpx.Response(403)
        self.assertEqual(url, FRESH)
        return httpx.Response(200, content=DATA)

    def stub(self, adapter, replies):
        self.apis[adapter].reset_mock()

        async def respond(action, params):
            reply = replies[(action, tuple(sorted(params.items())))]
            if isinstance(reply, Exception):
                raise reply
            return reply

        self.apis[adapter].side_effect = respond

    def assert_bytes(self, *, file_name, path, size, sha):
        self.assertEqual(file_name, NAME)
        self.assertEqual((size, sha), (len(DATA), hashlib.sha256(DATA).hexdigest()))
        self.assertEqual(Path(path).read_bytes(), DATA)


class AttachmentSourceTests(FileFixture):
    def record(self, adapter, group, *, url=None, idx=0):
        entry = {
            'file_id': FILE_ID, 'name': NAME, 'size': len(DATA), 'url': url,
            'qq_message_id': str(MSG), 'milky_bot_id': str(SELF) if adapter == 'milky' else None,
        }
        mid = self.store.append(BufferedMessage(
            ts=1700000000, adapter=adapter, group_id=str(group) if group else None,
            user_id=str(PEER), nickname='fixture', content='attachment', origin=MessageOrigin.human(),
            qq_message_id=str(MSG), file_entries=[dict(entry, file_id='first-file')] * idx + [entry],
        ))
        return FileRef(message_id=mid, idx=idx)

    async def fetch(self, ref, adapter, *, scope=SCOPE, route=None):
        bot = self.bots[route or adapter]
        session = Mock(return_value=bot)
        receiver = Mock(return_value=bot)
        result = await get_message_files_impl(
            GetMessageFilesInput(refs=[ref]), store=self.store, cache=self.cache,
            downloader=self.downloader, bot_resolver=session, milky_bot_resolver=receiver, scope=scope,
        )
        return result.results[0], session, receiver

    def row(self, ref):
        return self.store.get_message_files([ref.message_id])[ref.message_id][ref.idx]

    async def test_group_and_private_refresh_have_same_cache_and_scope(self):
        for adapter in ADAPTERS:
            for group in (GROUP, None):
                with self.subTest(adapter=adapter, group=group):
                    ref = self.record(adapter, group, url=EXPIRED)
                    if adapter == 'onebotv11':
                        calls = ([call('get_group_file_url', {'group_id': GROUP, 'file_id': FILE_ID})]
                                 if group else [call('get_private_file_url', {'file_id': FILE_ID})])
                        replies = [{'url': FRESH}]
                    elif group:
                        calls = [call('get_group_file_download_url', {'group_id': GROUP, 'file_id': FILE_ID})]
                        replies = [{'download_url': FRESH}]
                    else:
                        calls = [call('get_message', {'message_scene': 'friend', 'peer_id': PEER, 'message_seq': MSG}),
                                 call('get_private_file_download_url', {
                                     'user_id': PEER, 'file_id': FILE_ID, 'file_hash': HASH, 'is_self_send': False,
                                 })]
                        replies = [{'message': {
                            'message_scene': 'friend', 'peer_id': PEER, 'sender_id': PEER,
                            'message_seq': MSG, 'time': 1700000000, 'segments': [
                                {'type': 'file', 'data': {'file_id': 'not-target', 'file_hash': 'b' * 40}},
                                {'type': 'file', 'data': {'file_id': FILE_ID, 'file_hash': HASH}},
                            ],
                        }}, {'download_url': FRESH}]
                    self.stub(adapter, {(c.args[0], tuple(sorted(c.args[1].items()))): r
                                        for c, r in zip(calls, replies, strict=True)})
                    self.http.clear()
                    denied, session, receiver = await self.fetch(ref, adapter, scope=None)
                    self.assertEqual((denied.available, denied.reason), (False, 'not_found'))
                    session.assert_not_called()
                    receiver.assert_not_called()
                    self.apis[adapter].assert_not_awaited()
                    self.assertEqual(self.http, [])
                    result, session, receiver = await self.fetch(ref, adapter)
                    self.assertTrue(result.available, result.error)
                    self.assert_bytes(file_name=result.file_name, path=result.local_path,
                                      size=result.actual_size, sha=result.sha256)
                    self.assertEqual(self.apis[adapter].await_args_list, calls)
                    if adapter == 'milky':
                        receiver.assert_called_once_with(str(SELF))
                        session.assert_not_called()
                    else:
                        session.assert_called_once_with(adapter, str(group) if group else None, str(PEER))
                        receiver.assert_not_called()
                    row = self.row(ref)
                    self.assertEqual((row['status'], row['url'], row['error']), ('cached', FRESH, None))
                    self.assertEqual(self.http, [EXPIRED, FRESH])
                    result_cached, session, receiver = await self.fetch(ref, adapter)
                    self.assertEqual(result_cached, result)
                    session.assert_not_called()
                    receiver.assert_not_called()
                    self.assertEqual(self.apis[adapter].await_args_list, calls)
                    self.assertEqual(self.http, [EXPIRED, FRESH])

    async def test_attachment_lookup_rejects_either_transport_mismatch(self):
        for adapter, wrong in (ADAPTERS, ADAPTERS[::-1]):
            with self.subTest(adapter=adapter):
                ref = self.record(adapter, GROUP)
                self.stub(wrong, {})
                result, _, _ = await self.fetch(ref, adapter, route=wrong)
                self.assertEqual((result.available, result.reason, result.local_path),
                                 (False, 'download_failed', None))
                self.assertIn('route unavailable', result.error)
                self.apis[wrong].assert_not_awaited()
                self.assertEqual(self.http, [])
                self.assertEqual(self.row(ref)['status'], 'failed')


class GroupLibraryTests(FileFixture):
    def listing(self, adapter, folder):
        folder_row = {'folder_id': 'nested', 'folder_name': 'Nested'}
        file_row = {'file_id': FILE_ID, 'file_name': NAME, 'file_size': len(DATA)}
        if adapter == 'milky':
            context = {'group_id': GROUP, 'parent_folder_id': folder or '/'}
            return {('get_group_files', (('group_id', GROUP), ('parent_folder_id', folder))): {
                'folders': [dict(folder_row, **context, file_count=1, created_time=2,
                                 last_modified_time=3, creator_id=PEER)],
                'files': [dict(file_row, **context, uploaded_time=4, expire_time=5,
                               downloaded_times=0, uploader_id=PEER)],
            }}
        return {
            ('get_group_file_system_info', (('group_id', GROUP),)): {
                'file_count': 1, 'limit_count': 200, 'used_space': len(DATA), 'total_space': 4096,
            },
            (('get_group_files_by_folder', (('folder_id', folder), ('group_id', GROUP))) if folder
             else ('get_group_root_files', (('group_id', GROUP),))): {
                'folders': [dict(folder_row, total_file_count=1, create_time=2, creator=PEER)],
                'files': [{}, dict(file_row, upload_time=4, dead_time=5, download_times=0,
                                   uploader=PEER, busid=102)],
            },
        }

    async def test_root_and_subfolder_share_normalization_and_folders_first_pagination(self):
        for adapter in ADAPTERS:
            for folder in (None, 'child'):
                with self.subTest(adapter=adapter, folder=folder):
                    replies = self.listing(adapter, folder)
                    self.stub(adapter, replies)
                    expected_calls = [call(name, dict(params)) for name, params in replies]
                    bot = self.bots[adapter]
                    inp = BrowseGroupFilesInput(adapter=adapter, group_id=str(GROUP), folder_id=folder, limit=1)
                    denied = await browse_group_files_impl(inp, bot=bot, scope=None)
                    self.assertFalse(denied.ok)
                    self.apis[adapter].assert_not_awaited()
                    first = await browse_group_files_impl(inp, bot=bot, scope=SCOPE)
                    second = await browse_group_files_impl(inp.model_copy(update={'offset': 1}), bot=bot, scope=SCOPE)
                    self.assertTrue(first.ok, first.error)
                    self.assertTrue(second.ok, second.error)
                    self.assertEqual((first.total, second.total, first.files, second.folders), (2, 2, [], []))
                    directory, = first.folders
                    self.assertEqual((directory.folder_id, directory.folder_name, directory.total_file_count,
                                      directory.create_time, directory.creator), ('nested', 'Nested', 1, 2, PEER))
                    file, = second.files
                    self.assertEqual((file.file_id, file.file_name, file.file_size, file.upload_time,
                                      file.dead_time, file.download_times, file.uploader),
                                     (FILE_ID, NAME, len(DATA), 4, 5, 0, PEER))
                    busid = 102 if adapter == 'onebotv11' else None
                    self.assertEqual(file.busid, busid)
                    capacity = (1, 200, len(DATA), 4096) if adapter == 'onebotv11' else (None,) * 4
                    self.assertEqual((first.file_count, first.limit_count, first.used_space, first.total_space), capacity)
                    self.assertEqual(self.apis[adapter].await_args_list, expected_calls * 2)
                    self.assertEqual(self.http, [])

    async def test_selected_download_uses_listed_busid_only_on_onebot(self):
        for adapter in ADAPTERS:
            with self.subTest(adapter=adapter):
                params = {'group_id': GROUP, 'file_id': FILE_ID}
                if adapter == 'onebotv11':
                    action, reply = 'get_group_file_url', {'url': FRESH}
                    params['busid'] = 102
                else:
                    action, reply = 'get_group_file_download_url', {'download_url': FRESH}
                self.stub(adapter, {(action, tuple(sorted(params.items()))): reply})
                bot = self.bots[adapter]
                inp = DownloadGroupFileInput(adapter=adapter, group_id=str(GROUP), file_id=FILE_ID,
                                             file_name=NAME, expected_size=len(DATA), busid=102)
                self.http.clear()
                denied = await download_group_file_impl(inp, bot=bot, scope=None, downloader=self.downloader)
                self.assertFalse(denied.ok)
                self.apis[adapter].assert_not_awaited()
                self.assertEqual(self.http, [])
                result = await download_group_file_impl(inp, bot=bot, scope=SCOPE, downloader=self.downloader)
                self.assertTrue(result.ok, result.error)
                self.assert_bytes(file_name=result.file_name, path=result.local_path, size=result.size, sha=result.sha256)
                bad_size = inp.model_copy(update={'expected_size': len(DATA) + 1})
                failed = await download_group_file_impl(bad_size, bot=bot, scope=SCOPE, downloader=self.downloader)
                self.assertFalse(failed.ok)
                self.assertIsNone(failed.local_path)
                self.assertIn('size mismatch', failed.error)
                self.assertEqual(self.apis[adapter].await_args_list, [call(action, params)] * 2)
                self.assertEqual(self.http, [FRESH, FRESH])

    async def test_library_rejects_either_transport_mismatch_before_api(self):
        for adapter, wrong in (ADAPTERS, ADAPTERS[::-1]):
            with self.subTest(adapter=adapter):
                self.stub(wrong, {})
                bot = self.bots[wrong]
                browse = await browse_group_files_impl(
                    BrowseGroupFilesInput(adapter=adapter, group_id=str(GROUP)), bot=bot, scope=SCOPE,
                )
                download = await download_group_file_impl(
                    DownloadGroupFileInput(adapter=adapter, group_id=str(GROUP), file_id=FILE_ID),
                    bot=bot, scope=SCOPE, downloader=self.downloader,
                )
                for result in (browse, download):
                    self.assertFalse(result.ok)
                    self.assertIn('route unavailable', result.error)
                self.apis[wrong].assert_not_awaited()
                self.assertEqual(self.http, [])
