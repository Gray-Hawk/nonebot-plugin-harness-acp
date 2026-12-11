"""Exercise synthetic Milky files through real adapters and attachment storage."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY, AsyncMock, Mock, call, patch

from tests import _bootstrap  # noqa: F401

import nonebot
from nonebot import message as nb_message
import httpx
from fastmcp import Client
from nonebot.adapters.milky import Adapter, Bot
from nonebot.adapters.milky.config import ClientInfo
from nonebot.adapters.milky.event import FriendFileUploadEvent, FriendMessageEvent, GroupMessageEvent
from nonebot.adapters.onebot.v11 import Adapter as OneBotAdapter, Bot as OneBot
from nonebot.adapters.onebot.v11 import GroupMessageEvent as OneBotGroupMessageEvent, PrivateMessageEvent
from nonebot.exception import SkippedException
from nonebot.matcher import Matcher, current_bot, current_event
from nonebot_plugin_alconna import UniMessage, get_target

from nonebot_plugin_harness_acp import mcp, utils
from nonebot_plugin_harness_acp.core import approvals, platform_compat
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage, MessageBuffer
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.file_cache import FileCache
from nonebot_plugin_harness_acp.core.storage.file_downloader import FileDownloader
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.core.user_lists import UserLists
from nonebot_plugin_harness_acp.handlers import commands, message, message_perception, message_turns, notices
from nonebot_plugin_harness_acp.mcp import server
from nonebot_plugin_harness_acp.mcp.tools.get_message_files import (
    FileResult, GetMessageFilesInput, get_message_files_impl,
)

SELF = 1000000101
PEER = 1000000111
FILE_ID = 'fixture-milky-file-a'
NAME = 'fixture-archive.zip'
SIZE = 8192
HASH = 'a' * 40
with io.BytesIO() as archive:
    with zipfile.ZipFile(archive, 'w') as zf:
        zf.writestr(zipfile.ZipInfo('fixture.txt'), b'synthetic-zip-content\n')
    BYTES = archive.getvalue()
FRESH_URL = 'https://cdn.example.invalid/fresh'
EXPIRED_URL = 'https://cdn.example.invalid/expired'


def milky_file(file_id=FILE_ID, name=NAME, size=SIZE, **extra):
    return {'type': 'file', 'data': dict(file_id=file_id, file_name=name, file_size=size, **extra)}


def friend_event(*segments, seq=713, peer=PEER):
    return FriendMessageEvent.model_validate({
        'time': 1700000000, 'self_id': SELF,
        'data': {'message_scene': 'friend', 'peer_id': peer, 'sender_id': peer,
                 'message_seq': seq, 'time': 1700000000, 'segments': list(segments)},
    })


def group_event(*segments, seq=731, group=1000000121, sent_at=1700000000):
    return GroupMessageEvent.model_validate({
        'time': 1700000000, 'self_id': SELF,
        'data': {'message_scene': 'group', 'peer_id': group, 'sender_id': PEER,
                 'message_seq': seq, 'time': sent_at, 'segments': list(segments)},
    })


def command_segment(name, args=''):
    return {'type': 'text', 'data': {'text': f'{commands._display_cmd(name)} {args}'}}


def clear_segment():
    return command_segment('clear')


def upload_notice(file_id=FILE_ID, *, peer=PEER, file_hash=HASH, size=len(BYTES), is_self=False):
    return FriendFileUploadEvent.model_validate({
        'time': 1700000000, 'self_id': SELF,
        'data': {'user_id': peer, 'file_id': file_id, 'file_hash': file_hash,
                 'file_name': NAME, 'file_size': size, 'is_self': is_self},
    })


class MilkyFileTransferTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        self.store = MessageStore(root / 'messages.db')
        stack.callback(self.store.close)
        self.bot = Bot(Adapter(nonebot.get_driver()), str(SELF), ClientInfo())
        self.api = AsyncMock(side_effect=AssertionError('unexpected ingress API call'))
        self.dispatch = AsyncMock()
        self.fetcher = Mock()
        self.registry = Mock()
        self.cache = FileCache(root / 'files', quota_bytes=SIZE * 2)
        self.downloader = FileDownloader(cache=self.cache, max_size_bytes=SIZE * 2, max_attempts=1)
        for obj, name, override in [
            (self.bot, '_call', self.api),
            (mcp, 'message_buffer', MessageBuffer(store=self.store, fetcher=self.fetcher)),
            (mcp, 'message_store', self.store),
            (mcp, 'bot_registry', self.registry),
            (mcp, 'active_sessions', ActiveSessionManager()),
            (message, 'load_chat_config', lambda: parse_chat_config({'reply_debounce_sec': 0})),
            (message, 'check_isolation', lambda *_: True),
            (message, '_dispatch_chat', self.dispatch),
            (message.session_manager, 'get_delivery_generation', lambda *_: 0),
            (message_perception, '_event_db_id_cache', {}),
            (platform_compat, '_seen', {}),
        ]:
            stack.enter_context(patch.object(obj, name, override))

    async def ingest(self, event, bot=None, *, perceive=True, trigger=True):
        bot = bot or self.bot
        bot_token = current_bot.set(bot)
        event_token = current_event.set(event)
        try:
            if perceive:
                await message_perception.handle_perception(bot, event)
            if trigger:
                try:
                    await message.handle_message(bot, event, Matcher)
                except SkippedException:
                    pass
        finally:
            current_event.reset(event_token)
            current_bot.reset(bot_token)

    def private_rows(self, peer=PEER):
        return self.store.get_recent('milky', None, 10, owner_user_id=str(peer))

    async def fetch(self, mid, *, scope=CallerScope.uniform(), data=BYTES, idx=0, bot=None):
        self.http_calls = []

        def serve(request):
            self.http_calls.append(str(request.url))
            if str(request.url) == EXPIRED_URL:
                return httpx.Response(403)
            self.assertEqual(str(request.url), FRESH_URL)
            return httpx.Response(200, content=data)

        client_type = httpx.AsyncClient
        with patch.object(httpx, 'AsyncClient', side_effect=lambda **kw: client_type(
            transport=httpx.MockTransport(serve), **kw
        )):
            result = await get_message_files_impl(
                GetMessageFilesInput(refs=[{'message_id': mid, 'idx': idx}]), store=self.store,
                cache=self.cache, downloader=self.downloader, bot_resolver=lambda *_: bot or self.bot,
                milky_bot_resolver=lambda _: bot or self.bot,
                scope=scope,
            )
        return result.results[0]

    def assert_download(self, result):
        self.assertTrue(result.available, result.error)
        self.assertEqual(result.actual_size, len(BYTES))
        self.assertEqual(result.sha256, hashlib.sha256(BYTES).hexdigest())
        self.assertEqual(Path(result.local_path).read_bytes(), BYTES)

    async def fetch_via_mcp(self, mid, registry, online, *, scope=CallerScope.uniform()):
        """Exercise the actual registered tool and NoneBot online bot lookup."""
        fastmcp = server.FastMCP('milky-offline-test')
        client_type = httpx.AsyncClient
        self.http_calls = []

        def serve(request):
            self.http_calls.append(str(request.url))
            self.assertEqual(str(request.url), FRESH_URL)
            return httpx.Response(200, content=BYTES)

        with ExitStack() as stack:
            overrides = {
                'FastMCP': Mock(return_value=fastmcp), 'caller_scope_from_request': lambda: scope,
                'FileCache': Mock(return_value=self.cache), 'FileDownloader': Mock(return_value=self.downloader),
                'get_bot': Mock(wraps=nonebot.get_bot),
            }
            for name, value in overrides.items():
                stack.enter_context(patch.object(server, name, value))
            stack.enter_context(patch.dict(nonebot.get_bots(), online, clear=True))
            stack.enter_context(patch.object(httpx, 'AsyncClient', side_effect=lambda **kw: client_type(
                transport=httpx.MockTransport(serve), **kw
            )))
            server.build_mcp_app(message_buffer=None, active_sessions=None, bot_registry=registry,
                                 message_store=self.store, image_cache=None)
            async with Client(fastmcp) as client:
                result = await client.call_tool('get_message_files', {'refs': [{'message_id': mid, 'idx': 0}]})
        self.bot_lookup = overrides['get_bot']
        return FileResult.model_validate(result.structured_content['results'][0])

    async def test_private_zip_allocates_a_real_ref_and_dispatches(self):
        event = friend_event(milky_file())  # The wire form has neither URL nor hash.
        raw, = event.get_message()
        self.assertEqual(raw.type, 'file')
        self.assertEqual(raw.data, milky_file()['data'])
        converted = UniMessage.generate_without_reply(event=event, bot=self.bot)
        self.assertEqual(converted.extract_plain_text(), '')
        await self.ingest(event)

        rows = self.private_rows()
        self.assertEqual([row.qq_message_id for row in rows], ['713'],
                         f'raw={raw.type}, Alconna={[type(s).__name__ for s in converted]}')
        row, = rows
        label = f'[文件 m:{row.id}#f0:{NAME}]'
        self.assertEqual(row.content, label)
        attachment, = self.store.get_message_files([row.id])[row.id]
        self.assertEqual((attachment['idx'], attachment['file_id'], attachment['name'],
                          attachment['size'], attachment['qq_message_id']),
                         (0, FILE_ID, NAME, SIZE, '713'))
        self.assertEqual(attachment['status'], 'pending')
        self.assertIsNone(attachment['url'])
        self.assertIsNone(attachment['local_path'])
        self.dispatch.assert_awaited_once()
        self.assertEqual(self.dispatch.call_args.kwargs['msg_text'], label)
        fragment, = self.dispatch.call_args.kwargs['fragments']
        self.assertEqual((fragment.id, fragment.content), (row.id, label))
        self.assertEqual([entry['file_id'] for entry in fragment.file_entries], [FILE_ID])
        self.api.assert_not_awaited()
        self.fetcher.submit.assert_not_called()

    async def test_url_refresh_uses_milky_private_endpoint_and_streams(self):
        await self.ingest(friend_event(milky_file(size=len(BYTES), file_hash=HASH)))
        row, = self.private_rows()
        self.store.update_file_ref(row.id, 0, url=EXPIRED_URL)
        self.api.assert_not_awaited()
        self.api.side_effect = None
        self.api.return_value = {'download_url': FRESH_URL}
        self.assert_download(await self.fetch(row.id))
        self.assertEqual(self.http_calls, [EXPIRED_URL, FRESH_URL])
        self.api.assert_awaited_once_with('get_private_file_download_url', {
            'self': ANY, 'user_id': PEER, 'file_id': FILE_ID, 'file_hash': HASH, 'is_self_send': False,
        })
        self.assert_download(await self.fetch(row.id))
        self.assertFalse(self.http_calls)
        self.assertEqual(self.api.await_count, 1)

    async def test_hashless_segment_downloads_with_notice_in_either_order(self):
        self.api.side_effect = None
        self.api.return_value = {'download_url': FRESH_URL}
        for notice_first in (False, True):
            with self.subTest(notice_first=notice_first):
                seq = 713 + int(notice_first)
                file_id = f'{FILE_ID}-{seq}'
                notice = upload_notice(file_id)
                if notice_first:
                    await notices.dispatch(self.bot, notice)
                    self.assertNotIn(str(seq), [r.qq_message_id for r in self.private_rows()])
                await self.ingest(friend_event(milky_file(file_id, size=len(BYTES)), seq=seq))
                if not notice_first:
                    before, = self.private_rows()
                    self.assertIn(f'[文件 m:{before.id}#f0:', before.content)
                    self.api.assert_not_awaited()
                    await notices.dispatch(self.bot, notice)
                row = next(r for r in self.private_rows() if r.qq_message_id == str(seq))
                self.assert_download(await self.fetch(row.id))
                self.assertEqual(self.api.await_args.args[1]['file_hash'], HASH)

    async def test_wrong_peer_bot_size_and_self_notice_cannot_supply_hash(self):
        wrong_bot = Bot(self.bot.adapter, str(SELF + 1), ClientInfo())
        event = friend_event(milky_file(size=len(BYTES)))
        await notices.dispatch(self.bot, upload_notice(size=len(BYTES) + 1))
        await notices.dispatch(self.bot, upload_notice(is_self=True))
        await self.ingest(event)
        await notices.dispatch(self.bot, upload_notice(peer=PEER + 1))
        await notices.dispatch(wrong_bot, upload_notice())
        row, = self.private_rows()
        attachment, = self.store.get_message_files([row.id])[row.id]
        self.assertIsNone(attachment['milky_file_hash'])
        result = await self.fetch(row.id, bot=wrong_bot)
        self.assertEqual(result.reason, 'download_failed')
        self.assertEqual(result.error, 'Milky file bot route unavailable')
        self.api.assert_not_awaited()
        self.assertFalse(self.http_calls)

        payload = event.data.model_dump()
        payload['segments'] = [milky_file('other-id', file_hash=HASH)]
        self.api.side_effect = [{'message': payload}]
        result = await self.fetch(row.id)
        self.assertEqual(result.reason, 'download_failed')
        self.assertEqual(result.error, 'Milky private file hash unavailable')
        self.assertEqual(self.api.await_count, 1)
        self.assertFalse(self.http_calls)

    async def test_matched_notice_and_dedup_survive_reopening_sqlite(self):
        await self.ingest(friend_event(milky_file(size=len(BYTES))))
        await notices.dispatch(self.bot, upload_notice())
        row, = self.private_rows()
        self.store.close()
        self.store = MessageStore(self.root / 'messages.db')
        self.addCleanup(self.store.close)
        self.api.side_effect = None
        self.api.return_value = {'download_url': FRESH_URL}
        with patch.object(mcp, 'message_store', self.store), patch.object(
            mcp, 'message_buffer', MessageBuffer(store=self.store, fetcher=self.fetcher),
        ):
            await self.ingest(friend_event(milky_file(size=len(BYTES))))
            self.assertEqual([r.id for r in self.private_rows()], [row.id])
            self.assert_download(await self.fetch(row.id))
        self.dispatch.assert_awaited_once()

    async def test_replay_does_not_register_again_or_alias_another_peer(self):
        event = friend_event(milky_file())
        await self.ingest(event)
        await self.ingest(friend_event(milky_file()))
        await self.ingest(friend_event(milky_file(), peer=PEER + 1))
        self.assertEqual(self.dispatch.await_count, 2)
        first, = self.private_rows()
        other, = self.private_rows(PEER + 1)
        self.assertNotEqual(first.id, other.id)
        for row in [first, other]:
            self.assertEqual(len(self.store.get_message_files([row.id])[row.id]), 1)

    async def test_registered_mcp_download_after_reopen_with_cold_or_overwritten_routes(self):
        other_bot = Bot(self.bot.adapter, str(SELF + 1), ClientInfo())
        other_api = AsyncMock(side_effect=AssertionError('unbound Milky bot must not be used'))
        with patch.object(other_bot, '_call', other_api):
            for overwritten in (False, True):
                with self.subTest(overwritten=overwritten):
                    seq = 713 + int(overwritten)
                    with patch.object(mcp, 'message_store', self.store), patch.object(
                        mcp, 'message_buffer', MessageBuffer(store=self.store, fetcher=self.fetcher),
                    ):
                        await self.ingest(friend_event(milky_file(size=len(BYTES)), seq=seq))
                        await notices.dispatch(self.bot, upload_notice())
                    row = next(r for r in self.private_rows() if r.qq_message_id == str(seq))
                    self.store.close()
                    self.store = MessageStore(self.root / 'messages.db')
                    self.addCleanup(self.store.close)
                    registry = BotRegistry()
                    if overwritten:
                        registry.upsert('milky', 'private', str(PEER), str(SELF + 1), None, 1)
                    self.api.side_effect = None
                    self.api.return_value = {'download_url': FRESH_URL}
                    self.api.reset_mock()
                    self.assert_download(await self.fetch_via_mcp(row.id, registry, {
                        str(SELF): self.bot, str(SELF + 1): other_bot,
                    }))
                    stored, = self.store.get_message_files([row.id])[row.id]
                    self.assertEqual((stored['milky_bot_id'], stored['milky_file_hash']), (str(SELF), HASH))
                    self.bot_lookup.assert_called_once_with(str(SELF))
                    self.api.assert_awaited_once_with('get_private_file_download_url', {
                        'self': ANY, 'user_id': PEER, 'file_id': FILE_ID, 'file_hash': HASH, 'is_self_send': False,
                    })
        other_api.assert_not_awaited()

    async def test_registered_mcp_does_not_use_wrong_bot_or_resolve_denied_ref(self):
        await self.ingest(friend_event(milky_file(size=len(BYTES), file_hash=HASH)))
        row, = self.private_rows()
        other_bot = Bot(self.bot.adapter, str(SELF + 1), ClientInfo())
        onebot = OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF))
        registry = BotRegistry()
        registry.upsert('milky', 'private', str(PEER), str(SELF + 1), None, 1)
        denied = Mock(spec=CallerScope)
        denied.allows_chat.return_value = False
        with patch.object(other_bot, '_call', AsyncMock()) as other_api, patch.object(
            onebot, 'call_api', AsyncMock(),
        ) as onebot_api:
            for substituted in (False, True):
                with self.subTest(substituted=substituted):
                    online = {str(SELF + 1): other_bot}
                    if substituted:
                        online[str(SELF)] = onebot
                    result = await self.fetch_via_mcp(row.id, registry, online)
                    self.assertEqual((result.reason, result.error),
                                     ('download_failed', 'Milky file bot route unavailable'))
                    self.bot_lookup.assert_called_once_with(str(SELF))
                    self.assertFalse(self.http_calls)
            result = await self.fetch_via_mcp(row.id, registry, {str(SELF): self.bot}, scope=denied)
            self.assertEqual(result.reason, 'not_found')
            self.bot_lookup.assert_not_called()
            self.assertFalse(self.http_calls)
        other_api.assert_not_awaited()
        onebot_api.assert_not_awaited()
        self.api.assert_not_awaited()

    async def test_private_text_multiple_files_keep_order_through_debounce(self):
        with patch.object(message, 'load_chat_config', return_value=parse_chat_config({'reply_debounce_sec': 0.02})):
            await self.ingest(friend_event(
                {'type': 'text', 'data': {'text': '合成说明：两份样本'}},
                milky_file('a', '合成 样本一.zip'), milky_file('b', '合成样本二.pdf'),
            ))
        row, = self.private_rows()
        self.assertEqual(row.content, f'合成说明：两份样本 [文件 m:{row.id}#f0:合成 样本一.zip] [文件 m:{row.id}#f1:合成样本二.pdf]')
        fragment, = self.dispatch.await_args.kwargs['fragments']
        self.assertEqual((fragment.id, fragment.content), (row.id, row.content))
        self.assertEqual([e['file_id'] for e in fragment.file_entries], ['a', 'b'])
        self.assertEqual([e['file_id'] for e in self.store.get_message_files([row.id])[row.id]], ['a', 'b'])
        self.api.assert_not_awaited()

    async def test_delayed_passive_turn_keeps_file_mid_when_another_peer_reuses_seq(self):
        inflight = InflightRegistry()
        key = make_inflight_key('milky', True, str(PEER), None)
        current = BufferedMessage(ts=1, adapter='milky', group_id=None, user_id=str(PEER),
                                  nickname='synthetic', content='busy', origin=MessageOrigin.human())
        self.assertEqual(inflight.try_enter(key, current, is_direct=True, original_msg_id=None, now_ms=1), 'entered')
        first = friend_event(milky_file())
        other = friend_event(milky_file(), peer=PEER + 1)
        await self.ingest(first, trigger=False)
        await self.ingest(other, trigger=False)
        with patch.object(message, '_dispatch_chat', message_turns._dispatch_chat), patch.object(mcp, 'inflight', inflight):
            await self.ingest(first, perceive=False)
        row, = self.private_rows()
        pending = inflight.pop_next_pending(key, after_ts=1)
        self.assertIsNotNone(pending)
        self.assertEqual(pending.msg.id, row.id)
        fragment, = pending.fragments
        self.assertEqual((fragment.id, fragment.content), (row.id, row.content))

    async def test_interleaved_milky_text_and_file_keep_both_queue_parents(self):
        for file_first in (False, True):
            with self.subTest(file_first=file_first):
                seq = 713 + int(file_first)
                text = friend_event({'type': 'text', 'data': {'text': 'synthetic neighboring text'}}, seq=seq)
                file = friend_event(milky_file(), seq=seq, peer=PEER + 1)
                for event in ((file, text) if file_first else (text, file)):
                    await self.ingest(event, trigger=False)

                inflight = InflightRegistry()
                for peer in (PEER, PEER + 1):
                    key = make_inflight_key('milky', True, str(peer), None)
                    busy = BufferedMessage(ts=1, adapter='milky', group_id=None, user_id=str(peer),
                                           nickname='synthetic', content='busy', origin=MessageOrigin.human())
                    self.assertEqual(inflight.try_enter(key, busy, is_direct=True, original_msg_id=None,
                                                        now_ms=1), 'entered')
                queued_dispatch = AsyncMock(wraps=message_turns._dispatch_chat)
                with patch.object(message, '_dispatch_chat', queued_dispatch), patch.object(mcp, 'inflight', inflight):
                    await self.ingest(text, perceive=False)
                    await self.ingest(file, perceive=False)

                for (peer, is_file), invocation in zip(((PEER, False), (PEER + 1, True)),
                                                       queued_dispatch.await_args_list, strict=True):
                    row = next(r for r in self.private_rows(peer) if r.qq_message_id == str(seq))
                    label = f'[文件 m:{row.id}#f0:{NAME}]' if is_file else 'synthetic neighboring text'
                    key = make_inflight_key('milky', True, str(peer), None)
                    pending = inflight.pop_next_pending(key, after_ts=1)
                    self.assertIsNotNone(pending)
                    ingress, = invocation.kwargs['fragments']
                    queued, = pending.fragments
                    for fragment in (ingress, queued):
                        self.assertEqual((fragment.id, fragment.content), (row.id, label))
                        self.assertEqual([entry['file_id'] for entry in fragment.file_entries],
                                         [FILE_ID] if is_file else [])
                    self.assertEqual((pending.msg.id, pending.msg.content), (row.id, label))
                    self.assertEqual(len(self.store.get_message_files([row.id]).get(row.id, [])), int(is_file))

    async def test_group_pure_file_in_active_window_uses_group_download(self):
        gid = 1000000121
        event = GroupMessageEvent.model_validate({
            'time': 1700000000, 'self_id': SELF,
            'data': {'message_scene': 'group', 'peer_id': gid, 'sender_id': PEER,
                     'message_seq': 713, 'time': 1700000000, 'segments': [milky_file(size=len(BYTES))]},
        })
        mcp.active_sessions.trigger('milky', str(gid), str(PEER), now_ms=message._now_ms())
        await self.ingest(event)
        row, = self.store.get_recent('milky', str(gid), 10)
        self.assertEqual(row.content, f'[文件 m:{row.id}#f0:{NAME}]')
        self.dispatch.assert_awaited_once()
        self.api.assert_not_awaited()
        self.api.side_effect = None
        self.api.return_value = {'download_url': FRESH_URL}
        self.assert_download(await self.fetch(row.id))
        self.api.assert_awaited_once_with('get_group_file_download_url', {
            'self': ANY, 'group_id': gid, 'file_id': FILE_ID,
        })

    async def test_missing_hash_recovers_from_the_exact_platform_message(self):
        event = friend_event(milky_file(size=len(BYTES)))
        await self.ingest(event)
        row, = self.private_rows()
        payload = event.data.model_dump()
        payload['segments'] = [milky_file('other-id', file_hash='wrong'), milky_file(file_hash=HASH)]
        self.api.side_effect = [{'message': payload}, {'download_url': FRESH_URL}]
        self.assert_download(await self.fetch(row.id))
        self.assertEqual(self.api.await_args_list, [
            call('get_message', {'self': ANY, 'message_scene': 'friend', 'peer_id': PEER, 'message_seq': 713}),
            call('get_private_file_download_url', {
                'self': ANY, 'user_id': PEER, 'file_id': FILE_ID, 'file_hash': HASH, 'is_self_send': False,
            }),
        ])

    async def test_text_neighbor_wrong_index_and_denied_scope_remain_not_found(self):
        for seq in (710, 714):
            await self.ingest(friend_event({'type': 'text', 'data': {'text': '合成相邻文本'}}, seq=seq))
        await self.ingest(friend_event(milky_file(file_hash=HASH)))
        ids = {row.qq_message_id: row.id for row in self.private_rows()}
        denied = Mock(spec=CallerScope)
        denied.allows_chat.return_value = False
        for mid, idx, scope in [
            (ids['710'], 0, CallerScope.uniform()), (ids['714'], 0, CallerScope.uniform()),
            (ids['713'], 1, CallerScope.uniform()), (ids['713'], 0, denied),
            (ids['713'], 0, None),
        ]:
            result = await self.fetch(mid, idx=idx, scope=scope)
            self.assertFalse(result.available)
            self.assertEqual(result.reason, 'not_found')
            self.assertFalse(self.http_calls)
        denied.allows_chat.assert_called_once_with('milky', group_id=None, user_id=str(PEER))
        self.api.assert_not_awaited()

    async def test_truncated_download_does_not_publish_a_partial_file(self):
        await self.ingest(friend_event(milky_file(size=len(BYTES), file_hash=HASH)))
        row, = self.private_rows()
        self.api.side_effect = None
        self.api.return_value = {'download_url': FRESH_URL}
        result = await self.fetch(row.id, data=BYTES[:-1])
        self.assertFalse(result.available)
        self.assertEqual(result.reason, 'download_failed')
        self.assertIn('size mismatch', result.error)
        self.assertIsNone(result.local_path)
        self.assertIsNone(result.sha256)
        self.assertEqual(list((self.root / 'files').iterdir()), [])
        attachment, = self.store.get_message_files([row.id])[row.id]
        self.assertEqual(attachment['status'], 'failed')
        self.assertIsNone(attachment['local_path'])

    async def test_attachment_write_failure_rolls_back_the_parent_row(self):
        self.store._conn.execute('''CREATE TRIGGER reject_file BEFORE INSERT ON message_files
                                    BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END''')
        await self.ingest(friend_event(milky_file()))
        self.assertEqual(self.private_rows(), [])
        self.assertEqual(self.store._conn.execute('SELECT COUNT(*) FROM message_files').fetchone()[0], 0)
        self.assertNotIn('#f0', self.dispatch.await_args.kwargs['msg_text'])

    async def test_onebot_raw_file_still_dispatches_and_refreshes(self):
        bot = OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF))
        api = AsyncMock(return_value={'url': FRESH_URL})
        event = PrivateMessageEvent.model_validate({
            'post_type': 'message', 'message_type': 'private', 'sub_type': 'friend', 'time': 1700000000,
            'self_id': SELF, 'user_id': PEER, 'message_id': 42, 'raw_message': '', 'font': 0,
            'sender': {'user_id': PEER, 'nickname': '合成用户'}, 'message': [milky_file(size=len(BYTES))],
        })
        with patch.object(bot, 'call_api', api):
            await self.ingest(event, bot=bot)
            row, = self.store.get_recent('onebotv11', None, 10, owner_user_id=str(PEER))
            self.assertEqual(row.content, f'[文件 m:{row.id}#f0:{NAME}]')
            api.assert_not_awaited()
            self.assert_download(await self.fetch(row.id, bot=bot))
            api.assert_awaited_once_with('get_private_file_url', file_id=FILE_ID)

    def test_additive_migration_preserves_legacy_attachment(self):
        path = self.root / 'messages.db'
        self.store._conn.execute("INSERT INTO messages (id, ts, adapter, user_id, nickname, content, is_bot) "
                                 "VALUES (10, 1, 'onebotv11', 'peer', 'nick', 'legacy', 0)")
        self.store._conn.execute("INSERT INTO message_files (message_id, idx, file_id, file_name, status) "
                                 "VALUES (10, 0, 'old-file', 'old.zip', 'pending')")
        self.store.close()
        with sqlite3.connect(path) as legacy:
            legacy.execute('DROP INDEX idx_files_milky_id')
            legacy.execute('ALTER TABLE message_files DROP COLUMN milky_bot_id')
            legacy.execute('ALTER TABLE message_files DROP COLUMN milky_file_hash')
        migrated = MessageStore(path)
        self.addCleanup(migrated.close)
        row, = migrated.get_message_files([10])[10]
        self.assertEqual((row['file_id'], row['name'], row['status']), ('old-file', 'old.zip', 'pending'))
        self.assertIsNone(row['milky_bot_id'])
        self.assertIsNone(row['milky_file_hash'])


    async def test_real_matchers_share_same_event_and_preserve_file_ref(self):
        event = friend_event(milky_file())
        with patch.object(nb_message, 'matchers', {
            1: [message_perception.perception_message], 98: [message.receive_message],
        }):
            await nb_message.handle_event(self.bot, event)
        row, = self.private_rows()
        label = f'[文件 m:{row.id}#f0:{NAME}]'
        self.dispatch.assert_awaited_once()
        fragment, = self.dispatch.await_args.kwargs['fragments']
        self.assertEqual((fragment.id, fragment.content, row.content), (row.id, label, label))
        self.api.assert_not_awaited()
        self.fetcher.submit.assert_not_called()

    async def test_real_group_clear_claims_its_own_event_row(self):
        group_id = 1000000121

        def group(gid, text):
            return GroupMessageEvent.model_validate({
                'time': 1700000000, 'self_id': SELF,
                'data': {'message_scene': 'group', 'peer_id': gid, 'sender_id': PEER,
                         'message_seq': 731, 'time': 1700000000,
                         'segments': [{'type': 'text', 'data': {'text': text}}]},
            })

        clear = group(group_id, commands._display_cmd('clear'))
        # The competing receipt is registered after this group's perception and
        # before the clear matcher can consume its own event's receipt.
        await self.ingest(clear, trigger=False)
        await self.ingest(group(group_id + 1, 'synthetic other group'), trigger=False)
        session = Mock()
        with (
            patch.object(nb_message, 'matchers', {88: [commands.clear_command]}),
            patch.object(commands, 'session_manager', session),
            patch.object(commands, 'check_isolation', return_value=True),
            patch.object(commands.alconna.UniMessage, 'send', new_callable=AsyncMock),
        ):
            await nb_message.handle_event(self.bot, clear)
        row, = self.store.get_recent('milky', str(group_id), 10)
        session.clear_session.assert_called_once_with(
            adapter_name='milky', is_private=False, user_id=str(PEER),
            group_id=str(group_id), cutoff_msg_id=row.id,
        )
        self.dispatch.assert_not_awaited()

    def install_command_matchers(self, command, *, admin=False, group_allowed=True):
        matchers = (message_perception.perception_message, command, message.receive_message)
        session = SessionManager()
        send = AsyncMock()
        lists = UserLists(
            admin_users={f'milky:{PEER}'} if admin else set(),
            allow_groups=set() if group_allowed else {'milky:1000000122'},
        )
        for obj, name, value in [
            (nb_message, 'matchers', {m.priority: [m] for m in matchers}),
            (commands, 'session_manager', session),
            (commands, 'load_user_lists', lambda: lists),
            (utils, 'load_user_lists', lambda: lists),
            (message, 'check_isolation', utils.check_isolation),
            (UniMessage, 'send', send),
            (mcp, 'inflight', None),
        ]:
            self.enterContext(patch.object(obj, name, value))
        return session, send

    def install_clear_matchers(self):
        session, send = self.install_command_matchers(commands.clear_command)
        acp_clear = AsyncMock(return_value=True)
        self.enterContext(patch.object(commands.acp_client, 'clear_acp_session', acp_clear))
        return session, acp_clear, send

    async def assert_clear_file_replay(self, *, private):
        session, acp_clear, send = self.install_clear_matchers()
        group_id = None if private else '1000000121'
        scope = ('milky', private, str(PEER), group_id)
        watermark = lambda: None if private else session.get_push_watermark('milky', str(PEER), group_id)
        rows = self.private_rows if private else lambda: self.store.get_recent('milky', group_id, 10)
        make_event = friend_event if private else group_event
        original_key = session.get_session_key(*scope)

        await nb_message.handle_event(self.bot, make_event(clear_segment(), milky_file(), seq=731))
        first, = rows()
        first_cutoff = None if private else first.id
        first_key = session.get_session_key(*scope)
        self.assertNotEqual(first_key, original_key)
        self.assertEqual(session.get_delivery_generation(*scope), 1)
        self.assertEqual(watermark(), first_cutoff)
        acp_clear.assert_awaited_once_with(original_key, cancel=private)
        send.assert_awaited_once()

        # A second adapter Event with the same session, sequence and file ID.
        await nb_message.handle_event(self.bot, make_event(clear_segment(), milky_file(), seq=731))
        self.assertEqual([r.id for r in rows()], [first.id])
        self.assertEqual(
            (session.get_delivery_generation(*scope), watermark(), acp_clear.await_count, send.await_count),
            (1, first_cutoff, 1, 1),
        )
        self.assertEqual(session.get_session_key(*scope), first_key)

        # Same file ID, distinct sequence: still a legitimate new command.
        await nb_message.handle_event(self.bot, make_event(clear_segment(), milky_file(), seq=732))
        by_seq = {r.qq_message_id: r.id for r in rows()}
        self.assertEqual(set(by_seq), {'731', '732'})
        self.assertNotEqual(session.get_session_key(*scope), first_key)
        self.assertEqual(session.get_delivery_generation(*scope), 2)
        self.assertEqual(watermark(), None if private else by_seq['732'])
        self.assertEqual(acp_clear.await_args_list, [call(original_key, cancel=private), call(first_key, cancel=private)])
        self.assertEqual(send.await_count, 2)
        self.dispatch.assert_not_awaited()

    async def test_real_group_clear_file_replay_keeps_first_cutoff(self):
        await self.assert_clear_file_replay(private=False)

    async def test_real_private_clear_file_replay_does_not_rotate_again(self):
        await self.assert_clear_file_replay(private=True)

    async def test_real_milky_group_clear_without_perception_receipt_still_runs(self):
        session, acp_clear, send = self.install_clear_matchers()
        scope = ('milky', False, str(PEER), '1000000121')
        key = session.get_session_key(*scope)
        with patch.object(mcp, 'message_buffer', None):
            await nb_message.handle_event(self.bot, group_event(clear_segment(), milky_file()))
        self.assertEqual(self.store.get_recent('milky', scope[3], 10), [])
        self.assertEqual(session.get_delivery_generation(*scope), 1)
        self.assertIsNone(session.get_push_watermark(scope[0], scope[2], scope[3]))
        acp_clear.assert_awaited_once_with(key, cancel=False)
        send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    async def test_real_onebot_group_clear_still_uses_platform_receipt(self):
        session, acp_clear, send = self.install_clear_matchers()
        group = 1000000121
        scope = ('onebotv11', False, str(PEER), str(group))
        key = session.get_session_key(*scope)
        bot = OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF))
        event = OneBotGroupMessageEvent.model_validate({
            'post_type': 'message', 'message_type': 'group', 'sub_type': 'normal', 'time': 1700000000,
            'self_id': SELF, 'user_id': PEER, 'group_id': group, 'message_id': 731,
            'raw_message': commands._display_cmd('clear'), 'font': 0,
            'sender': {'user_id': PEER, 'nickname': '合成用户'}, 'message': [clear_segment()],
        })
        await nb_message.handle_event(bot, event)
        row, = self.store.get_recent(scope[0], scope[3], 10)
        self.assertEqual(session.get_delivery_generation(*scope), 1)
        self.assertEqual(session.get_push_watermark(scope[0], scope[2], scope[3]), row.id)
        acp_clear.assert_awaited_once_with(key, cancel=False)
        send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    async def assert_group_command_file_replay(self, text, effect, send):
        events = [group_event(text, milky_file(), seq=seq) for seq in (731, 731, 732)]
        counts = []
        for event in events:
            await nb_message.handle_event(self.bot, event)
            counts.append((effect.call_count, send.await_count))
        self.assertEqual(
            message_perception._peek_event_db_id('milky', events[1]),
            message_perception._DUPLICATE_FILE_EVENT,
        )
        self.assertEqual(sorted(row.qq_message_id for row in self.store.get_recent('milky', '1000000121', 10)),
                         ['731', '732'])
        self.dispatch.assert_not_awaited()
        self.assertEqual(counts, [(1, 1), (1, 1), (2, 2)])

    async def test_real_stop_file_replay_does_not_cancel_again(self):
        session, send = self.install_command_matchers(commands.stop_command, admin=True)
        cancel = AsyncMock(return_value=True)
        self.enterContext(patch.object(commands.acp_client, 'cancel_acp', cancel))
        await self.assert_group_command_file_replay(command_segment('stop'), cancel, send)
        key = session.get_session_key('milky', False, str(PEER), '1000000121')
        self.assertEqual(cancel.await_args_list, [call(key), call(key)])

    async def test_real_reload_config_file_replay_does_not_reload_again(self):
        _, send = self.install_command_matchers(commands.reload_config_command, admin=True)
        reload_config = Mock(return_value=Mock(ok=True, reloaded=2, message='fixture reload'))
        stickers = Mock()
        stickers.reload.return_value = 0
        self.enterContext(patch.object(commands, 'reload_runtime_config', reload_config))
        self.enterContext(patch.object(commands, 'default_sticker_library', lambda: stickers))
        await self.assert_group_command_file_replay(command_segment('reload-config'), reload_config, send)
        self.assertEqual(stickers.reload.call_count, 2)

    async def test_real_allow_file_replay_cannot_retry_live_request(self):
        _, send = self.install_command_matchers(commands.allow_command, admin=True)
        self.enterContext(patch.object(approvals, '_pending', {}))
        token = 'acp-' + '0' * 32  # Synthetic exact-token correlation fixture.
        entry = approvals.add_pending(
            run_id=token, request_id=token, adapter='milky', scope_desc='fixture',
            command='fixture action', choices=['once'],
        )
        # A transient failure leaves the request live. Only a new command may retry it.
        respond = AsyncMock(side_effect=[(False, 'fixture failure'), (True, 'once')])
        self.enterContext(patch.object(commands.acp_client, 'respond_approval', respond))
        await self.assert_group_command_file_replay(command_segment('allow', f'#{entry.approval_id}'), respond, send)
        expected = call(run_id=token, choice='once', request_id=token)
        self.assertEqual(respond.await_args_list, [expected, expected])
        self.assertIsNone(approvals.peek_acp_permission(token))

    async def test_real_stop_still_requires_admin_and_allowed_group(self):
        for admin, allowed in [(False, True), (True, False)]:
            with self.subTest(admin=admin, allowed=allowed):
                _, send = self.install_command_matchers(commands.stop_command, admin=admin, group_allowed=allowed)
                cancel = AsyncMock(return_value=True)
                with patch.object(commands.acp_client, 'cancel_acp', cancel):
                    await nb_message.handle_event(self.bot, group_event(command_segment('stop'), milky_file()))
                cancel.assert_not_awaited()
                send.assert_not_awaited()
        self.dispatch.assert_not_awaited()

    async def test_real_stop_without_duplicate_file_receipt_still_runs(self):
        _, send = self.install_command_matchers(commands.stop_command, admin=True)
        cancel = AsyncMock(return_value=True)
        self.enterContext(patch.object(commands.acp_client, 'cancel_acp', cancel))
        text = command_segment('stop')
        with patch.object(mcp, 'message_buffer', None):
            event = group_event(text, milky_file())
            await nb_message.handle_event(self.bot, event)
            self.assertIsNone(message_perception._peek_event_db_id('milky', event))
        cancel.assert_awaited_once()
        send.assert_awaited_once()

        # Distinct text messages can reuse a platform seq; it is not proof of replay.
        for count in (2, 3):
            event = group_event(text, seq=732, sent_at=1700000000 + count)
            await nb_message.handle_event(self.bot, event)
            self.assertGreater(message_perception._peek_event_db_id('milky', event), 0)
            self.assertEqual((cancel.await_count, send.await_count), (count, count))

        bot = OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF))
        other = OneBotGroupMessageEvent.model_validate({
            'post_type': 'message', 'message_type': 'group', 'sub_type': 'normal', 'time': 1700000000,
            'self_id': SELF, 'user_id': PEER, 'group_id': 1000000121, 'message_id': 731,
            'raw_message': commands._display_cmd('stop'), 'font': 0,
            'sender': {'user_id': PEER, 'nickname': '合成用户'}, 'message': [text],
        })
        await nb_message.handle_event(bot, other)
        self.assertEqual((cancel.await_count, send.await_count), (4, 4))
        self.dispatch.assert_not_awaited()


class CommandReplayMatrixTests(unittest.IsolatedAsyncioTestCase):
    """Run both adapters through the same command and permission fixtures."""

    GROUP = 1000000121

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = MessageStore(root / 'messages.db')
        self.addCleanup(self.store.close)
        self.bots = {
            'onebotv11': OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF)),
            'milky': Bot(Adapter(nonebot.get_driver()), str(SELF), ClientInfo()),
        }
        self.session = SessionManager()
        self.inflight = InflightRegistry()
        self.send = AsyncMock()
        self.dispatch = AsyncMock()
        self.chat_config = parse_chat_config({'reply_debounce_sec': 0, 'private_trigger': 'allowlist'})
        self.lists = UserLists(
            admin_users={f'{adapter}:{PEER}' for adapter in self.bots},
            allow_users={f'{adapter}:{PEER}' for adapter in self.bots},
            allow_groups={f'{adapter}:{self.GROUP}' for adapter in self.bots},
        )
        matchers = {
            1: [message_perception.perception_message],
            88: [commands.clear_command, commands.stop_command, commands.status_command,
                 commands.reload_config_command, commands.allow_command, commands.deny_command, commands.help_command],
            98: [message.receive_message],
        }
        for obj, name, value in [
            (nb_message, 'matchers', matchers),
            (mcp, 'message_buffer', MessageBuffer(store=self.store, fetcher=Mock())),
            (mcp, 'message_store', self.store),
            (mcp, 'bot_registry', BotRegistry()),
            (mcp, 'active_sessions', ActiveSessionManager()),
            (mcp, 'inflight', self.inflight),
            (commands, 'session_manager', self.session),
            (message, 'session_manager', self.session),
            (commands, 'load_user_lists', lambda: self.lists),
            (utils, 'load_user_lists', lambda: self.lists),
            (utils, 'load_chat_config', lambda: self.chat_config),
            (message, 'load_chat_config', lambda: self.chat_config),
            (message, '_dispatch_chat', self.dispatch),
            (UniMessage, 'send', self.send),
            (approvals, '_pending', {}),
            (message_perception, '_event_db_id_cache', {}),
            (platform_compat, '_seen', {}),
        ]:
            self.enterContext(patch.object(obj, name, value))
        for bot in self.bots.values():
            self.enterContext(patch.object(bot, '_call', AsyncMock(side_effect=AssertionError('unexpected API call'))))

    def event(self, adapter, private, text, seq=731, *, group=GROUP, user=PEER, self_id=SELF, file=True):
        if adapter == 'milky':
            # force_whitespace=True also requires a separator before a file segment.
            segment = {'type': 'text', 'data': {'text': text + (' ' if file else '')}}
            segments = (segment, milky_file()) if file else (segment,)
            if private:
                return friend_event(*segments, seq=seq, peer=user)
            return group_event(*segments, seq=seq, group=group)
        segment = {'type': 'text', 'data': {'text': text}}
        cls = PrivateMessageEvent if private else OneBotGroupMessageEvent
        return cls.model_validate({
            'post_type': 'message', 'message_type': 'private' if private else 'group',
            'sub_type': 'friend' if private else 'normal', 'time': 1700000000,
            'self_id': self_id, 'user_id': user, 'message_id': seq,
            'raw_message': text, 'font': 0, 'sender': {'user_id': user, 'nickname': '合成用户'},
            'message': [segment], **({} if private else {'group_id': group}),
        })

    async def deliver(self, adapter, event, *, bot=None):
        await nb_message.handle_event(bot or self.bots[adapter], event)

    def wire(self, adapter, private, text, seq=731, *, group=GROUP, user=PEER, self_id=SELF,
             mention=False, sent_at=1700000000):
        segments = [{'type': 'text', 'data': {'text': text}}]
        if adapter == 'milky':
            if mention:
                segments.insert(0, {'type': 'mention', 'data': {'user_id': self_id}})
            return json.dumps({
                'event_type': 'message_receive', 'time': 1700000000, 'self_id': self_id,
                'data': {'message_scene': 'friend' if private else 'group',
                         'peer_id': user if private else group, 'sender_id': user,
                         'message_seq': seq, 'time': sent_at, 'segments': segments},
            })
        if mention:
            segments.insert(0, {'type': 'at', 'data': {'qq': str(self_id)}})
        return json.dumps({
            'post_type': 'message', 'message_type': 'private' if private else 'group',
            'sub_type': 'friend' if private else 'normal', 'time': sent_at,
            'self_id': self_id, 'user_id': user, 'message_id': seq, 'raw_message': text,
            'font': 0, 'sender': {'user_id': user, 'nickname': '合成用户'},
            'message': segments, **({} if private else {'group_id': group}),
        })

    def parse_wire(self, bot, payload):
        event = bot.adapter.json_to_event(json.loads(payload))
        self.assertIsNotNone(event, 'real adapter must parse the synthetic payload')
        return event

    async def deliver_wire(self, bot, payload):
        event = self.parse_wire(bot, payload)
        await bot.handle_event(event)
        return event

    def scope(self, adapter, private, *, group=GROUP, user=PEER):
        return (adapter, private, str(user), None if private else str(group))

    def rows(self, scope):
        adapter, private, user, group = scope
        return self.store.get_recent(adapter, group, 10, owner_user_id=user if private else None)

    def effect(self, command, adapter):
        args = ''
        verify = lambda _: None
        if command in ('clear', 'stop'):
            api = 'clear_acp_session' if command == 'clear' else 'cancel_acp'
            mock = AsyncMock(return_value=True)
            self.enterContext(patch.object(commands.acp_client, api, mock))
        elif command == 'acp-status':
            mock = Mock(wraps=commands.build_status_lines)
            self.enterContext(patch.object(commands, 'build_status_lines', mock))
        elif command == 'reload-config':
            mock = Mock(return_value=Mock(ok=True, reloaded=2, message='fixture reload'))
            stickers = Mock()
            stickers.reload.return_value = 0
            self.enterContext(patch.object(commands, 'reload_runtime_config', mock))
            self.enterContext(patch.object(commands, 'default_sticker_library', lambda: stickers))
            verify = lambda n: self.assertEqual(stickers.reload.call_count, n)
        else:
            token = 'acp-' + '1' * 32
            entry = approvals.add_pending(
                run_id=token, request_id=token, adapter=adapter, scope_desc='fixture',
                command='fixture action', choices=['once', 'deny'],
            )
            args = f' #{entry.approval_id}'
            expected_choice = 'once' if command == 'allow' else 'deny'
            # An unsuccessful attempt leaves a live request, so ACK/removal
            # cannot by itself hide a duplicate attempt during the replay.
            mock = AsyncMock(side_effect=[(False, 'fixture failure'), (True, expected_choice)])
            self.enterContext(patch.object(commands.acp_client, 'respond_approval', mock))

            def verify(n):
                self.assertEqual(mock.await_args_list, [call(run_id=token, choice=expected_choice, request_id=token)] * n)
                self.assertEqual(approvals.peek_acp_permission(token) is not None, n < 2)
        return commands._display_cmd(command) + args, mock, verify

    async def assert_replay(self, adapter, private, command, *, wire=False):
        text, effect, verify = self.effect(command, adapter)
        scope = self.scope(adapter, private)
        initial = self.session.get_session_key(*scope)
        bot = self.bots[adapter]
        if wire:
            payload = self.wire(adapter, private, text)
            original = await self.deliver_wire(bot, payload)
        else:
            original = self.event(adapter, private, text)
            await self.deliver(adapter, original)
        first, = self.rows(scope)
        first_key = self.session.get_session_key(*scope)

        def check(n, row, key, keys):
            invocations = effect.await_count if isinstance(effect, AsyncMock) else effect.call_count
            self.assertEqual((invocations, self.send.await_count), (n, n))
            self.assertEqual(self.session.get_session_key(*scope), key)
            self.assertEqual(self.session.get_delivery_generation(*scope), n if command == 'clear' else 0)
            self.assertEqual(self.session.get_push_watermark(adapter, scope[2], scope[3]),
                             row.id if command == 'clear' and not private else None)
            if command == 'clear':
                self.assertEqual(effect.await_args_list, [call(old, cancel=True) for old in keys])
            elif command == 'stop':
                self.assertEqual(effect.await_args_list, [call(initial)] * n)
            verify(n)
            self.dispatch.assert_not_awaited()

        self.assertEqual(first.qq_message_id, '731')
        self.assertEqual(first_key != initial, command == 'clear')
        check(1, first, first_key, [initial])
        if wire:
            replay = await self.deliver_wire(bot, payload)
            self.assertIsNot(replay, original)
            check(1, first, first_key, [initial])
            self.assertEqual([r.id for r in self.rows(scope)], [first.id])
            await self.deliver_wire(bot, self.wire(adapter, private, text, 732))
        else:
            for replay in (original, self.event(adapter, private, text)):
                await self.deliver(adapter, replay)
                check(1, first, first_key, [initial])
                self.assertEqual([r.id for r in self.rows(scope)], [first.id])
            await self.deliver(adapter, self.event(adapter, private, text, 732))
        by_id = {row.qq_message_id: row for row in self.rows(scope)}
        self.assertEqual(set(by_id), {'731', '732'})
        self.assertEqual(len(self.rows(scope)), 2)
        latest = self.session.get_session_key(*scope)
        self.assertEqual(latest != first_key, command == 'clear')
        self.assertEqual(by_id['731'].id, first.id)
        self.assertGreater(by_id['732'].id, first.id)
        check(2, by_id['732'], latest, [initial, first_key])

    async def test_onebot_group_clear(self):
        await self.assert_replay('onebotv11', False, 'clear')

    async def test_onebot_private_clear(self):
        await self.assert_replay('onebotv11', True, 'clear')

    async def test_onebot_group_stop(self):
        await self.assert_replay('onebotv11', False, 'stop')

    async def test_onebot_private_stop(self):
        await self.assert_replay('onebotv11', True, 'stop')

    async def test_onebot_group_reload_config(self):
        await self.assert_replay('onebotv11', False, 'reload-config')

    async def test_onebot_private_reload_config(self):
        await self.assert_replay('onebotv11', True, 'reload-config')

    async def test_onebot_group_allow(self):
        await self.assert_replay('onebotv11', False, 'allow')

    async def test_onebot_private_allow(self):
        await self.assert_replay('onebotv11', True, 'allow')

    async def test_milky_group_clear(self):
        await self.assert_replay('milky', False, 'clear')

    async def test_milky_private_clear(self):
        await self.assert_replay('milky', True, 'clear')

    async def test_milky_group_stop(self):
        await self.assert_replay('milky', False, 'stop')

    async def test_milky_private_stop(self):
        await self.assert_replay('milky', True, 'stop')

    async def test_milky_group_reload_config(self):
        await self.assert_replay('milky', False, 'reload-config')

    async def test_milky_private_reload_config(self):
        await self.assert_replay('milky', True, 'reload-config')

    async def test_milky_group_allow(self):
        await self.assert_replay('milky', False, 'allow')

    async def test_milky_private_allow(self):
        await self.assert_replay('milky', True, 'allow')

    async def assert_clear_without_receipt(self, adapter):
        text, effect, _ = self.effect('clear', adapter)
        scope = self.scope(adapter, False)
        old_key = self.session.get_session_key(*scope)
        event = self.event(adapter, False, text)
        with patch.object(mcp, 'message_buffer', None):
            await self.deliver(adapter, event)
            await self.deliver(adapter, event)
        self.assertEqual(self.rows(scope), [])
        self.assertEqual(self.session.get_delivery_generation(*scope), 1)
        self.assertIsNone(self.session.get_push_watermark(adapter, scope[2], scope[3]))
        effect.assert_awaited_once_with(old_key, cancel=True)
        self.send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    async def test_onebot_group_clear_without_receipt_still_rotates(self):
        await self.assert_clear_without_receipt('onebotv11')

    async def test_milky_group_clear_without_receipt_still_rotates(self):
        await self.assert_clear_without_receipt('milky')

    async def test_onebot_same_id_in_distinct_delivery_scopes(self):
        adapter = 'onebotv11'
        text, effect, _ = self.effect('clear', adapter)
        group = self.GROUP + 1
        self.lists.allow_groups.add(f'{adapter}:{group}')
        other_bot = OneBot(OneBotAdapter(nonebot.get_driver()), str(SELF + 1))
        for private, gid, bot in ((False, self.GROUP, None), (False, group, None),
                                  (True, self.GROUP, None), (False, self.GROUP, other_bot)):
            event = self.event(adapter, private, text, group=gid, self_id=int(bot.self_id) if bot else SELF)
            scope = self.scope(adapter, private, group=gid)
            generation = self.session.get_delivery_generation(*scope)
            await self.deliver(adapter, event, bot=bot)
            self.assertEqual(self.session.get_delivery_generation(*scope), generation + 1)
            if not private:
                self.assertEqual(self.session.get_push_watermark(adapter, scope[2], scope[3]),
                                 max(row.id for row in self.rows(scope)))
            await self.deliver(adapter, event, bot=bot)
            self.assertEqual(self.session.get_delivery_generation(*scope), generation + 1)
        self.assertEqual((effect.await_count, self.send.await_count), (4, 4))
        self.assertEqual(len(self.rows(self.scope(adapter, False))), 2)
        self.dispatch.assert_not_awaited()

    async def assert_ordinary_text(self, adapter):
        scope = self.scope(adapter, True)
        text = 'ordinary synthetic text'
        first = self.event(adapter, True, text, file=False)
        for event in (first, first, self.event(adapter, True, text, 732, file=False)):
            await self.deliver(adapter, event)
        rows = {row.qq_message_id: row for row in self.rows(scope)}
        self.assertEqual(len(self.rows(scope)), 2)
        self.assertEqual(set(rows), {'731', '732'})
        self.assertEqual(self.dispatch.await_count, 2)
        for seq, invocation in zip(('731', '732'), self.dispatch.await_args_list, strict=True):
            fragment, = invocation.kwargs['fragments']
            self.assertEqual((fragment.id, fragment.qq_message_id, fragment.content), (rows[seq].id, seq, text))
        self.send.assert_not_awaited()

    async def test_onebot_ordinary_text_uses_own_row_and_new_ids_dispatch(self):
        await self.assert_ordinary_text('onebotv11')

    async def test_milky_ordinary_text_uses_own_row_and_new_ids_dispatch(self):
        await self.assert_ordinary_text('milky')

    async def assert_plain_command(self, adapter):
        text, effect, _ = self.effect('stop', adapter)
        first = self.event(adapter, False, text, file=False)
        for event, count in ((first, 1), (first, 1), (self.event(adapter, False, text, 732, file=False), 2)):
            await self.deliver(adapter, event)
            self.assertEqual((effect.await_count, self.send.await_count), (count, count))
        self.assertEqual(len(self.rows(self.scope(adapter, False))), 2)
        self.dispatch.assert_not_awaited()

    async def test_onebot_plain_stop_same_event(self):
        await self.assert_plain_command('onebotv11')

    async def test_milky_plain_stop_same_event(self):
        await self.assert_plain_command('milky')

    async def assert_permission_controls(self, adapter, private):
        scope = self.scope(adapter, private)
        denied_scope = {'user': PEER + 1} if private else {'group': self.GROUP + 1}
        denied = self.event(adapter, private, 'fixture', **denied_scope)
        self.assertFalse(utils.check_isolation(denied, get_target(denied, self.bots[adapter])))
        for index, command in enumerate(('clear', 'stop', 'acp-status', 'reload-config', 'allow', 'deny')):
            with self.subTest(command=command):
                text, effect, _ = self.effect(command, adapter)

                for _ in range(2):
                    await self.deliver(adapter, self.event(adapter, private, text, 750 + index, **denied_scope))
                effect.assert_not_called()
                self.send.assert_not_awaited()
                self.assertEqual(self.session.get_delivery_generation(*self.scope(adapter, private, **denied_scope)), 0)

                # OneBot and Milky share the canonical QQ user domain.
                event = self.event(adapter, private, text, 760 + index)
                with patch.object(self, 'lists', replace(self.lists, admin_users=set())):
                    for _ in range(2):
                        await self.deliver(adapter, event)
                if command == 'clear':
                    actual_replies = self.send.await_count
                    self.send.reset_mock()
                    effect.assert_awaited_once()
                    self.assertEqual(effect.await_args.kwargs, {'cancel': private})
                    self.assertEqual(self.session.get_delivery_generation(*scope), 1)
                    self.assertEqual(actual_replies, 1)
                else:
                    effect.assert_not_called()
                    self.send.assert_not_awaited()
        self.dispatch.assert_not_awaited()

    async def test_onebot_group_permission_controls(self):
        await self.assert_permission_controls('onebotv11', False)

    async def test_onebot_private_permission_controls(self):
        await self.assert_permission_controls('onebotv11', True)

    async def test_milky_group_permission_controls(self):
        await self.assert_permission_controls('milky', False)

    async def test_milky_private_permission_controls(self):
        await self.assert_permission_controls('milky', True)

    async def assert_concurrent_clear(self, adapter):
        text, effect, _ = self.effect('clear', adapter)
        scope = self.scope(adapter, False)
        initial = self.session.get_session_key(*scope)
        first = self.event(adapter, False, text)
        await asyncio.gather(*(self.deliver(adapter, event) for event in (
            first, first, self.event(adapter, False, text),
        )))
        rows = self.rows(scope)
        self.assertEqual(len(rows), 1)
        row, = rows
        self.assertEqual(self.session.get_delivery_generation(*scope), 1)
        self.assertEqual(self.session.get_push_watermark(adapter, scope[2], scope[3]), row.id)
        effect.assert_awaited_once_with(initial, cancel=True)
        self.send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    async def test_onebot_concurrent_group_clear(self):
        await self.assert_concurrent_clear('onebotv11')

    async def test_milky_concurrent_group_clear(self):
        await self.assert_concurrent_clear('milky')

    async def assert_help_alias(self, adapter):
        for name, seq, replies in (('帮助', 731, 1), ('帮助', 731, 1), ('help', 732, 2)):
            event = self.event(adapter, True, commands._display_cmd(name), seq)
            await self.deliver(adapter, event)
            self.assertEqual(self.send.await_count, replies)
        self.assertEqual(len(self.rows(self.scope(adapter, True))), 2)
        self.dispatch.assert_not_awaited()

    async def test_onebot_help_alias_shares_gate(self):
        await self.assert_help_alias('onebotv11')

    async def test_milky_help_alias_shares_gate(self):
        await self.assert_help_alias('milky')

    async def assert_wire_ordinary_text(self, adapter, private):
        scope = self.scope(adapter, private)
        bot = self.bots[adapter]
        text = 'ordinary synthetic text'
        first = self.wire(adapter, private, text, mention=not private)
        new = self.wire(adapter, private, text, 732, mention=not private)
        for payload, seqs in ((first, ['731']), (first, ['731']), (new, ['731', '732'])):
            await self.deliver_wire(bot, payload)
            rows = sorted(self.rows(scope), key=lambda row: row.id)
            self.assertEqual([row.qq_message_id for row in rows], seqs)
            self.assertEqual(self.dispatch.await_count, len(seqs))
            for row, invocation in zip(rows, self.dispatch.await_args_list, strict=True):
                fragment, = invocation.kwargs['fragments']
                self.assertEqual((fragment.id, fragment.qq_message_id), (row.id, row.qq_message_id))
                self.assertIn(text, fragment.content)
        self.send.assert_not_awaited()

    async def assert_wire_scopes(self, adapter):
        text, effect, _ = self.effect('clear', adapter)
        group = self.GROUP + 1
        user = PEER + 1
        self.lists.allow_groups.add(f'{adapter}:{group}')
        self.lists.allow_users.add(f'{adapter}:{user}')
        bot = self.bots[adapter]
        other = Bot(bot.adapter, str(SELF + 1), ClientInfo()) if adapter == 'milky' else OneBot(
            bot.adapter, str(SELF + 1)
        )
        for n, (receiver, private, gid, sender) in enumerate((
            (bot, False, self.GROUP, PEER), (bot, False, group, PEER),
            (bot, True, self.GROUP, PEER), (bot, True, self.GROUP, user),
            (other, False, self.GROUP, PEER),
        ), 1):
            scope = self.scope(adapter, private, group=gid, user=sender)
            before = self.session.get_delivery_generation(*scope)
            payload = self.wire(adapter, private, text, group=gid, user=sender, self_id=int(receiver.self_id))
            for _ in range(2):
                await self.deliver_wire(receiver, payload)
                self.assertEqual(self.session.get_delivery_generation(*scope), before + 1)
                self.assertEqual((effect.await_count, self.send.await_count), (n, n))
                if not private:
                    self.assertEqual(self.session.get_push_watermark(adapter, scope[2], scope[3]),
                                     max(row.id for row in self.rows(scope)))
        self.dispatch.assert_not_awaited()

    async def assert_wire_clear_without_receipt(self, adapter):
        text, effect, _ = self.effect('clear', adapter)
        scope = self.scope(adapter, False)
        old_key = self.session.get_session_key(*scope)
        payload = self.wire(adapter, False, text)
        with patch.object(mcp, 'message_buffer', None):
            for _ in range(2):
                await self.deliver_wire(self.bots[adapter], payload)
        self.assertEqual(self.rows(scope), [])
        self.assertEqual(self.session.get_delivery_generation(*scope), 1)
        self.assertIsNone(self.session.get_push_watermark(adapter, scope[2], scope[3]))
        effect.assert_awaited_once_with(old_key, cancel=True)
        self.send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    async def assert_wire_concurrent_clear(self, adapter):
        text, effect, _ = self.effect('clear', adapter)
        scope = self.scope(adapter, False)
        initial = self.session.get_session_key(*scope)
        payload = self.wire(adapter, False, text)
        bot = self.bots[adapter]
        original, replay, later = [self.parse_wire(bot, payload) for _ in range(3)]
        stored, release = asyncio.Event(), asyncio.Event()

        async def park_original():
            if current_event.get() is original:
                stored.set()
                await release.wait()

        # Force the Event that writes the row to differ from the Event that
        # wins the command claim, with both real matchers still in order.
        nb_message.matchers[2] = []
        with patch('nonebot.internal.matcher.matcher.matchers', nb_message.matchers):
            Matcher.new('message', priority=2, handlers=[park_original])
        pending = asyncio.create_task(bot.handle_event(original))
        try:
            await asyncio.wait_for(stored.wait(), timeout=5)
            await bot.handle_event(replay)
            self.assertEqual(effect.await_count, 1)
        finally:
            release.set()
            await pending
        await bot.handle_event(later)
        rows = self.rows(scope)
        self.assertEqual(len(rows), 1)
        row, = rows
        self.assertEqual(self.session.get_delivery_generation(*scope), 1)
        self.assertEqual(self.session.get_push_watermark(adapter, scope[2], scope[3]), row.id)
        effect.assert_awaited_once_with(initial, cancel=True)
        self.send.assert_awaited_once()
        self.dispatch.assert_not_awaited()

    def wire_with_quote(self, adapter, private, text, seq=731, *, mention=False):
        payload = json.loads(self.wire(adapter, private, text, seq, mention=mention))
        quote = [{'type': 'text', 'data': {'text': 'synthetic quoted text'}}]
        if adapter == 'milky':
            body = payload['data']
            looked_up = {
                'message_scene': body['message_scene'], 'peer_id': body['peer_id'],
                'sender_id': SELF, 'message_seq': 700, 'time': 1699999999, 'segments': quote,
            }
            body['segments'].insert(int(mention), {'type': 'reply', 'data': looked_up})
            return json.dumps(payload), '_call', {'message': looked_up}
        payload['message'].insert(int(mention), {'type': 'reply', 'data': {'id': '700'}})
        lookup = {'time': 1699999999, 'message_type': payload['message_type'],
                  'message_id': 700, 'real_id': 700, 'sender': {'user_id': SELF}, 'message': quote}
        return json.dumps(payload), 'call_api', lookup

    async def assert_wire_ordinary_quoted_text(self, adapter, private):
        scope = self.scope(adapter, private)
        bot = self.bots[adapter]
        text = 'ordinary quoted text'
        payload, method, lookup = self.wire_with_quote(adapter, private, text, mention=not private)
        fresh, _, _ = self.wire_with_quote(adapter, private, text, 732, mention=not private)
        with patch.object(bot, method, AsyncMock(return_value=lookup)):
            first = await self.deliver_wire(bot, payload)
            replay = await self.deliver_wire(bot, payload)
            later = await self.deliver_wire(bot, fresh)
        self.assertIsNot(first, replay)
        self.assertTrue(all(event.reply is not None for event in (first, replay, later)))
        rows = sorted(self.rows(scope), key=lambda row: row.id)
        self.assertEqual([row.qq_message_id for row in rows], ['731', '732'])
        self.assertEqual(self.dispatch.await_count, 2)
        for row, invocation in zip(rows, self.dispatch.await_args_list, strict=True):
            fragment, = invocation.kwargs['fragments']
            self.assertEqual((fragment.id, fragment.qq_message_id), (row.id, row.qq_message_id))
            self.assertIn('synthetic quoted text', fragment.content)
            self.assertIn(text, fragment.content)
        self.assertEqual(self.session.get_delivery_generation(*scope), 0)
        self.send.assert_not_awaited()

    async def assert_ignored_chat_does_not_reactivate_on_replay(self, adapter):
        bot = self.bots[adapter]
        scope = self.scope(adapter, False)
        text = 'ordinary synthetic text'
        unaddressed = self.wire(adapter, False, text)
        await self.deliver_wire(bot, unaddressed)
        self.dispatch.assert_not_awaited()
        await self.deliver_wire(bot, self.wire(adapter, False, text, 732, mention=True))
        self.assertTrue(mcp.active_sessions.is_alive_for_trigger(adapter, scope[3], message._now_ms()))
        self.dispatch.assert_awaited_once()
        await self.deliver_wire(bot, unaddressed)
        self.dispatch.assert_awaited_once()
        await self.deliver_wire(bot, self.wire(adapter, False, text, 733))
        self.assertEqual(self.dispatch.await_count, 2)
        self.assertEqual(sorted(row.qq_message_id for row in self.rows(scope)), ['731', '732', '733'])

    async def test_wire_milky_reused_seq_requires_original_message_evidence(self):
        adapter = 'milky'
        bot = self.bots[adapter]
        text, effect, _ = self.effect('clear', adapter)
        scope = self.scope(adapter, False)
        self.lists.admin_users.add(f'{adapter}:{PEER + 1}')
        # These share the bot, group and seq, but the actual messages differ.
        # Milky strips whitespace after @bot, so the first two produce the
        # same matcher text even though their original message segments differ.
        for n, payload in enumerate((
            self.wire(adapter, False, text, mention=True),
            self.wire(adapter, False, ' ' + text, mention=True),
            self.wire(adapter, False, text, mention=True, sent_at=1700000001),
            self.wire(adapter, False, text, mention=True, user=PEER + 1),
        ), 1):
            first = await self.deliver_wire(bot, payload)
            envelope = json.loads(payload)
            envelope['time'] += 1  # Delivery envelope time is not message time.
            await self.deliver_wire(bot, json.dumps(envelope, sort_keys=True))
            self.assertEqual(first.get_plaintext(), text)
            self.assertEqual((effect.await_count, self.send.await_count), (n, n))
            self.assertEqual(len(self.rows(scope)), n)
        self.dispatch.assert_not_awaited()


def _add_wire_case(name, assertion, *params, **options):
    async def case(self):
        await assertion(self, *params, **options)

    setattr(CommandReplayMatrixTests, f'test_wire_{name}', case)


async def _assert_wire_command(case, adapter, private, command):
    await case.assert_replay(adapter, private, command, wire=True)


for _adapter, _protocol in (('onebot', 'onebotv11'), ('milky', 'milky')):
    for _kind, _private in (('group', False), ('private', True)):
        for _command in ('clear', 'stop', 'acp-status', 'reload-config', 'allow', 'deny'):
            _add_wire_case(f'{_adapter}_{_kind}_{_command.replace("-", "_")}',
                           _assert_wire_command, _protocol, _private, _command)
        _add_wire_case(f'{_adapter}_{_kind}_ordinary_text', CommandReplayMatrixTests.assert_wire_ordinary_text,
                       _protocol, _private)
        _add_wire_case(f'{_adapter}_{_kind}_ordinary_quoted_text',
                       CommandReplayMatrixTests.assert_wire_ordinary_quoted_text, _protocol, _private)
    _add_wire_case(f'{_adapter}_scopes', CommandReplayMatrixTests.assert_wire_scopes, _protocol)
    _add_wire_case(f'{_adapter}_without_receipt', CommandReplayMatrixTests.assert_wire_clear_without_receipt, _protocol)
    _add_wire_case(f'{_adapter}_concurrent_clear', CommandReplayMatrixTests.assert_wire_concurrent_clear, _protocol)
    _add_wire_case(f'{_adapter}_ignored_chat_replay',
                   CommandReplayMatrixTests.assert_ignored_chat_does_not_reactivate_on_replay, _protocol)
