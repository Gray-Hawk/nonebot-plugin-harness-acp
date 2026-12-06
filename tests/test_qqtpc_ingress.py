"""Offline ingress contracts with native QQTPC events and model replies."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from tests import test_milky_file_transfer as fixtures
from tests.test_milky_file_transfer import PEER, SELF, friend_event

from nonebot.adapters.milky.event import FriendNudgeEvent, GroupMemberIncreaseEvent, GroupNudgeEvent
from nonebot.adapters.milky.model.message import IncomingMessage
from nonebot.adapters.onebot.v11 import GroupIncreaseNoticeEvent, PokeNotifyEvent
from nonebot.adapters.onebot.v11.event import Reply as OneBotReply
from nonebot_plugin_harness_acp.core import platform_compat, qqtpc_api
from nonebot_plugin_harness_acp import mcp
from nonebot_plugin_harness_acp.core.active_session import AnchorRecord, Participant
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.handlers import message, message_ingress, message_perception, message_turns, notices


def native_friend_reply(sender=PEER):
    return IncomingMessage.model_validate({
        'message_scene': 'friend', 'peer_id': PEER, 'message_seq': 412,
        'sender_id': sender, 'time': 1700000000, 'segments': [],
        'friend': {'user_id': PEER, 'nickname': 'Friend', 'sex': 'unknown',
                   'qid': '', 'remark': '', 'category': {'category_id': 0, 'category_name': ''}},
    })


class QuoteTests(unittest.TestCase):
    def test_milky_reply_sequence_is_a_native_quote_id(self):
        self.assertEqual(platform_compat.reply_message_id(native_friend_reply()), 412)

    def test_bot_authored_friend_quote_does_not_borrow_friend_profile(self):
        event = friend_event({'type': 'text', 'data': {'text': 'follow-up'}})
        event.reply = native_friend_reply(SELF)
        self.assertEqual(message_ingress._extract_replied_sender_label(event), f'我({SELF})')
        event.reply = native_friend_reply()
        self.assertEqual(message_ingress._extract_replied_sender_label(event), f'Friend({PEER})')

    def test_native_quote_author_is_normalized_before_label_policy(self):
        self.assertTrue(hasattr(qqtpc_api, 'reply_author'))
        event = friend_event({'type': 'text', 'data': {'text': 'follow-up'}})
        event.reply = native_friend_reply(SELF)
        author = qqtpc_api.reply_author(event)
        self.assertEqual((author.user_id, author.names, author.is_self), (str(SELF), (), True))
        event.reply = native_friend_reply()
        author = qqtpc_api.reply_author(event)
        self.assertEqual((author.user_id, author.names, author.is_self), (str(PEER), ('Friend',), False))

    def test_onebot_and_official_keep_native_quote_id_and_author_shapes(self):
        onebot = SimpleNamespace(reply=OneBotReply.model_validate({
            'time': 1700000000, 'message_type': 'group', 'message_id': 412, 'real_id': 5, 'message': 'quoted',
            'sender': {'user_id': PEER, 'card': 'Group card', 'nickname': 'Name'},
        }))
        official = SimpleNamespace(reply=SimpleNamespace(msg_idx='qq:412', author=SimpleNamespace(
            member_openid='member-openid', username='Official',
        )))
        for event, message_id, label in ((onebot, 412, f'Group card({PEER})'),
                                         (official, 'qq:412', 'Official(member-openid)')):
            with self.subTest(label=label):
                self.assertEqual(platform_compat.reply_message_id(event.reply), message_id)
                self.assertEqual(message_ingress._extract_replied_sender_label(event), label)


class TriggerReceiptTests(unittest.IsolatedAsyncioTestCase):
    # Reuse the actual adapter and SQLite fixture, without inheriting its tests.
    setUp = fixtures.MilkyFileTransferTests.setUp
    ingest = fixtures.MilkyFileTransferTests.ingest
    private_rows = fixtures.MilkyFileTransferTests.private_rows

    def onebot_private(self):
        bot = fixtures.OneBot(fixtures.OneBotAdapter(fixtures.nonebot.get_driver()), str(SELF))
        event = fixtures.PrivateMessageEvent.model_validate({
            'time': 1700000000, 'self_id': SELF, 'post_type': 'message',
            'message_type': 'private', 'sub_type': 'friend', 'user_id': PEER,
            'message_id': 713, 'message': 'receipt', 'original_message': 'receipt',
            'raw_message': 'receipt', 'font': 0, 'sender': {'user_id': PEER},
        })
        return bot, event

    def busy_queue(self, transport):
        inflight = InflightRegistry()
        key = make_inflight_key(transport, True, str(PEER), None)
        busy = BufferedMessage(ts=1, adapter=transport, group_id=None, user_id=str(PEER),
                               nickname='Busy', content='busy', origin=MessageOrigin.human())
        self.assertEqual(inflight.try_enter(key, busy, is_direct=True, original_msg_id=None,
                                            now_ms=1), 'entered')
        return inflight, key

    async def test_quote_anchor_requires_committed_transport_in_a_shared_group(self):
        group = str(PEER + 1)
        row = BufferedMessage(ts=1, adapter='onebotv11', group_id=group, user_id=str(PEER),
                              nickname='Peer', content='anchor', origin=MessageOrigin.human(),
                              qq_message_id='412')
        self.store.append(row)
        session = mcp.active_sessions.trigger('onebotv11', group, str(PEER), now_ms=1)
        session.anchor_guest = AnchorRecord([Participant(str(PEER), 'Peer', 1)], 'anchor', 1,
                                           m_id=row.id, platform_message_id='412')
        self.assertIs(session, mcp.active_sessions.get('milky', group))
        self.assertIsNone(message_turns._quote_anchor_starter('milky', group, 412))
        self.assertEqual(message_turns._quote_anchor_starter('onebotv11', group, 412), str(PEER))

    async def test_queue_parent_is_admitted_row_not_first_render_fragment(self):
        for transport in ('milky', 'onebotv11'):
            with self.subTest(transport=transport):
                if transport == 'milky':
                    bot = self.bot
                    event = friend_event({'type': 'text', 'data': {'text': 'receipt'}})
                else:
                    bot, event = self.onebot_private()
                inflight, key = self.busy_queue(transport)
                await self.ingest(event, bot=bot, trigger=False)
                admitted = next(row for row in self.store.get_recent(transport, None, 10, owner_user_id=str(PEER))
                                if row.adapter == transport)

                async def dispatch(**payload):
                    payload['fragments'].insert(0, SimpleNamespace(id=4321))
                    await message_turns._dispatch_chat(**payload)

                with patch.object(message, '_dispatch_chat', dispatch), patch.object(mcp, 'inflight', inflight):
                    await self.ingest(event, bot=bot, perceive=False)
                pending = inflight.pop_next_pending(key, after_ts=1)
                self.assertIsNotNone(pending)
                self.assertEqual(pending.msg.id, admitted.id)
                self.assertEqual([fragment.id for fragment in pending.fragments], [4321, admitted.id])


def native_pokes():
    yield 'onebotv11', PokeNotifyEvent.model_validate({
        'time': 1700000000, 'self_id': SELF, 'post_type': 'notice', 'notice_type': 'notify',
        'sub_type': 'poke', 'user_id': PEER, 'target_id': SELF,
    })
    yield 'milky', FriendNudgeEvent.model_validate({
        'time': 1700000000, 'self_id': SELF,
        'data': {'user_id': PEER, 'is_self_send': False, 'is_self_receive': True,
                 'display_action': '', 'display_suffix': '', 'display_action_img_url': ''},
    })


def native_group_pokes(*, sender=PEER, receiver=SELF):
    group = PEER + 1
    yield 'onebotv11', PokeNotifyEvent.model_validate({
        'time': 1700000000, 'self_id': SELF, 'post_type': 'notice', 'notice_type': 'notify',
        'sub_type': 'poke', 'group_id': group, 'user_id': sender, 'target_id': receiver,
    })
    yield 'milky', GroupNudgeEvent.model_validate({
        'time': 1700000000, 'self_id': SELF,
        'data': {'group_id': group, 'sender_id': sender, 'receiver_id': receiver,
                 'display_action': '', 'display_suffix': '', 'display_action_img_url': ''},
    })


class NoticeTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_pokes_decode_into_same_semantic_notice_and_route_once(self):
        self.assertTrue(hasattr(qqtpc_api, 'decode_notice'))
        decoded = []
        for transport, event in (*native_pokes(), *native_group_pokes()):
            with self.subTest(transport=transport):
                bot = SimpleNamespace(adapter=transport, self_id=str(SELF))
                decoded.append(qqtpc_api.decode_notice(bot, event))
                with patch.object(notices, 'check_isolation', return_value=True), \
                     patch.object(notices, '_resolve_nickname', AsyncMock(return_value='Peer')), \
                     patch.object(notices, 'route_synthesized_input', AsyncMock()) as route:
                    await notices.dispatch(bot, event)
                route.assert_awaited_once()
                payload = route.await_args.kwargs
                self.assertEqual((payload['adapter_name'], payload['text']),
                                 (transport, f'[poke] Peer({PEER}) 戳了你一下'))
                self.assertTrue(payload['allow_passive'])
        self.assertEqual(decoded, [qqtpc_api.PokeNotice(str(PEER), None)] * 2
                         + [qqtpc_api.PokeNotice(str(PEER), str(PEER + 1))] * 2)

    async def test_poke_rejects_self_nonrecipient_and_isolated_events(self):
        for sender, receiver, allowed in ((SELF, SELF, True), (PEER, PEER, True), (PEER, SELF, False)):
            for transport, event in native_group_pokes(sender=sender, receiver=receiver):
                with self.subTest(transport=transport, sender=sender, receiver=receiver, allowed=allowed), \
                     patch.object(notices, 'check_isolation', return_value=allowed), \
                     patch.object(notices, '_resolve_nickname', AsyncMock()) as name, \
                     patch.object(notices, 'route_synthesized_input', AsyncMock()) as route:
                    await notices.dispatch(SimpleNamespace(adapter=transport, self_id=str(SELF)), event)
                    name.assert_not_awaited()
                    route.assert_not_awaited()

    async def test_only_onebot_join_has_greet_semantics(self):
        group = PEER + 1
        onebot = GroupIncreaseNoticeEvent.model_validate({
            'time': 1700000000, 'self_id': SELF, 'post_type': 'notice', 'notice_type': 'group_increase',
            'sub_type': 'approve', 'user_id': PEER, 'operator_id': SELF, 'group_id': group,
        })
        milky = GroupMemberIncreaseEvent.model_validate({
            'time': 1700000000, 'self_id': SELF,
            'data': {'group_id': group, 'user_id': PEER, 'operator_id': SELF, 'invitor_id': None},
        })
        for transport, event, should_greet in (('onebotv11', onebot, True), ('milky', milky, False)):
            with self.subTest(transport=transport), \
                 patch.object(notices, 'load_chat_config', return_value=SimpleNamespace(greet_on_join=True)), \
                 patch.object(notices, 'check_isolation', return_value=True), \
                 patch.object(notices, '_resolve_nickname', AsyncMock(return_value='Peer')), \
                 patch.object(notices, 'route_synthesized_input', AsyncMock()) as route:
                await notices.dispatch(SimpleNamespace(adapter=transport, self_id=str(SELF)), event)
                if should_greet:
                    route.assert_awaited_once()
                    self.assertFalse(route.await_args.kwargs['allow_passive'])
                else:
                    route.assert_not_awaited()


class DeliveryIdentityTests(unittest.TestCase):
    def test_wire_receipt_ignores_envelope_time_but_not_original_segment_order(self):
        self.assertTrue(hasattr(qqtpc_api, 'delivery_identity'))
        bot = SimpleNamespace(adapter='milky', self_id=str(SELF))
        target = SimpleNamespace(adapter='milky', private=True, id=str(PEER))
        words = [{'type': 'text', 'data': {'text': text}} for text in ('one', 'two')]
        accepted, retry, changed = (friend_event(*words), friend_event(*words), friend_event(*reversed(words)))
        retry.time += 1
        retry.message.pop()
        first = qqtpc_api.delivery_identity(bot, accepted, target)
        second = qqtpc_api.delivery_identity(bot, retry, target)
        other = qqtpc_api.delivery_identity(bot, changed, target)
        self.assertIsNotNone(first.delivery_id)
        self.assertEqual(first.delivery_id, second.delivery_id)
        self.assertNotEqual(first.delivery_id, other.delivery_id)
        self.assertIs(first.exact_event, accepted)
        self.assertIs(second.exact_event, retry)

    def test_bind_attachment_has_storage_identity_even_without_hash(self):
        self.assertTrue(hasattr(qqtpc_api, 'bind_attachment'))
        event = friend_event(fixtures.milky_file())
        bot = SimpleNamespace(adapter='milky', self_id=str(SELF))
        target = SimpleNamespace(adapter='milky', private=True, id=str(PEER))
        identity = qqtpc_api.delivery_identity(bot, event, target)
        entry = {'kind': 'file', 'file_id': fixtures.FILE_ID, 'name': fixtures.NAME,
                 'size': fixtures.SIZE, 'url': None, 'qq_message_id': None, 'milky_file_hash': None}
        persistent = qqtpc_api.bind_attachment(entry, bot=bot, message_id=identity.message_id)
        self.assertIsNotNone(persistent)
        self.assertEqual(entry, {'kind': 'file', 'file_id': fixtures.FILE_ID, 'name': fixtures.NAME,
                                 'size': fixtures.SIZE, 'url': None, 'qq_message_id': '713',
                                 'milky_file_hash': None, 'milky_bot_id': str(SELF)})
