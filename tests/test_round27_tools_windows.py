"""recall_message / list_active_sessions / 活跃窗口 / 表情抽取的回归护栏（round-27）。

这些是隔离报告里“零单测”的工具与窗口语义：本文件按真实实现跑通本地拒绝、
平台拒绝、结果未知、成功四态，以及 TTL、租约、范围过滤与多适配器展示。
不连平台、不发网络：bot、注册表、缓冲与平台 API 全部是本地替身。
"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.core import platform_compat, qqtpc_api, user_lists
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.mcp.tools import list_active_sessions as active_tool
from nonebot_plugin_harness_acp.mcp.tools import recall_message as recall_tool


class FakeActionFailed(Exception):
    pass


class FakeNetworkError(Exception):
    pass


def run(coro):
    return asyncio.run(coro)


def group_registry(entry):
    return SimpleNamespace(get=lambda adapter, scope, group_id: entry,
                           known=lambda: [])


def alive_sessions():
    return SimpleNamespace(is_alive_for_trigger=lambda adapter, group_id, now: True,
                           is_alive_with_lease=lambda adapter, group_id, now: True,
                           list=lambda adapter=None: [],
                           lease_count=lambda adapter, group_id: 0)


def buffer_with(target):
    calls = []

    def get_reply_target(adapter, group_id, message_id, *, owner_user_id=None):
        calls.append((adapter, group_id, message_id, owner_user_id))
        return target
    return SimpleNamespace(get_reply_target=get_reply_target, calls=calls)


def recall_input(**kwargs):
    return recall_tool.RecallMessageInput(**{'adapter': 'onebotv11', 'message_id': 'm:42', **kwargs})


class RecallMessageInputTests(unittest.TestCase):
    def test_message_id_and_target_shape(self):
        with self.assertRaises(ValueError):
            recall_input()
        with self.assertRaises(ValueError):
            recall_input(group_id='1', user_id='2')
        with self.assertRaises(ValueError):
            recall_input(message_id='42', group_id='1')
        with self.assertRaises(ValueError):
            recall_tool.RecallMessageInput(adapter='onebotv11', message_id='m:42', group_id='  ')


class RecallMessageBehaviour(unittest.TestCase):
    def call(self, inp, *, target=('12345', '999'), bot_self_id='999', recall=None, registry=None,
             buffer=None, adapter_caps=None):
        bot = SimpleNamespace(self_id=bot_self_id)
        registry = registry or group_registry(SimpleNamespace(bot_self_id=bot_self_id))
        buffer = buffer or buffer_with(target)
        recorder = []

        async def platform_recall(bot_, **kwargs):
            recorder.append(kwargs)
            if recall is not None:
                raise recall

        with patch.object(recall_tool, 'get_bot', return_value=bot), \
             patch.object(recall_tool.qqtpc_api, 'recall_message', new=platform_recall), \
             patch.object(recall_tool.platform_compat, 'capabilities', return_value=adapter_caps
                          or platform_compat.capabilities('onebotv11')):
            result = run(recall_tool.recall_message_impl(
                inp, active_sessions=alive_sessions(), bot_registry=registry,
                scope=CallerScope.dev(), message_buffer=buffer))
        return result, recorder, buffer

    def test_success_recalls_the_mapped_platform_id_once(self):
        result, recorder, buffer = self.call(recall_input(group_id='555'))
        self.assertTrue(result.ok, result)
        self.assertEqual(result.message_id, 'm:42')
        self.assertEqual(recorder, [{'adapter_name': 'onebotv11', 'group_id': '555',
                                     'user_id': None, 'message_id': 12345}])
        self.assertEqual(buffer.calls, [('onebotv11', '555', 42, None)])

    def test_only_the_current_bot_owns_its_messages(self):
        result, recorder, _buffer = self.call(recall_input(group_id='555'), target=('12345', '888'))
        self.assertFalse(result.ok)
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('current bot', result.error)
        self.assertEqual(recorder, [])

    def test_missing_or_invalid_receipt_is_local_rejected(self):
        result, _recorder, _buffer = self.call(recall_input(group_id='555'), target=None)
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('no recallable platform receipt', result.error)
        result, _recorder, _buffer = self.call(recall_input(group_id='555'), target=('not-a-number', '999'))
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('stored platform receipt is invalid', result.error)

    def test_unknown_group_target_is_local_rejected(self):
        empty = SimpleNamespace(get=lambda adapter, scope, group_id: None, known=lambda: [])
        result, _recorder, _buffer = self.call(recall_input(group_id='555'), registry=empty)
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('unknown target', result.error)

    def test_adapter_without_recall_api_is_refused_before_any_lookup(self):
        caps = SimpleNamespace(recall=False)
        result, recorder, buffer = self.call(recall_input(adapter='qq', group_id='555'), adapter_caps=caps)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('unsupported on adapter', result.error)
        self.assertEqual((recorder, buffer.calls), ([], []))

    def test_platform_rejection_and_unconfirmed_are_distinct(self):
        with patch.object(recall_tool.qqtpc_api, 'REJECTION_ERRORS', (FakeActionFailed,)), \
             patch.object(recall_tool.qqtpc_api, 'NETWORK_ERRORS', (FakeNetworkError, TimeoutError)):
            rejected, _recorder, _buffer = self.call(recall_input(group_id='555'),
                                                     recall=FakeActionFailed('retcode=100'))
            self.assertEqual(rejected.error_kind, 'platform_rejected')
            self.assertIn('platform refused', rejected.error)
            unconfirmed, _recorder, _buffer = self.call(recall_input(group_id='555'),
                                                        recall=TimeoutError('no reply'))
            self.assertEqual(unconfirmed.error_kind, 'unconfirmed')
            self.assertIn('do not retry blindly', unconfirmed.error)

    def test_private_target_uses_the_private_route_and_owner_scope(self):
        bot = SimpleNamespace(self_id='999')
        buffer = buffer_with(('777', '999'))
        recorder = []

        async def platform_recall(bot_, **kwargs):
            recorder.append(kwargs)

        def resolve(adapter, scope, user_id):
            return bot, SimpleNamespace(private=True, id=user_id)

        from nonebot_plugin_harness_acp.handlers import message_relay
        with patch.object(message_relay, '_resolve_wake_route', new=resolve), \
             patch.object(user_lists, 'private_allowed', return_value=True), \
             patch.object(recall_tool.qqtpc_api, 'recall_message', new=platform_recall):
            result = run(recall_tool.recall_message_impl(
                recall_input(user_id='777'), active_sessions=alive_sessions(),
                bot_registry=group_registry(None), scope=CallerScope.dev(), message_buffer=buffer))
        self.assertTrue(result.ok, result)
        self.assertEqual(recorder, [{'adapter_name': 'onebotv11', 'group_id': None,
                                     'user_id': '777', 'message_id': 777}])
        self.assertEqual(buffer.calls, [('onebotv11', None, 42, '777')])

    def test_private_target_without_a_route_is_local_rejected(self):
        def resolve(adapter, scope, user_id):
            return 'no bot for this private chat'

        from nonebot_plugin_harness_acp.handlers import message_relay
        with patch.object(message_relay, '_resolve_wake_route', new=resolve), \
             patch.object(user_lists, 'private_allowed', return_value=True):
            result = run(recall_tool.recall_message_impl(
                recall_input(user_id='777'), active_sessions=alive_sessions(),
                bot_registry=group_registry(None), scope=CallerScope.dev(),
                message_buffer=buffer_with(('777', '999'))))
        self.assertEqual(result.error_kind, 'local_rejected')
        self.assertIn('no active bot route for this private chat', result.error)


class ActiveSessionWindow(unittest.TestCase):
    def manager(self, ttl=300):
        return ActiveSessionManager(ttl)

    def test_trigger_opens_the_window_and_ttl_closes_it(self):
        sessions = self.manager(ttl=60)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        self.assertTrue(sessions.is_alive_for_trigger('onebotv11', '1001', 1_030_000))
        self.assertFalse(sessions.is_alive_for_trigger('onebotv11', '1001', 1_061_000))
        sessions.sweep_expired(1_061_000)
        self.assertIsNone(sessions.get('onebotv11', '1001'))

    def test_ttl_is_refreshed_by_touch(self):
        sessions = self.manager(ttl=60)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        sessions.touch('onebotv11', '1001', 1_050_000)
        self.assertTrue(sessions.is_alive_for_trigger('onebotv11', '1001', 1_090_000))

    def test_active_session_timeout_caps_implicit_renewal(self):
        """active_session_timeout_sec 生效：只靠 touch 吊着的窗口超过封顶即判不活跃。"""
        sessions = self.manager(ttl=300)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000)
        with patch('nonebot_plugin_harness_acp.core.chat_config.load_chat_config',
                   return_value=SimpleNamespace(active_session_timeout_sec=120)):
            sessions.touch('onebotv11', '1001', 5_000)  # TTL 续到 305s
            self.assertTrue(sessions.is_alive_for_trigger('onebotv11', '1001', 110_000))
            self.assertFalse(sessions.is_alive_for_trigger('onebotv11', '1001', 130_000))
            # T5 只拦“值不值得听”，租约/TTL 判活口径不受它影响。
            self.assertTrue(sessions.is_alive_with_lease('onebotv11', '1001', 130_000))

    def test_turn_lease_keeps_an_expired_window_alive(self):
        from nonebot_plugin_harness_acp.core import active_session as module
        sessions = self.manager(ttl=30)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        lease = sessions.begin_turn('onebotv11', '1001')
        self.assertTrue(sessions.is_alive_with_lease('onebotv11', '1001', 1_100_000))
        self.assertTrue(sessions.is_alive_for_trigger('onebotv11', '1001', 1_100_000))
        sessions.end_turn(lease, 1_100_000)
        self.assertEqual(sessions.lease_count('onebotv11', '1001'), 0)
        # 收尾给交接留一个短宽限（min(TTL, grace)），之后随 TTL 自然死。
        floor = 1_100_000 + min(30_000, module._TURN_END_GRACE_MS)
        self.assertTrue(sessions.is_alive_with_lease('onebotv11', '1001', floor - 1))
        self.assertFalse(sessions.is_alive_with_lease('onebotv11', '1001', floor + 1))


class ListActiveSessionsTool(unittest.TestCase):
    def manager(self, ttl=300):
        return ActiveSessionManager(ttl)

    def tool(self, sessions, *, scope=CallerScope.dev(), now_ms=1_000_000, adapter=None):
        inp = active_tool.ListActiveSessionsInput(adapter=adapter)
        return run(active_tool.list_active_sessions_impl(
            inp, active_sessions=sessions, scope=scope, now_ms=now_ms))

    def test_expired_and_leased_rows(self):
        sessions = self.manager(ttl=60)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        sessions.trigger('onebotv11', '1002', 'u2', 1_000_000)
        sessions.begin_turn('onebotv11', '1002')
        result = self.tool(sessions, now_ms=1_090_000)
        self.assertEqual([view.group_id for view in result.sessions], ['1002'])

    def test_adapter_filter_and_scope(self):
        sessions = self.manager(ttl=300)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        sessions.trigger('milky', '2002', 'u2', 1_000_000)
        self.assertEqual({v.group_id for v in self.tool(sessions).sessions}, {'1001', '2002'})
        # QQTPC 的两条驱动同属一个业务会话域：按 milky 过滤仍看见同一个 QQ 窗口。
        self.assertEqual({v.group_id for v in self.tool(sessions, adapter='milky').sessions},
                         {'1001', '2002'})
        self.assertEqual(self.tool(sessions, adapter='telegram').sessions, [])
        self.assertEqual(self.tool(sessions, scope=None).sessions, [])

    def test_scope_bound_to_another_chat_filters_every_row(self):
        sessions = self.manager(ttl=300)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        bound = SimpleNamespace(route=('milky', False, '', '2002'))
        scope = CallerScope(kind='uniform', acp=bound)
        self.assertEqual(self.tool(sessions, scope=scope).sessions, [])
        same = SimpleNamespace(route=('onebotv11', False, '', '1001'))
        self.assertEqual(len(self.tool(sessions, scope=CallerScope(kind='uniform', acp=same)).sessions), 1)

    def test_multi_adapter_display_resolves_the_current_driver(self):
        sessions = self.manager(ttl=300)
        sessions.trigger('onebotv11', '1001', 'u1', 1_000_000)
        from nonebot_plugin_harness_acp.core import session as session_module
        with patch.object(session_module.session_manager, 'resolve_adapter_for_domain',
                          return_value='milky'):
            views = self.tool(sessions).sessions
        self.assertEqual([view.adapter for view in views], ['milky'])
        self.assertEqual(views[0].triggered_by, 'u1')
        self.assertGreater(views[0].expires_at, views[0].started_at)


class StickerSegmentExtraction(unittest.TestCase):
    def test_sticker_and_image_lanes_are_separate_for_both_adapters(self):
        import nonebot_plugin_alconna as alconna
        from nonebot_plugin_harness_acp.handlers import message_media

        def build(url, sticker):
            image = alconna.Image(url=url)
            object.__setattr__(image, 'sticker', sticker) if not hasattr(image, 'sticker') else None
            try:
                image.sticker = sticker
            except Exception:
                object.__setattr__(image, 'sticker', sticker)
            return image

        for adapter in ('onebotv11', 'milky'):
            uni = alconna.UniMessage([build('https://example.invalid/plain.png', False),
                                      build('https://example.invalid/sticker.gif', True)])
            stickers = run(message_media._extract_sticker_urls(uni, SimpleNamespace(self_id='999'), adapter))
            images = run(message_media._extract_image_urls(uni, SimpleNamespace(self_id='999'), adapter))
            self.assertEqual(stickers, ['https://example.invalid/sticker.gif'], adapter)
            self.assertEqual(images, ['https://example.invalid/plain.png'], adapter)


class NativeSlashKeywordEntry(unittest.TestCase):
    def test_keyword_listed_commands_stay_plain_text(self):
        from nonebot_plugin_harness_acp.handlers import commands
        event = SimpleNamespace(get_message=lambda: [SimpleNamespace(is_text=lambda: True)],
                                get_plaintext=lambda: '/ai 你好')
        with patch.object(commands, 'load_chat_config',
                          return_value=SimpleNamespace(keywords={'/ai'})):
            self.assertFalse(run(commands._is_native_slash(event)))
        with patch.object(commands, 'load_chat_config', return_value=SimpleNamespace(keywords=set())):
            self.assertTrue(run(commands._is_native_slash(event)))


if __name__ == '__main__':
    unittest.main()
