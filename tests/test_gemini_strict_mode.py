"""Gemini 严格模式：主人私聊单用户门禁、提示词与后台调度。

覆盖卡片必测矩阵：配置解析与启动快照、check_isolation 门禁矩阵、关闭态兼容、
严格提示词删减与保留、真实入口（消息 / 命令 / notice）、主动巡查与统一闲置扫描、
ACP new／resume 的同一份严格 systemPrompt。

严格模式在测试里通过“patched chat_config.load_chat_config + 清启动快照”打开，
不 patch 产品内部新函数名——这样未改基线上失败的是行为断言，不是 import/attribute 错误。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import unittest
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import yaml

from tests import _bootstrap  # noqa: F401
from tests.test_acp_v2_wire import answer, handshake, peer

from nonebot.exception import SkippedException
from nonebot.matcher import Matcher
from nonebot_plugin_alconna import UniMessage

from nonebot_plugin_harness_acp import mcp, utils
from nonebot_plugin_harness_acp.core import chat_config
from nonebot_plugin_harness_acp.core.chat_config import ChatConfig, parse_chat_config
from nonebot_plugin_harness_acp.core.config_templates import CHAT_CONFIG_TEMPLATE, TEMPLATES
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.acp import prompt_blocks
from nonebot_plugin_harness_acp.core.user_lists import UserLists
from nonebot_plugin_harness_acp.handlers import commands, message, notices
from nonebot_plugin_harness_acp.tasks import idle_actions, proactive_activation

ROOT = Path(__file__).resolve().parents[1]

# 开工前从未改基线捕获的 passive／reactive 投影摘要（固定输入见 _baseline_blocks）。
PASSIVE_BASELINE_SHA256 = '0d52fc6a5bb55a2f79c1c453fbf6ea7c993df5ccffe90516b53dc6b1d7dc1dc9'
REACTIVE_BASELINE_SHA256 = '580489bccc7f4ca6b91132bafcb0fadb11cbe25f5146601d840118a96d8597e3'

STRICT_FORBIDDEN = (
    '群聊', '私聊', 'session_context', 'Message Context', 'Platform:', 'Chat Type:',
    'group_id', 'Group ID', 'User ID', 'private:', '任务锚', '管理员', '普通用户', '@',
)


def clear_startup_snapshot():
    """模拟重启：清掉启动期快照缓存（基线没有该函数时是 no-op）。"""
    snapshot = getattr(chat_config, 'gemini_strict_mode', None)
    cache_clear = getattr(snapshot, 'cache_clear', None)
    if cache_clear is not None:
        cache_clear()


@contextmanager
def configured(chat_cfg):
    """同一份 chat_config 快照喂给快照函数、utils 与 handlers。"""
    with patch.object(chat_config, 'load_chat_config', lambda: chat_cfg):
        yield chat_cfg


def strict_cfg(**extra):
    return parse_chat_config({'gemini_strict_mode': True, **extra})


def plain_cfg(**extra):
    return parse_chat_config(dict(extra))


def target(uid, *, private, adapter='milky', group_id='7'):
    return SimpleNamespace(id=uid if private else group_id, private=private, adapter=adapter)


def event(uid):
    return SimpleNamespace(get_user_id=lambda: uid)


class SnapshotTestCase(unittest.TestCase):
    def setUp(self):
        clear_startup_snapshot()
        self.addCleanup(clear_startup_snapshot)


class StrictConfigTests(SnapshotTestCase):
    def test_key_defaults_to_false(self):
        self.assertIn('gemini_strict_mode', ChatConfig.__dataclass_fields__)
        self.assertIs(getattr(parse_chat_config({}), 'gemini_strict_mode', None), False)
        self.assertIs(getattr(ChatConfig(), 'gemini_strict_mode', None), False)

    def test_true_false_and_invalid_parse(self):
        self.assertIs(getattr(parse_chat_config({'gemini_strict_mode': True}), 'gemini_strict_mode', None), True)
        self.assertIs(getattr(parse_chat_config({'gemini_strict_mode': False}), 'gemini_strict_mode', None), False)
        # bool_field 口径：非 bool 值回退缺省 false，不把 'yes'/1 当开启。
        for bad in ('yes', 1, None, []):
            self.assertIs(getattr(parse_chat_config({'gemini_strict_mode': bad}), 'gemini_strict_mode', None), False)

    def test_template_and_example_carry_the_key_and_restart_note(self):
        template = TEMPLATES['chat_config.yaml']
        self.assertEqual(CHAT_CONFIG_TEMPLATE, template)
        example_bytes = (ROOT / 'chat_config.example.yaml').read_bytes()
        self.assertEqual(example_bytes, template.encode('utf-8'))
        doc = yaml.safe_load(example_bytes.decode('utf-8'))
        self.assertIs(doc.get('gemini_strict_mode'), False)
        lines = template.splitlines()
        index = next((i for i, line in enumerate(lines)
                      if line.startswith('gemini_strict_mode:')), None)
        self.assertIsNotNone(index, 'chat_config.yaml 模板缺少 gemini_strict_mode 键')
        comments = '\n'.join(lines[max(0, index - 5):index])
        self.assertIn('重启', comments)
        self.assertIn('master_users', comments)

    def test_startup_snapshot_is_frozen_until_restart(self):
        snapshot = getattr(chat_config, 'gemini_strict_mode', None)
        self.assertIsNotNone(snapshot, 'chat_config 缺少启动期快照函数 gemini_strict_mode')
        self.assertTrue(callable(getattr(snapshot, 'cache_clear', None)), '启动快照必须可被新进程/测试重建')

        with configured(strict_cfg()):
            self.assertIs(snapshot(), True)
            # /reload-config 只换快照，不重跑启动初始化：开关不跟随。
            with configured(plain_cfg(gemini_strict_mode=False)):
                self.assertIs(snapshot(), True)
        # 重启（新进程）等价于清缓存后的首次读取：使用新值。
        with configured(plain_cfg(gemini_strict_mode=False)):
            snapshot.cache_clear()
            self.assertIs(snapshot(), False)


class StrictGateTests(SnapshotTestCase):
    def gate(self, *, uid, private, chat_cfg, lists, adapter='milky', group_id='7'):
        clear_startup_snapshot()
        with configured(chat_cfg), patch.object(utils, 'load_chat_config', lambda: chat_cfg), \
                patch.object(utils, 'load_user_lists', lambda: lists):
            return utils.check_isolation(event(uid), target(uid, private=private,
                                                           adapter=adapter, group_id=group_id))

    def test_master_private_only(self):
        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})
        cases = (
            ('master private', '42', True, True),
            ('admin private', '43', True, False),
            ('plain private', '44', True, False),
            ('master group', '42', False, False),
            ('admin group', '43', False, False),
            ('plain group', '44', False, False),
        )
        for label, uid, private, allowed in cases:
            with self.subTest(label=label):
                self.assertIs(self.gate(uid=uid, private=private, chat_cfg=strict_cfg(), lists=lists), allowed)

    def test_master_users_missing_or_empty_never_falls_back_to_admin(self):
        admin_only = UserLists(admin_users={'milky:43'})  # master_users 缺省 = None
        for label, lists in (('missing', admin_only),
                             ('explicit empty', UserLists(admin_users={'milky:43'}, master_users=set()))):
            with self.subTest(label=label):
                self.assertIs(self.gate(uid='43', private=True, chat_cfg=strict_cfg(), lists=lists), False)
                self.assertIs(self.gate(uid='44', private=True, chat_cfg=strict_cfg(), lists=lists), False)

    def test_composite_id_matches_across_same_session_domain(self):
        lists = UserLists(master_users={'onebotv11:42'})
        self.assertIs(self.gate(uid='42', private=True, chat_cfg=strict_cfg(), lists=lists, adapter='milky'), True)
        # 官方 QQ / 其它平台仍按域隔离。
        self.assertIs(self.gate(uid='42', private=True, chat_cfg=strict_cfg(), lists=lists, adapter='qq'), False)

    def test_closed_mode_keeps_private_trigger_allowlist_and_group_allowlist(self):
        lists = UserLists(allow_users={'milky:42'}, admin_users={'milky:42', 'milky:43'},
                          master_users={'milky:42'})
        off = plain_cfg(gemini_strict_mode=False)
        # private_trigger=all（缺省）：所有私聊放行
        for uid in ('42', '43', '44'):
            self.assertIs(self.gate(uid=uid, private=True, chat_cfg=off, lists=lists), True)
        # private_trigger=allowlist：仅 allow_users 放行
        allowlist = plain_cfg(gemini_strict_mode=False, private_trigger='allowlist')
        self.assertIs(self.gate(uid='42', private=True, chat_cfg=allowlist, lists=lists), True)
        self.assertIs(self.gate(uid='43', private=True, chat_cfg=allowlist, lists=lists), False)
        # 群 allow_groups 空集 = 全部群；显式集合只放行命中群
        self.assertIs(self.gate(uid='42', private=False, chat_cfg=off, lists=lists, group_id='7'), True)
        restricted = plain_cfg(gemini_strict_mode=False)
        grouped = UserLists(allow_groups={'milky:7'})
        clear_startup_snapshot()
        with configured(restricted), patch.object(utils, 'load_chat_config', lambda: restricted), \
                patch.object(utils, 'load_user_lists', lambda: grouped):
            self.assertIs(utils.check_isolation(event('42'), target('42', private=False, group_id='7')), True)
            self.assertIs(utils.check_isolation(event('42'), target('42', private=False, group_id='8')), False)

    def test_reload_does_not_half_apply_gate_without_prompt(self):
        """开关与提示词同一启动快照：reload 改配置后 gate 仍是启动值。"""
        snapshot = getattr(chat_config, 'gemini_strict_mode', None)
        self.assertIsNotNone(snapshot)
        lists = UserLists(master_users={'milky:42'})
        clear_startup_snapshot()
        with configured(strict_cfg()):
            self.assertIs(snapshot(), True)
        # 热重载成“关闭 + allowlist 空名单”：若 gate 或提示词跟随当前快照，就会半更新。
        reloaded = plain_cfg(gemini_strict_mode=False, private_trigger='allowlist')
        with configured(reloaded), patch.object(utils, 'load_chat_config', lambda: reloaded), \
                patch.object(utils, 'load_user_lists', lambda: lists):
            self.assertIs(utils.check_isolation(event('42'), target('42', private=True)), True)
            blocks = prompt_blocks.passive(adapter='milky', is_private=True, user_id='42',
                                           group_id=None, private_decision=True)
            text = '\n\n'.join(block['text'] for block in blocks)
            self.assertNotIn('Message Context', text)
            self.assertNotIn('<session_context>', text)
            self.assertIn('独立一行 §', text)


class StrictPromptTests(SnapshotTestCase):
    def _blocks(self, *, strict, sticker=True):
        library = type('Library', (), {'kinds': lambda self: ['开心', '疑惑']})()
        clear_startup_snapshot()
        with configured(strict_cfg() if strict else plain_cfg()), \
                patch.object(pb, 'sticker_feature_enabled', return_value=sticker), \
                patch.object(pb, 'default_sticker_library', return_value=library), \
                patch.object(pb, 'task_anchor_enabled', return_value=True):
            passive = prompt_blocks.passive(
                adapter='onebotv11', is_private=True, user_id='u1', group_id=None,
                private_decision=True, group_profile_enabled=True,
                memory_root='/test/memory/onebotv11')
            reactive = prompt_blocks.reactive(
                profile_block='<group_profile>测试群。</group_profile>',
                memory_root='/test/memory/onebotv11', adapter='onebotv11',
                group_id='g1', self_id='999', self_nickname='bot')
        return passive, reactive

    def test_strict_blocks_drop_multi_user_and_session_shape(self):
        passive, _ = self._blocks(strict=True)
        text = '\n\n'.join(block['text'] for block in passive)
        for token in STRICT_FORBIDDEN:
            with self.subTest(token=token):
                self.assertNotIn(token, text)
        self.assertNotIn('<session_context>', text)
        self.assertNotIn('<group_profile>', text)
        self.assertNotIn('/test/memory', text)
        self.assertNotIn('browse_group_files', text)

    def test_strict_blocks_keep_section_protocol_media_and_honesty(self):
        passive, _ = self._blocks(strict=True)
        self.assertEqual([block['type'] for block in passive], ['text', 'text'])
        text = '\n\n'.join(block['text'] for block in passive)
        for token in ('独立一行 §', '[m:<id>]', '(图#0)', '[文件 m:<id>#fidx:名称]',
                      'get_message_files', 'refs=[{"message_id": X, "idx": N}]',
                      'search_sticker_library', '当前可用表情类型：开心／疑惑。',
                      '任务受理与行动诚实', '如实说明阻碍', 'not_final=true', 'reply_to'):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_strict_blocks_without_sticker_feature_keep_file_guidance(self):
        passive, _ = self._blocks(strict=True, sticker=False)
        text = '\n\n'.join(block['text'] for block in passive)
        self.assertIn('get_message_files', text)
        self.assertNotIn('search_sticker_library', text)

    def test_normal_passive_and_reactive_blocks_match_baseline_bytes(self):
        passive, reactive = self._blocks(strict=False)
        passive_text = '\n\n'.join(block['text'] for block in passive)
        reactive_text = '\n\n'.join(block['text'] for block in reactive)
        self.assertIn('Message Context:', passive_text)
        self.assertIn('<session_context>', passive_text)
        self.assertIn('禁止 Markdown', passive_text)
        self.assertIn('禁止 Markdown', reactive_text)
        strict_blocks, _ = self._blocks(strict=True)
        self.assertIn('禁止 Markdown', '\n\n'.join(block['text'] for block in strict_blocks))
        self.assertEqual(hashlib.sha256(passive_text.encode('utf-8')).hexdigest(),
                         PASSIVE_BASELINE_SHA256)
        self.assertEqual(hashlib.sha256(reactive_text.encode('utf-8')).hexdigest(),
                         REACTIVE_BASELINE_SHA256)


class StrictEntryTests(unittest.IsolatedAsyncioTestCase):
    """真实 handle_message 入口 + 真 check_isolation 门；只替掉平台 I/O 与下游 chat。"""

    def setUp(self):
        clear_startup_snapshot()
        self.addCleanup(clear_startup_snapshot)

    async def deliver(self, uid, *, private, strict, lists, text='hello'):
        chat_cfg = parse_chat_config({'gemini_strict_mode': strict, 'reply_debounce_sec': 0})
        clear_startup_snapshot()
        dispatched = []
        sent = []

        async def dispatch(**payload):
            dispatched.append(payload)

        async def send(message, **kwargs):
            sent.append(str(message))
            return SimpleNamespace(msg_ids=[])

        evt = SimpleNamespace(message=UniMessage(text), get_user_id=lambda: uid, is_tome=lambda: False)
        with ExitStack() as stack:
            for obj, name, value in [
                (chat_config, 'load_chat_config', lambda: chat_cfg),
                (message, 'load_chat_config', lambda: chat_cfg),
                (utils, 'load_chat_config', lambda: chat_cfg),
                (utils, 'load_user_lists', lambda: lists),
                (message, 'get_adapter_name', lambda _: 'milky'),
                (message, '_now_ms', lambda: int(time.time() * 1000)),
                (message, '_dispatch_chat', dispatch),
                (message.alconna, 'get_target', lambda: target(uid, private=private)),
                (UniMessage, 'generate_without_reply', lambda **kw: kw['event'].message),
                (UniMessage, 'send', send),
                (message._mcp, 'message_buffer', object()),
                (message._mcp, 'active_sessions', SimpleNamespace(
                    is_alive_for_trigger=lambda *_: False, touch=lambda *_: None,
                    trigger=lambda *a, **k: None, lease_count=lambda *_: 0)),
                (message.user_lists, 'is_known_bot', lambda _uid: False),
                (message.user_lists, 'is_blacklisted', lambda *_: False),
                (message.session_manager, 'get_delivery_generation', lambda *_: 0),
                (message.session_manager, 'get_push_watermark', lambda *a, **k: None),
            ]:
                stack.enter_context(patch.object(obj, name, value))
            try:
                await message.handle_message(SimpleNamespace(self_id='SELF'), evt, Matcher)
            except SkippedException:
                pass
        return dispatched, sent

    async def test_master_private_enters_chat_exactly_once(self):
        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})
        dispatched, sent = await self.deliver('42', private=True, strict=True, lists=lists)
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(sent, [])

    async def test_non_master_private_and_all_groups_never_enter_chat_or_send(self):
        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})
        for label, uid, private in (('admin private', '43', True),
                                    ('plain private', '44', True),
                                    ('master group', '42', False),
                                    ('admin group', '43', False),
                                    ('plain group', '44', False)):
            with self.subTest(label=label):
                dispatched, sent = await self.deliver(uid, private=private, strict=True, lists=lists)
                self.assertEqual(dispatched, [])
                self.assertEqual(sent, [])

    async def test_closed_mode_still_uses_existing_trigger_rules(self):
        lists = UserLists(master_users={'milky:42'})
        dispatched, _ = await self.deliver('44', private=True, strict=False, lists=lists)
        self.assertEqual(len(dispatched), 1)  # private_trigger 缺省 all
        dispatched, _ = await self.deliver('44', private=False, strict=False, lists=lists,
                                           text='/ai hello')
        self.assertEqual(len(dispatched), 1)  # 群 allow_groups 空集 = 全部群 + keyword 触发

    async def test_notice_uses_the_same_gate(self):
        from nonebot.adapters.onebot.v11 import PokeNotifyEvent

        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})
        for strict, uid, group_id, routed in (
            (True, '42', None, True), (True, '43', None, False), (True, '42', 7, False),
        ):
            with self.subTest(strict=strict, uid=uid, group_id=group_id):
                chat_cfg = parse_chat_config({'gemini_strict_mode': strict})
                clear_startup_snapshot()
                fields = {'time': 1700000000, 'self_id': 99, 'post_type': 'notice',
                          'notice_type': 'notify', 'sub_type': 'poke', 'user_id': int(uid),
                          'target_id': 99}
                if group_id is not None:
                    fields['group_id'] = group_id
                evt = PokeNotifyEvent.model_validate(fields)
                bot = SimpleNamespace(adapter='onebotv11', self_id='99')
                with configured(chat_cfg), patch.object(utils, 'load_chat_config', lambda: chat_cfg), \
                        patch.object(utils, 'load_user_lists', lambda: lists), \
                        patch.object(notices, '_resolve_nickname', AsyncMock(return_value='Peer')), \
                        patch.object(notices, 'route_synthesized_input', AsyncMock()) as route:
                    await notices.dispatch(bot, evt)
                if routed:
                    route.assert_awaited_once()
                else:
                    route.assert_not_awaited()

    async def test_master_command_keeps_original_handler_path(self):
        class SkipMatcher:
            def skip(self):
                raise SkippedException

        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})
        for uid, sent_count in (('42', 1), ('43', 0)):
            with self.subTest(uid=uid):
                chat_cfg = strict_cfg()
                clear_startup_snapshot()
                send = AsyncMock()
                with configured(chat_cfg), patch.object(utils, 'load_chat_config', lambda: chat_cfg), \
                        patch.object(utils, 'load_user_lists', lambda: lists), \
                        patch.object(commands.alconna, 'get_target',
                                     lambda: target(uid, private=True)), \
                        patch.object(commands, 'probe_current_endpoint', AsyncMock(return_value=True)), \
                        patch.object(commands.alconna.UniMessage, 'send', send):
                    try:
                        await commands.handle_ping(SimpleNamespace(self_id='SELF'), event(uid), SkipMatcher())
                    except SkippedException:
                        pass
                self.assertEqual(send.await_count, sent_count)


class _IdleManager:
    """统一闲置扫描所需的最小 manager 替身（真实扫描器逻辑不变）。"""

    def __init__(self, snapshots):
        self._snapshots = snapshots
        self.cleared = []

    def idle_snapshot(self):
        return list(self._snapshots)

    def is_idle_snapshot_current(self, *args):
        return True

    def is_idle_paused(self, internal_id):
        return False

    def clear_internal(self, internal_id, *, now):
        self.cleared.append(internal_id)

    def advance_context_floor_to_watermark(self, *args, **kwargs):
        pass

    def disarm_idle(self, *args, **kwargs):
        pass

    def keepalive_last(self, internal_id):
        return 0.0

    def mark_keepalive(self, *args, **kwargs):
        pass


class StrictBackgroundTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        clear_startup_snapshot()
        self.addCleanup(clear_startup_snapshot)

    async def _proactive_tick(self, *, strict):
        from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
        from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
        from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
        from nonebot_plugin_harness_acp.handlers import message_relay

        chat_cfg = parse_chat_config({'gemini_strict_mode': strict, 'proactive_interval_sec': 1})
        clear_startup_snapshot()
        now = int(time.time() * 1000)
        registry = BotRegistry()
        registry.upsert('onebotv11', 'group', '7', '99', target('7', private=False), now)
        row = BufferedMessage(ts=now, adapter='onebotv11', group_id='7', user_id='42',
                              nickname='human', content='new message', origin=MessageOrigin.human())
        tasks = []
        with configured(chat_cfg), \
                patch.multiple(mcp, bot_registry=registry,
                               message_buffer=SimpleNamespace(get_recent=lambda *a, **k: [row]),
                               active_sessions=SimpleNamespace(is_alive_for_trigger=lambda *_: False),
                               inflight=SimpleNamespace(is_inflight=lambda *_: False)), \
                patch.multiple(proactive_activation, load_chat_config=lambda: chat_cfg,
                               _next_check_at={}, _last_check_at={}, _patrol_queue=deque(),
                               _patrol_queued=set(), _patrol_running=False,
                               spawn_bg_task=lambda coro: tasks.append(asyncio.create_task(coro))), \
                patch('nonebot.get_bot', return_value=SimpleNamespace(self_id='99')), \
                patch.object(message_relay, '_handle_reactive_path', AsyncMock()):
            proactive_activation.register_proactive_activation()
            try:
                await proactive_activation.scheduler.get_job('acp_proactive_activation').func()
                for task in tasks:
                    await task
            finally:
                proactive_activation.scheduler.remove_job('acp_proactive_activation')
        return tasks

    async def test_proactive_patrol_never_fires_in_strict_mode(self):
        self.assertEqual(await self._proactive_tick(strict=True), [])
        self.assertEqual(len(await self._proactive_tick(strict=False)), 1)

    async def test_idle_sweep_only_touches_explicit_master_private(self):
        snapshots = [
            ('master', ('milky', True, '42', None), 'key-master', 0.0),
            ('admin', ('milky', True, '43', None), 'key-admin', 0.0),
            ('group', ('milky', False, '42', '7'), 'key-group', 0.0),
            ('plain', ('milky', True, '44', None), 'key-plain', 0.0),
        ]
        lists = UserLists(admin_users={'milky:42', 'milky:43'}, master_users={'milky:42'})

        async def sweep(*, strict):
            cfg = parse_chat_config({'gemini_strict_mode': strict,
                                     'session_idle_reset_sec': 1,
                                     'session_auto_compress_sec': 1,
                                     'session_cache_keepalive_sec': 1})
            clear_startup_snapshot()
            manager = _IdleManager(snapshots)
            client = SimpleNamespace(clear_acp_session=AsyncMock(return_value=True),
                                     idle_acp=AsyncMock(return_value=None))
            scanner = idle_actions.IdleActionScanner(
                manager=manager, config_loader=lambda: cfg, now=lambda: 1000.0,
                inflight=SimpleNamespace(is_inflight=lambda *_: False),
                active_sessions=SimpleNamespace(lease_count=lambda *_: 0), client=client)
            with configured(cfg), patch.object(utils, 'load_user_lists', lambda: lists):
                records = await scanner.sweep()
            return records, manager, client

        records, manager, client = await sweep(strict=True)
        self.assertEqual([record.internal_id for record in records], ['master'])
        self.assertEqual(manager.cleared, ['master'])
        self.assertEqual(client.clear_acp_session.await_args_list,
                         [call('key-master', cancel=False)])

        records, manager, _ = await sweep(strict=False)
        self.assertEqual([record.internal_id for record in records],
                         ['master', 'admin', 'group', 'plain'])
        self.assertEqual(manager.cleared, ['master', 'admin', 'group', 'plain'])


class StrictAcpPromptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        clear_startup_snapshot()
        self.addCleanup(clear_startup_snapshot)

    async def test_new_and_resume_receive_the_same_strict_system_prompt(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        library = type('Library', (), {'kinds': lambda self: ['开心', '疑惑']})()
        clear_startup_snapshot()
        with configured(strict_cfg()), \
                patch.object(pb, 'sticker_feature_enabled', return_value=True), \
                patch.object(pb, 'default_sticker_library', return_value=library), \
                patch.object(pb, 'task_anchor_enabled', return_value=True):
            blocks = prompt_blocks.passive(adapter='milky', is_private=True, user_id='42',
                                           group_id=None, private_decision=True)
        self.assertNotIn('Message Context', json.dumps(blocks, ensure_ascii=False))

        frames = []

        async def script(ws):
            await handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/new')
            frames.append(req['params']['systemPrompt']['content'])
            await answer(ws, req, {'sessionId': 'fixture'})
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/resume')
            frames.append(req['params']['systemPrompt']['content'])
            await answer(ws, req, {'sessionId': 'fixture'})

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                self.assertEqual(await client.new_session('/tmp', system_prompt=blocks), 'fixture')
                await client.resume_session('fixture', '/tmp', system_prompt=blocks)

        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0], blocks)
        self.assertEqual(frames[1], blocks)


if __name__ == '__main__':
    unittest.main()
