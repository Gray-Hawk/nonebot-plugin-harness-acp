"""86 键配置矩阵的缺省／自定义／非法三态（round-27 收口）。

只读解析层与消费方纯函数：每个用例都断言“这个键真的改变了某个行为”，
不是把键名念一遍。布尔键两态、数值/路径/凭据键按默认、有效自定义、非法回退。
"""
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core.chat_config import ChatConfig, parse_chat_config
from nonebot_plugin_harness_acp.core.media_config import MediaConfig, parse_media_config
from nonebot_plugin_harness_acp.core.misc_config import MiscConfig, parse_misc_config, bot_name_prefix
from nonebot_plugin_harness_acp.core import prompt_builder


class ChatConfigMatrix(unittest.TestCase):
    def test_defaults_are_the_documented_snapshot(self):
        cfg = parse_chat_config({})
        self.assertEqual(cfg, ChatConfig())
        self.assertEqual((cfg.private_trigger, cfg.group_trigger), ('all', 'keyword'))
        self.assertEqual(cfg.keywords, {'/ai'})
        self.assertEqual(cfg.ignore_prefix, {'.'})
        self.assertEqual((cfg.active_session_timeout_sec, cfg.active_session_ttl_sec), (0, 300))
        self.assertEqual((cfg.proactive_interval_sec, cfg.proactive_jitter_sec, cfg.proactive_window_sec),
                         (0, 0, 300))
        self.assertEqual((cfg.history_message_limit, cfg.anchor_max_age_sec), (10, 150))
        self.assertEqual((cfg.reply_debounce_sec, cfg.reply_segment_interval_sec, cfg.reply_delay_for_bot_sec),
                         (3.0, 3.0, 0.0))
        self.assertIs(cfg.long_reply_forward, True)
        self.assertIs(cfg.task_anchor_enabled, True)
        self.assertIs(cfg.greet_on_join, False)
        self.assertEqual(cfg.rate_limit_emoji_id, 96)

    def test_group_trigger_both_states_and_invalid_falls_back(self):
        self.assertEqual(parse_chat_config({'group_trigger': 'at'}).group_trigger, 'at')
        self.assertEqual(parse_chat_config({'group_trigger': 'keyword'}).group_trigger, 'keyword')
        # 旧值 all / 乱写都落 keyword：at 档之外只剩关键词档。
        self.assertEqual(parse_chat_config({'group_trigger': 'all'}).group_trigger, 'keyword')
        self.assertEqual(parse_chat_config({'group_trigger': 7}).group_trigger, 'keyword')

    def test_private_trigger_allowlist_and_invalid(self):
        self.assertEqual(parse_chat_config({'private_trigger': 'allowlist'}).private_trigger, 'allowlist')
        self.assertEqual(parse_chat_config({'private_trigger': 'all'}).private_trigger, 'all')
        self.assertEqual(parse_chat_config({'private_trigger': 'nobody'}).private_trigger, 'all')

    def test_keywords_and_ignore_prefix_parse_and_drive_the_entry_rules(self):
        cfg = parse_chat_config({'keywords': ['/bot', '小助手'], 'ignore_prefix': []})
        self.assertEqual(cfg.keywords, {'/bot', '小助手'})
        self.assertEqual(cfg.ignore_prefix, set())  # 空表 = 不忽略任何前缀
        default = parse_chat_config({})
        self.assertEqual(default.ignore_prefix, {'.'})
        # 入口规则真的读这份快照：默认 "." 开头被忽略，清空后放行。
        from nonebot_plugin_harness_acp.handlers import message_ingress
        event = SimpleNamespace(get_plaintext=lambda: '.查一下天气')
        with patch.object(message_ingress, 'load_chat_config', return_value=default):
            self.assertFalse(_run(message_ingress._ignore_rule(event)))
        with patch.object(message_ingress, 'load_chat_config', return_value=cfg):
            self.assertTrue(_run(message_ingress._ignore_rule(event)))

    def test_active_session_window_keys(self):
        cfg = parse_chat_config({'active_session_timeout_sec': 60, 'active_session_ttl_sec': 90})
        self.assertEqual((cfg.active_session_timeout_sec, cfg.active_session_ttl_sec), (60, 90))
        # 0 = 不限 / TTL 必须为正，非法值回退缺省而不是变成“窗口永久”。
        cfg = parse_chat_config({'active_session_timeout_sec': -5, 'active_session_ttl_sec': 0})
        self.assertEqual((cfg.active_session_timeout_sec, cfg.active_session_ttl_sec), (0, 300))

    def test_proactive_window_jitter_and_group_scope(self):
        cfg = parse_chat_config({'proactive_interval_sec': 30, 'proactive_jitter_sec': 10,
                                 'proactive_window_sec': 60, 'proactive_groups': ['milky:1001', '2002']})
        self.assertEqual((cfg.proactive_interval_sec, cfg.proactive_jitter_sec, cfg.proactive_window_sec),
                         (30, 10, 60))
        self.assertTrue(cfg.proactive_group_enabled('milky', '1001'))
        self.assertTrue(cfg.proactive_group_enabled('onebot', '2002'))  # 裸群号按旧写法兼容
        self.assertFalse(cfg.proactive_group_enabled('milky', '9999'))
        # 空集 = 所有群；非法窗口值回退 300。
        empty = parse_chat_config({'proactive_groups': [], 'proactive_window_sec': 0})
        self.assertTrue(empty.proactive_group_enabled('onebot', 'whatever'))
        self.assertEqual(empty.proactive_window_sec, 300)

    def test_idle_reset_exempt_is_shape_precise(self):
        cfg = parse_chat_config({'session_idle_reset_exempt': ['private:42', 'group:77']})
        self.assertTrue(cfg.idle_reset_exempt(is_private=True, user_id='42', group_id=None))
        self.assertFalse(cfg.idle_reset_exempt(is_private=True, user_id='77', group_id=None))
        self.assertTrue(cfg.idle_reset_exempt(is_private=False, user_id='42', group_id='77'))
        self.assertFalse(cfg.idle_reset_exempt(is_private=False, user_id='42', group_id='42'))
        self.assertFalse(ChatConfig().idle_reset_exempt(is_private=True, user_id='42', group_id=None))

    def test_boolean_and_number_keys_both_states(self):
        for key in ('long_reply_forward', 'task_anchor_enabled', 'greet_on_join'):
            self.assertIs(getattr(parse_chat_config({key: True}), key), True)
            self.assertIs(getattr(parse_chat_config({key: False}), key), False)
        self.assertEqual(parse_chat_config({'history_message_limit': 3}).history_message_limit, 3)
        self.assertEqual(parse_chat_config({'history_message_limit': 0}).history_message_limit, 10)
        self.assertEqual(parse_chat_config({'anchor_max_age_sec': 3600}).anchor_max_age_sec, 3600)
        self.assertEqual(parse_chat_config({'reply_delay_for_bot_sec': 10.5}).reply_delay_for_bot_sec, 10.5)
        self.assertEqual(parse_chat_config({'rate_limit_emoji_id': 12}).rate_limit_emoji_id, 12)

    def test_idle_action_switches_off_by_default_and_on_when_any_is_set(self):
        """session_idle_reset_sec / auto_compress / cache_keepalive / proactive 全 0 = 不注册任何动作。"""
        from nonebot_plugin_harness_acp.core.chat_config import idle_actions_enabled
        self.assertFalse(idle_actions_enabled(ChatConfig()))
        for key in ('session_idle_reset_sec', 'session_auto_compress_sec', 'session_cache_keepalive_sec'):
            cfg = parse_chat_config({key: 30})
            self.assertEqual(getattr(cfg, key), 30)
            self.assertTrue(idle_actions_enabled(cfg), key)
        # proactive_interval_sec 是独立的巡查任务，不进 idle_action_scanner 的注册表。
        self.assertEqual(parse_chat_config({'proactive_interval_sec': 30}).proactive_interval_sec, 30)

    def test_rate_limit_emoji_id_is_reserved(self):
        """预留键：只进快照，仓库里没有消费方（源码证据 = 本断言）。"""
        root = Path(__file__).resolve().parents[1] / 'nonebot_plugin_harness_acp'
        hits = [path for path in root.rglob('*.py')
                if 'rate_limit_emoji_id' in path.read_text(encoding='utf-8')
                and path.name not in ('chat_config.py', 'config_templates.py')]
        self.assertEqual(hits, [], 'rate_limit_emoji_id gained a consumer; the "预留" note is stale')


class MediaConfigMatrix(unittest.TestCase):
    def test_defaults_are_the_documented_snapshot(self):
        cfg = parse_media_config({})
        self.assertEqual(cfg, MediaConfig())
        self.assertEqual(cfg.mode, 'semi')
        self.assertEqual(cfg.inline_ladder, ((2048, 80), (1024, 70)))
        self.assertEqual(cfg.fetch_ladder, ((4096, 95), (4096, 70)))
        self.assertEqual((cfg.inline_max_bytes, cfg.inline_gif_max_frames), (500_000, 5))
        self.assertEqual((cfg.fetch_gate_bytes, cfg.fetch_gif_max_frames), (2_000_000, 10))
        self.assertEqual(cfg.sticker_gate_bytes, 200_000)
        self.assertEqual(cfg.forward_image_cap, 30)
        self.assertEqual((cfg.image_cache_quota_mb, cfg.image_fetch_timeout_s, cfg.image_fetch_max_attempts),
                         (200, 10, 2))
        self.assertIs(cfg.sticker_vision_enabled, False)

    def test_mode_three_states_and_invalid(self):
        for mode in ('full', 'semi', 'off'):
            self.assertEqual(parse_media_config({'mode': mode}).mode, mode)
        self.assertEqual(parse_media_config({'mode': 'everything'}).mode, 'semi')

    def test_semi_window_and_ladder_and_caps(self):
        cfg = parse_media_config({
            'semi_window': 7,
            'inline': {'ladder': [[1024, 60], [512, 40]], 'max_bytes': 90_000, 'gif_max_frames': 3},
            'fetch': {'gate_bytes': 1_500_000, 'ladder': [[2048, 88]], 'gif_max_frames': 4},
            'sticker': {'gate_bytes': 100_000}, 'forward_image_cap': 12,
        })
        self.assertEqual(cfg.semi_window, 7)
        self.assertEqual(cfg.inline_ladder, ((1024, 60), (512, 40)))
        self.assertEqual((cfg.inline_max_bytes, cfg.inline_gif_max_frames), (90_000, 3))
        self.assertEqual((cfg.fetch_gate_bytes, cfg.fetch_gif_max_frames), (1_500_000, 4))
        self.assertEqual(cfg.fetch_ladder, ((2048, 88),))
        self.assertEqual((cfg.sticker_gate_bytes, cfg.forward_image_cap), (100_000, 12))

    def test_invalid_values_fall_back_per_field(self):
        cfg = parse_media_config({
            'semi_window': 0, 'inline': {'ladder': [[0, 80], [1024, 0], 'x'], 'max_bytes': -1},
            'fetch': {'ladder': 'nope', 'gate_bytes': 'big'}, 'forward_image_cap': True,
        })
        self.assertEqual(cfg.semi_window, 3)
        self.assertEqual(cfg.inline_ladder, ((2048, 80), (1024, 70)))
        self.assertEqual(cfg.inline_max_bytes, 500_000)
        self.assertEqual(cfg.fetch_ladder, ((4096, 95), (4096, 70)))
        self.assertEqual(cfg.fetch_gate_bytes, 2_000_000)
        self.assertEqual(cfg.forward_image_cap, 30)

    def test_partial_ladder_keeps_only_valid_steps(self):
        cfg = parse_media_config({'inline': {'ladder': [[1024, 60], ['x'], [0, 50]]}})
        self.assertEqual(cfg.inline_ladder, ((1024, 60),))

    def test_exemptions_accept_implemented_modes_only(self):
        cfg = parse_media_config({'exemptions': {'u1': 'off', 'u2': 'semi', 'u3': 'full', 'bad key!': 'off'}})
        self.assertEqual(cfg.exemptions, {'u1': 'off', 'u2': 'semi'})
        self.assertEqual(cfg.exemption_for('u1'), 'off')
        self.assertIsNone(cfg.exemption_for('u3'))
        self.assertEqual(parse_media_config({'exemptions': []}).exemptions, {})

    def test_v6_keys_both_states_and_invalid(self):
        cfg = parse_media_config({'media_allow_dirs': '/tmp/a:/tmp/b', 'local_file_max_mb': 5,
                                  'sticker_vision_enabled': True, 'image_cache_dir': '/tmp/cache',
                                  'image_cache_quota_mb': 10, 'image_fetch_timeout_s': 3,
                                  'image_fetch_max_attempts': 4})
        self.assertEqual(cfg.media_allow_dirs, '/tmp/a:/tmp/b')
        self.assertEqual((cfg.local_file_max_mb, cfg.image_cache_quota_mb), (5, 10))
        self.assertIs(cfg.sticker_vision_enabled, True)
        self.assertEqual(cfg.image_cache_dir, '/tmp/cache')
        self.assertEqual((cfg.image_fetch_timeout_s, cfg.image_fetch_max_attempts), (3, 4))
        invalid = parse_media_config({'local_file_max_mb': 0, 'image_cache_quota_mb': -2,
                                      'image_fetch_timeout_s': 0, 'image_fetch_max_attempts': 'x',
                                      'sticker_vision_enabled': 'yes'})
        self.assertEqual((invalid.local_file_max_mb, invalid.image_cache_quota_mb), (50, 200))
        self.assertEqual((invalid.image_fetch_timeout_s, invalid.image_fetch_max_attempts), (10, 2))
        self.assertIs(invalid.sticker_vision_enabled, False)


class MiscConfigMatrix(unittest.TestCase):
    def test_defaults_are_the_documented_snapshot(self):
        cfg = parse_misc_config({})
        self.assertEqual(cfg, MiscConfig())
        self.assertEqual(cfg.history_text_max_chars, 800)
        self.assertEqual((cfg.max_length, cfg.approval_expiry_sec), (4000, 300))
        self.assertIs(cfg.group_profile_enabled, True)
        self.assertIs(cfg.sticker_enabled, False)
        self.assertEqual((cfg.help_menu_file, cfg.prompt_timezone, cfg.transport_error_fallback_text),
                         ('', '', ''))
        self.assertEqual((cfg.storage_message_retention_days, cfg.storage_message_max_rows), (30, 100_000))

    def test_custom_and_invalid_fields(self):
        cfg = parse_misc_config({'history_text_max_chars': 120, 'max_length': 24,
                                 'group_profile_enabled': False, 'sticker_enabled': True,
                                 'transport_error_fallback_text': '稍后再试', 'help_menu_file': '/tmp/help.md',
                                 'prompt_timezone': 'Asia/Shanghai', 'approval_expiry_sec': 30,
                                 'storage_db_path': '/tmp/db.sqlite', 'storage_message_retention_days': 1,
                                 'storage_message_max_rows': 10})
        self.assertEqual((cfg.history_text_max_chars, cfg.max_length), (120, 24))
        self.assertIs(cfg.group_profile_enabled, False)
        self.assertIs(cfg.sticker_enabled, True)
        self.assertEqual(cfg.transport_error_fallback_text, '稍后再试')
        self.assertEqual(cfg.help_menu_file, '/tmp/help.md')
        self.assertEqual(cfg.prompt_timezone, 'Asia/Shanghai')
        self.assertEqual((cfg.approval_expiry_sec, cfg.storage_message_retention_days,
                          cfg.storage_message_max_rows), (30, 1, 10))
        invalid = parse_misc_config({'history_text_max_chars': 0, 'max_length': -1, 'approval_expiry_sec': 0,
                                     'storage_message_retention_days': 0, 'storage_message_max_rows': 0,
                                     'bot_name': '  feiyu  role  '})
        self.assertEqual((invalid.history_text_max_chars, invalid.max_length), (800, 4000))
        self.assertEqual((invalid.approval_expiry_sec, invalid.storage_message_retention_days,
                          invalid.storage_message_max_rows), (300, 30, 100_000))
        self.assertEqual(bot_name_prefix(invalid.bot_name), 'feiyu')

    def test_history_text_max_chars_caps_rendered_history(self):
        long_text = 'x' * 50
        mark = prompt_builder._HISTORY_TRUNCATION_MARK
        with patch.object(prompt_builder, 'load_misc_config', return_value=MiscConfig(history_text_max_chars=10)):
            capped = prompt_builder._sanitize_history_content(long_text)
            self.assertEqual(capped, 'x' * 10 + mark)
        with patch.object(prompt_builder, 'load_misc_config', return_value=MiscConfig(history_text_max_chars=800)):
            self.assertEqual(prompt_builder._sanitize_history_content(long_text), long_text)

    def test_prompt_timezone_valid_and_invalid(self):
        with patch.object(prompt_builder, 'load_misc_config', return_value=MiscConfig(prompt_timezone='')):
            local = prompt_builder._current_time_str()
        with patch.object(prompt_builder, 'load_misc_config',
                          return_value=MiscConfig(prompt_timezone='Asia/Shanghai')):
            shanghai = prompt_builder._current_time_str()
        self.assertRegex(local, r'^\d{4}-\d{2}-\d{2} 周[一二三四五六日] \d{2}:\d{2}$')
        self.assertRegex(shanghai, r'^\d{4}-\d{2}-\d{2} 周[一二三四五六日] \d{2}:\d{2}$')
        # 坏时区名不抛异常，回退部署机本地时区（同一格式）。
        with patch.object(prompt_builder, 'load_misc_config', return_value=MiscConfig(prompt_timezone='Mars/Base')):
            self.assertRegex(prompt_builder._current_time_str(),
                             r'^\d{4}-\d{2}-\d{2} 周[一二三四五六日] \d{2}:\d{2}$')


BASE = dict(agent_acp_backend='standard', agent_acp_url='ws://127.0.0.1:1/acp')


class SettingsMatrix(unittest.TestCase):
    def test_acp_cwd_default_and_absolute_only(self):
        self.assertEqual(Config(**BASE).agent_acp_cwd, '/')
        self.assertEqual(Config(**BASE, agent_acp_cwd='/srv/work').agent_acp_cwd, '/srv/work')
        with self.assertRaises(ValueError):
            Config(**BASE, agent_acp_cwd='relative/path')

    def test_mcp_host_and_port(self):
        defaults = Config(**BASE)
        self.assertEqual((defaults.agent_mcp_host, defaults.agent_mcp_port), ('127.0.0.1', 8643))
        custom = Config(**BASE, agent_mcp_host='0.0.0.0', agent_mcp_port=9000)
        self.assertEqual((custom.agent_mcp_host, custom.agent_mcp_port), ('0.0.0.0', 9000))

    def test_memory_models_default_and_custom(self):
        defaults = Config(**BASE)
        self.assertEqual(defaults.agent_memory_embedding_model, 'BAAI/bge-small-zh-v1.5')
        self.assertEqual(defaults.agent_memory_embedding_cache_dir, '')
        self.assertEqual(defaults.agent_memory_extract_model, '')
        custom = Config(**BASE, agent_memory_embedding_model='BAAI/bge-m3',
                        agent_memory_embedding_cache_dir='/srv/fastembed-cache',
                        agent_memory_extract_model='extract-model')
        self.assertEqual(custom.agent_memory_embedding_model, 'BAAI/bge-m3')
        self.assertEqual(custom.agent_memory_embedding_cache_dir, '/srv/fastembed-cache')
        self.assertEqual(custom.agent_memory_extract_model, 'extract-model')
        with self.assertRaises(ValueError):
            Config(**BASE, agent_mcp_enabled=True, agent_mcp_port='not-a-port')


def _run(coro):
    import asyncio
    return asyncio.run(coro)
