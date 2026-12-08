"""Chat payload snapshots: per-message headers plus per-turn `_meta` facts."""
from unittest import TestCase
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin


def row(mid, text, group=None):
    return BufferedMessage(ts=mid, adapter='onebotv11', group_id=group, user_id='42',
                           nickname='小光', content=text, origin=MessageOrigin.human(), id=mid)


class NormalSingleMessageLayoutTests(TestCase):
    def test_reactive_single_message_snapshot(self):
        with patch.object(pb, '_current_time_str', return_value='2026-11-18 周三 12:00'):
            result = pb.build_reactive_user_content(addressed_to_bot=False, recent_messages=[],
                rows=[row(11, '你怎么看', '7')], current_image_urls=[], adapter='onebotv11', self_id='99')
        self.assertEqual(result.content, '[m:11] [普通用户] [id=42 user=小光]:\n你怎么看')
        self.assertNotIn('聊天消息区域', result.content)
        self.assertEqual(result.request_context, '（当前时间：2026-11-18 周三 12:00）')
        self.assertEqual(result.context_notices, '')
        self.assertIn('独立一行 §', result.closing_reminder)

    def test_passive_single_message_snapshot(self):
        result = pb.build_passive_user_content(recent_messages=[], rows=[row(12, '在吗')],
            current_image_urls=[], is_private=True, adapter='onebotv11', self_id='99')
        self.assertIn('[m:12]:\n在吗', result.content)
        self.assertNotIn('[id=', result.content)
        self.assertTrue(result.request_context.startswith('（当前时间：'), result.request_context)

    def test_two_messages_keep_their_own_headers(self):
        result = pb.build_passive_user_content(recent_messages=[],
            rows=[row(21, '第一句'), row(22, '第二句')], current_image_urls=[],
            is_private=True, adapter='onebotv11', self_id='99')
        self.assertIn('[m:21]:\n第一句\n\n[m:22]:\n第二句', result.content)

    def test_history_rows_join_the_same_region_in_old_to_new_order(self):
        result = pb.build_reactive_user_content(
            addressed_to_bot=False, recent_messages=[row(2, '较早'), row(1, '更早')],
            rows=[row(3, '当前')], current_image_urls=[], adapter='onebotv11', self_id='99')
        self.assertLess(result.content.index('[m:1]'), result.content.index('[m:2]'))
        self.assertLess(result.content.index('[m:2]'), result.content.index('[m:3]'))
        self.assertIn('[m:1] [普通用户] [id=42 user=小光]:\n更早', result.content)
        self.assertNotIn('索引', result.request_context)
