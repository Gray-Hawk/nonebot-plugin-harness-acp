"""Plain ACP user payload snapshots, with real history/context indices."""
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
        self.assertEqual(result.content, '你怎么看')
        self.assertEqual(result.context_notices, '')
        self.assertIn('（当前时间：2026-11-18 周三 12:00）', result.request_context)
        self.assertIn('[id=42 user=小光] [m:11]；正文第1行', result.request_context)
        self.assertIn('独立一行 §', result.closing_reminder)

    def test_passive_single_message_snapshot(self):
        result = pb.build_passive_user_content(recent_messages=[], rows=[row(12, '在吗')],
            current_image_urls=[], is_private=True, adapter='onebotv11', self_id='99')
        self.assertEqual(result.content, '在吗')
        self.assertEqual(result.context_notices, '')
        self.assertIn('[m:12]；正文第1行', result.request_context)

    def test_two_messages_keep_unwrapped_payload_and_separate_indices(self):
        result = pb.build_passive_user_content(recent_messages=[],
            rows=[row(21, '第一句'), row(22, '第二句')], current_image_urls=[],
            is_private=True, adapter='onebotv11', self_id='99')
        self.assertEqual(result.content, '第一句\n第二句')
        self.assertIn('[m:21]；正文第1行', result.request_context)
        self.assertIn('[m:22]；正文第2行', result.request_context)
