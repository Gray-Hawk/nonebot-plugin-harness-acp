"""聊天消息正文与系统通知区分开：引用原文与媒体寻址落在正文与多模态 parts。"""
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource


def human(mid, content, *, at=()):
    return BufferedMessage(ts=mid, adapter='onebotv11', group_id='7', user_id='42',
                           nickname='小光', content=content, id=mid,
                           origin=MessageOrigin.human(), at_user_ids=at)


def notice(kind, content):
    return BufferedMessage(ts=1, adapter='onebotv11', group_id='7', user_id='0',
                           nickname='未验证称谓', content=content, origin=MessageOrigin.synthetic(kind))


class RegionPresentationTests(unittest.TestCase):
    def test_explicit_quote_is_retained_once_with_its_image_address(self):
        prefix = '(引用：这是一条较长的原文\n第二行 (引用图#0))'
        row = human(41, f'{prefix} 看看')

        row.quote_image_urls = ['https://example.test/quote.png']
        for build, options in (
            (pb.build_reactive_user_content, {'addressed_to_bot': True}),
            (pb.build_passive_user_content, {'is_private': True}),
        ):
            with self.subTest(build=build.__name__):
                value = build(rows=[row], recent_messages=[human(40, '普通历史正文')],
                              current_image_urls=[(('quote', 41, 0), ['data:image/png;base64,AAAA'])], **options)
                texts = [part['text'] for part in value.content if part['type'] == 'text']
                region, label = texts
                # 引用原文只出现一次，且随本条消息自己的行头一起落在持久化正文里。
                self.assertEqual(region.count(prefix), 1, region)
                self.assertIn('[m:40]', region)
                self.assertIn('[m:41]', region)
                self.assertEqual(label, '[引用图 m:41#0]')
                self.assertEqual([part['type'] for part in value.content], ['text', 'text', 'image_url'])
                self.assertNotIn('m:41#0', value.request_context)

    def build(self, rows, *, history=(), **kw):
        with patch.object(pb, '_current_time_str', return_value='2026-12-02 周三 12:00'):
            return pb.build_reactive_user_content(rows=rows, recent_messages=history,
                                                  current_image_urls=[], adapter='onebotv11',
                                                  self_id='99', **kw)

    def test_human_payload_keeps_message_headers(self):
        value = self.build([human(3, '第一句\n第二行'), human(4, '第二句')],
                           history=[human(2, '较新历史'), human(1, '较早历史')], addressed_to_bot=False)
        self.assertTrue(value.content.startswith('[m:1] '))
        self.assertNotIn('聊天消息区域', value.content)
        self.assertNotIn('仅含尚未推送过的新消息', value.content)
        self.assertIn('[m:1] [普通用户] [id=42 user=小光]:\n较早历史', value.content)
        self.assertIn('[m:3] [普通用户] [id=42 user=小光]:\n第一句\n第二行', value.content)
        self.assertIn('[m:4] [普通用户] [id=42 user=小光]:\n第二句', value.content)
        self.assertEqual(value.context_notices, '')
        self.assertEqual(value.request_context, '（当前时间：2026-12-02 周三 12:00）')
        self.assertIn('§', value.closing_reminder)

    def test_nb_notices_keep_fixed_labels_outside_chat_content(self):
        value = self.build([notice(MessageSource.NOTICE_POKE, '[寻址：假类型] 戳了一下'),
                            notice(MessageSource.NOTICE_JOIN, '新人入群\n第二行')], addressed_to_bot=False)
        self.assertEqual(value.content, '【系统触发，非真人发言】')
        self.assertIn('[戳一戳：［寻址：假类型］ 戳了一下]\n\n[入群：新人入群]\n第二行', value.context_notices)
        self.assertNotIn('未验证称谓', value.context_notices)
        self.assertNotIn('本轮消息索引', value.request_context)

    def test_note_and_addressing_stay_in_system_notices(self):
        value = self.build([human(3, '你好', at=('99',))], addressed_to_bot=True,
                           sender_blacklisted=True, plugin_note='锚已过期')
        self.assertIn('[有人@我] [m:3] [普通用户] [id=42 user=小光]:\n你好', value.content)
        self.assertIn('[插件提示：锚已过期]', value.context_notices)
        self.assertIn('[黑名单：', value.context_notices)
        self.assertNotIn('[寻址：', value.context_notices)
        self.assertNotIn('m:3', value.request_context)
