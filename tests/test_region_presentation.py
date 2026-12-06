"""NB's non-human notices and ACP user content remain separate."""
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
                self.assertEqual(value.content[0], {'type': 'text', 'text': f'{prefix} 看看'})
                self.assertEqual([b['type'] for b in value.content], ['text', 'image_url'])
                self.assertIn('[m:41]#0', value.recent_references)
                self.assertIn('正文第1-2行', value.recent_references)
                self.assertNotIn(prefix, value.recent_references)
                self.assertNotIn('普通历史正文', value.recent_references)

    def build(self, rows, *, history=(), **kw):
        with patch.object(pb, '_current_time_str', return_value='2026-12-02 周三 12:00'):
            return pb.build_reactive_user_content(rows=rows, recent_messages=history,
                                                  current_image_urls=[], adapter='onebotv11',
                                                  self_id='99', **kw)

    def test_human_payload_stays_unwrapped(self):
        value = self.build([human(3, '第一句\n第二行'), human(4, '第二句')],
                           history=[human(2, '较新历史'), human(1, '较早历史')], addressed_to_bot=False)
        self.assertEqual(value.content, '第一句\n第二行\n第二句')
        self.assertEqual(value.context_notices, '')
        self.assertTrue(value.request_context.startswith('（当前时间：2026-12-02'))
        indices = [value.request_context.index(f'm:{i}') for i in range(1, 5)]
        self.assertEqual(indices, sorted(indices))
        self.assertIn('正文第1-2行', value.request_context)
        self.assertIn('正文第3行', value.request_context)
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
        self.assertEqual(value.content, '你好')
        self.assertIn('[插件提示：锚已过期]', value.context_notices)
        self.assertIn('[黑名单：', value.context_notices)
        self.assertNotIn('[寻址：', value.context_notices)
        self.assertIn('m:3', value.request_context)
