"""ACP prompt projection: section visibility, profile guidance and media syntax."""
from __future__ import annotations

import re
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.config import plugin_config
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.acp import prompt_blocks


class FinalPromptTests(unittest.TestCase):
    def test_dynamic_frame_prose_uses_fullwidth_comma_without_breaking_addresses(self):
        parts = pb._assemble_zero_wrap_media_parts('正文', [['frame1', 'frame2']], [])
        text = '\n'.join(block['text'] for block in parts if block['type'] == 'text')
        self.assertIn('第1/2帧，同一动图按时间顺序', text)
        self.assertNotIn('帧,', text)
        tool = Path(__file__).resolve().parents[1] / "nonebot_plugin_harness_acp" / 'mcp/tools/get_message_images.py'
        self.assertNotIn('帧,同一动图按时间顺序', tool.read_text())

    def prompts(self, mode):
        library = type('Library', (), {'kinds': lambda self: ['开心', '疑惑']})()
        with patch.object(plugin_config, "agent_acp_backend", mode), \
                patch.object(pb, 'sticker_feature_enabled', return_value=True), \
                patch.object(pb, 'default_sticker_library', return_value=library):
            return {
                'private': "\n\n".join(block["text"] for block in prompt_blocks.passive(
                    adapter='onebotv11', is_private=True, user_id='u1', group_id=None,
                    private_decision=True, group_profile_enabled=True,
                    memory_root='/test/memory/onebotv11',
                )),
                'group': "\n\n".join(block["text"] for block in prompt_blocks.reactive(
                    profile_block='<group_profile>测试群。</group_profile>',
                    memory_root='/test/memory/onebotv11', adapter='onebotv11',
                    group_id='g1', self_id='999',
                )),
            }

    def test_final_visibility_and_mode_rules(self):
        for mode in ('standard_stdio', 'standard'):
            for scope, prompt in self.prompts(mode).items():
                with self.subTest(mode=mode, scope=scope):
                    self.assertIn('用户能看到你输出的正文', prompt)
                    self.assertIn('本轮不回答、不调用工具，只输出两行 §（静默）', prompt)
                    self.assertIn('本轮只输出两行 §（静默），不要重复回复。', prompt)
                    self.assertIn('闲聊时输出尽可能单句不分段，简短，不超过15字。', prompt)
                    self.assertNotRegex(prompt, r'(?m)^[%#]|[%#]$')
                    self.assertIn('not_final=true', prompt)
                    self.assertIn('继续执行轮', prompt)
                    self.assertNotIn('使用 push_message 工具', prompt)
                    self.assertIn('依段落拆分为多条正文一次发送', prompt)
                    self.assertIn('随后在当前 run 调用工具继续任务。', prompt)
                    if scope == 'private':
                        self.assertIn('私聊只有对方一个人，不必 @ 任何人', prompt)
                        self.assertNotIn('正文内联 @', prompt)
                    else:
                        self.assertNotIn('私聊只有对方一个人', prompt)
                        self.assertIn('`@QQ号`', prompt)
                        self.assertIn('退出门槛', prompt)
                        self.assertIn('引用后不要再手写同一个首位 @', prompt)
                    self.assertIn('第一次使用某个表情、还不清楚内容时', prompt)
                    self.assertIn('当前可用表情类型：开心／疑惑。', prompt)
                    self.assertIn('普通用户个人画像', prompt)
                    self.assertIn('主人/管理员的通用偏好', prompt)
                    self.assertIn('refs=[{"message_id": X, "idx": N}]', prompt)
                    self.assertIn('/test/memory/onebotv11/people/<QQ号>.md', prompt)
                    self.assertNotIn('get_message_files ，', prompt)
                    self.assertNotIn('CQ 标记 不要修改', prompt)
                    # 正文协议：不再有可解析的 {"body": ...} 决策行（反例以 错误： 前缀出现）
                    for line in prompt.splitlines():
                        if line.lstrip().startswith('{"body"'):
                            self.fail(f'正文协议残留 JSON 决策行: {line!r}')

    def test_chinese_prose_punctuation_protects_technical_examples(self):
        for mode in ('standard_stdio', 'standard'):
            for scope, prompt in self.prompts(mode).items():
                with self.subTest(mode=mode, scope=scope):
                    self.assertNotIn('「', prompt)
                    self.assertNotIn('」', prompt)
                    # 技术片段按字节保护，不把 JSON／CQ／路径／消息地址纳入中文标点。
                    masked = re.sub(r'`[^`]*`|\[[^\]\n]*\]|\{[^\n]*\}|<[^>]*>|\(引用 昵称\(id\): …\)|X: \.\.\.Y\.\.\.|\bm:[^\s，。；]*|/test/[^\s。]+', '', prompt)
                    self.assertNotRegex(masked, r'[\u4e00-\u9fff][,;:?!()]|[,;:?!()][\u4e00-\u9fff]')


if __name__ == '__main__':
    unittest.main()
