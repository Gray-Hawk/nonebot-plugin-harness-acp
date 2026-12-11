"""最新版提示专项回归：分段注入兼容、去重、语义保真与接口隔离。

不连接任何生产服务；所有配置状态均在用例内隔离还原。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.config import plugin_config
from nonebot_plugin_harness_acp.core import chat_config as cc
from nonebot_plugin_harness_acp.core import decision_contract as dc
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.acp import prompt_blocks
from nonebot_plugin_harness_acp.core.acp.v2 import V2Client
from nonebot_plugin_harness_acp.core import reply_sections as sections
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from scripts._prompt_probe import anchor_prompt_residue

SAMPLE_MEMORY_ROOT = "/test/memory/onebotv11"
SAMPLE_PROFILE = (
    "<group_profile>\n"
    "群名：测试技术交流群\n"
    "定位：日常技术讨论与闲聊群，气氛轻松。\n"
    "群规：尊重他人，不刷屏。\n"
    "</group_profile>"
)
FAKE_STICKER_LIB = type(
    "FakeStickerLib", (), {"kinds": lambda self: ["开心", "疑惑", "无语", "委屈", "赞同"]}
)()


RESERVED_SECTION_MARKERS = (
    "<!-- hermes-plugin-sections:",
    "<!-- hermes-plugin-section-chars:",
)


def _render_blocks(
    backend: str,
    scope: str,
    *,
    anchor: bool = True,
    sticker: bool = False,
    profile: bool = False,
    private_routing: bool = False,
    self_nickname: str = "小桥",
) -> list[dict]:
    cc._store.commit(cc.parse_chat_config({"task_anchor_enabled": anchor}))
    with patch.object(plugin_config, "agent_acp_backend", backend), \
            patch.object(pb, "sticker_feature_enabled", return_value=sticker), \
            patch.object(pb, "default_sticker_library", return_value=FAKE_STICKER_LIB):
        if scope == "group":
            return prompt_blocks.reactive(
                profile_block=SAMPLE_PROFILE if profile else None,
                group_profile_enabled=profile,
                memory_root=SAMPLE_MEMORY_ROOT if profile else None,
                adapter="onebotv11",
                group_id="90002",
                self_id="90001",
                self_nickname=self_nickname,
            )
        return prompt_blocks.passive(
            adapter="onebotv11",
            is_private=True,
            user_id="10001",
            group_id=None,
            private_decision=True,
            profile_block=None,
            group_profile_enabled=private_routing,
            memory_root=SAMPLE_MEMORY_ROOT if private_routing else None,
        )


def _render_system(
    backend: str,
    scope: str,
    *,
    anchor: bool = True,
    sticker: bool = False,
    profile: bool = False,
    private_routing: bool = False,
    self_nickname: str = "小桥",
) -> str:
    return "\n\n".join(
        block["text"]
        for block in _render_blocks(
            backend,
            scope,
            anchor=anchor,
            sticker=sticker,
            profile=profile,
            private_routing=private_routing,
            self_nickname=self_nickname,
        )
    )


class PromptLatestBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())

    def test_acp_system_prompt_blocks_are_segmentable_for_standard_append(self) -> None:
        client = object.__new__(V2Client)
        client.capabilities = {"session": {"systemPrompt": {}}}
        client._mcp_server = None
        cases = [
            ("group_default", "group", dict(anchor=True)),
            ("group_no_anchor", "group", dict(anchor=False)),
            ("group_all_opts", "group", dict(anchor=True, sticker=True, profile=True)),
            ("private_default", "private", dict(anchor=True)),
            ("private_all_opts", "private", dict(anchor=True, sticker=True, private_routing=True)),
        ]
        for label, scope, kwargs in cases:
            with self.subTest(case=label):
                blocks = _render_blocks("standard", scope, **kwargs)
                self.assertTrue(blocks)
                params = client._setup_params("/tmp", blocks)
                sp = params["systemPrompt"]
                self.assertEqual(sp["mode"], "append")
                self.assertNotIn("_meta", sp)
                self.assertEqual(len(sp["content"]), len(blocks))
                for block in sp["content"]:
                    self.assertEqual(block["type"], "text")
                    text = block["text"]
                    self.assertTrue(text.strip())
                    self.assertNotIn("\x00", text)
                    text.encode("utf-8")
                    for marker in RESERVED_SECTION_MARKERS:
                        self.assertNotIn(marker, text)

    def test_acp_deduplicates_input_structure_and_keeps_system_out_of_user_body(self) -> None:
        prompt = _render_system("standard", "group", anchor=True)
        self.assertEqual(prompt.count("【输入构成】"), 1)
        # 聊天区形态只在静态输入说明里描述一次，不重复成第二份结构说明；
        # 区域标记已彻底移除，改由静态说明交代“每轮仅含未推送新消息”。
        self.assertNotIn("<聊天消息区域起始>", prompt)
        self.assertNotIn("<聊天消息区域结束>", prompt)
        self.assertNotIn("消息正文按发生顺序逐条排开", prompt)
        self.assertIn("每轮仅含未推送新消息（更早见会话历史）", prompt)
        self.assertIn("私聊对方 `[m:<id>]:`、己 `[m:<id>] [我]:`", prompt)
        self.assertIn("`(引用 m:<id>)` 为已推送引用", prompt)
        self.assertIn("get_recent_messages(message_ids=[id])", prompt)

        row = BufferedMessage(
            ts=1_700_000_000_000,
            adapter="onebotv11",
            group_id="90002",
            user_id="10001",
            nickname="小光",
            content="帮我查一下今天的日志",
            origin=MessageOrigin.human(),
            id=101,
        )
        with patch.object(plugin_config, "agent_acp_backend", "standard"):
            turn = pb.build_reactive_user_content(
                addressed_to_bot=True,
                recent_messages=[],
                rows=[row],
                current_image_urls=[],
                self_id="90001",
                adapter="onebotv11",
            )
        self.assertNotIn("<聊天消息区域起始>", turn.content)
        self.assertIn("[m:101] [普通用户] [id=10001 user=小光]:\n帮我查一下今天的日志", turn.content)
        self.assertNotIn("<decision_protocol>", str(turn.content))
        self.assertNotIn("submit_control", str(turn.content))


class PromptLatestSemanticFidelityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())

    def test_acp_group_preserves_all_tools_fields_and_core_rules(self) -> None:
        prompt = _render_system("standard", "group", anchor=True, sticker=True, profile=True)
        required_tokens = [
            # 分节与控制协议
            "§",
            "submit_control",
            "reply_to",
            "`m:<id>`",
            "not_final=true",
            "should_exit_active=true",
            "pin_anchor=true",
            "release_anchor",
            "answer_anchor",
            "anchor_merge",
            # 工具与寻址
            "get_message_images",
            "get_background_tasks",
            "poke_user",
            "get_message_files",
            'refs=[{"message_id": X, "idx": N}]',
            "browse_group_files",
            "folder_id",
            "file_id",
            "download_group_file",
            "local_path",
            "error",
            # 表情库
            "search_sticker_library",
            "preview_sticker",
            "表情=ID",
            "当前可用表情类型：开心／疑惑／无语／委屈／赞同。",
            # 身份与归属与纪律
            "<session_context>",
            "<pinned_tasks>",
            "<系统通知区域起始>",
            "<系统通知区域结束>",
            "[有人@我]",
            "[寻址：…]",
            "[黑名单：…]",
            "[其他BOT]",
            "提及<id>",
            "`@QQ号`",
            "[CQ:at,…]",
            "[CQ:poke,…]",
            "id= 在最前、昵称在 user= 之后",
            "SOUL",
            "自我归因",
            "不脑补归因",
            "图非工单",
            "退出门槛",
            "主人/管理指令优先",
            # 记忆路由
            "【群记忆写入路由】",
            f"{SAMPLE_MEMORY_ROOT}/people/<QQ号>.md",
            "groups/<群号>.md",
            "identities.csv",
            "people/<主档QQ>.md",
            "write_file",
            "memory 工具",
        ]
        for token in required_tokens:
            with self.subTest(token=token):
                self.assertIn(token, prompt)

        # Ordinary reply guidance does not direct users to proactive tools.
        self.assertNotIn("push_message", prompt)
        self.assertNotIn("request_continuation", prompt)

    def test_examples_match_real_parser(self) -> None:
        prompt = _render_system("standard", "group", anchor=True)
        self.assertEqual(
            sections.split_text_units("§\n第一句\n§\n§\n第二句\n§\n§\n第三句\n§"),
            ["第一句", "第二句", "第三句"],
        )
        self.assertEqual(sections.split_text_units("§\n§"), [])
        self.assertIn("§\n第一行\n§ \n第三行\n§", prompt)
        self.assertEqual(
            sections.split_text_units("§\n第一行\n§ \n第三行\n§"),
            ["第一行\n§ \n第三行"],
        )

    def test_anchor_off_leaves_zero_residue_across_all_modes(self) -> None:
        for mode in ("standard", "standard_stdio"):
            for scope in ("group", "private"):
                with self.subTest(mode=mode, scope=scope):
                    prompt = _render_system(mode, scope, anchor=False)
                    self.assertEqual(anchor_prompt_residue(prompt), [])

    def test_reply_reference_contract_preserved(self) -> None:
        self.assertEqual(dc.parse_reply_to("m:42"), 42)
        self.assertIsNone(dc.parse_reply_to("42"))
if __name__ == "__main__":
    unittest.main()
