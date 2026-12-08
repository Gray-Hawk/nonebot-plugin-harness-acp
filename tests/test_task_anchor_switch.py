"""任务锚总开关回归测试（实际行为 + 提示词拼装联动）。

覆盖：
- 正式配置键 task_anchor_enabled 缺省 True；模板/样例真实写出默认值；
- 缺省开启 与 显式开启 逐字节同形；显式关闭时 ACP、
  群聊／私聊、系统提示与 user content 都不再出现锚说明与锚操作示例；
- 关闭时存量锚只隐藏不清理，重新开启后按原规则恢复；
- submit_control 的四个锚字段关闭时无实际副作用，non-anchor 控制不受影响；
"""
from __future__ import annotations

import re
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from tests._acp_scopes import attached_scope
from nonebot_plugin_harness_acp.config import plugin_config
from nonebot_plugin_harness_acp.core import chat_config as cc
from nonebot_plugin_harness_acp.core import config_templates as ct

from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.acp import prompt_blocks
from nonebot_plugin_harness_acp.core.active_session import (
    ActiveSessionManager,
    AnchorRecord,
    Participant,
)
from nonebot_plugin_harness_acp.core.decision_contract import ANCHOR_FIELD_NAMES

from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from scripts._prompt_probe import anchor_prompt_residue
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.mcp.tools.control import (
    SubmitControlInput,
    submit_control_impl,
)


NOW = 1_800_000_000_000
_TIME_RE = re.compile(r"current_time: .*|（当前时间：.*）")


def _commit(enabled: bool) -> None:
    """走真实重载入口：提交一份新的 chat_config 快照。"""
    cc._store.commit(cc.parse_chat_config({"task_anchor_enabled": enabled}))


def _norm(text: str) -> str:
    """抹掉按分钟变化的当前时间行，便于逐字节比较。"""
    return _TIME_RE.sub("T", text)


def _row_obj() -> BufferedMessage:
    return BufferedMessage(
        ts=NOW - 1000, adapter="onebotv11", group_id="g1", user_id="10001",
        nickname="主人", content="帮我盯一下这件事", origin=MessageOrigin.human(),
        id=201,
    )


def _anchor() -> AnchorRecord:
    return AnchorRecord(
        participants=[Participant(user_id="10001", nickname="主人", joined_ts=NOW - 60_000)],
        text="帮我盯一下这件事", ts=NOW - 60_000, m_id=201,
    )


def _render(mode: str, enabled: bool | None) -> dict[str, str]:
    if enabled is not None:
        _commit(enabled)
    with patch.object(plugin_config, "agent_acp_backend", mode), \
            patch.object(pb, "sticker_feature_enabled", return_value=False):
        out = {
            "group_system": "\n\n".join(block["text"] for block in prompt_blocks.reactive(
                adapter="onebotv11", group_id="g1", self_id="999",
                self_nickname="小桥",
            )),
            "private_system": "\n\n".join(block["text"] for block in prompt_blocks.passive(
                adapter="onebotv11", is_private=True, user_id="u1", group_id=None,
                private_decision=True,
            )),
            "group_user": pb.build_reactive_user_content(
                addressed_to_bot=True,
                recent_messages=[], rows=[_row_obj()], current_image_urls=[],
                pinned_anchors=[_anchor()], now_ms=NOW, self_id="999",
                adapter="onebotv11",
            ),
            "private_user": pb.build_passive_user_content(
                recent_messages=[], rows=[_row_obj()], current_image_urls=[],
                is_private=True, self_id="999", adapter="onebotv11",
            ),
        }
    group = out["group_user"]
    private = out["private_user"]
    out["group_user"] = "\n\n".join(filter(None, (
        group.request_context, group.pinned_tasks, group.closing_reminder)))
    out["private_user"] = private.request_context
    return out


class TaskAnchorConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())

    def test_default_is_on(self) -> None:
        self.assertIs(cc.ChatConfig().task_anchor_enabled, True)
        self.assertIs(cc.load_chat_config().task_anchor_enabled, True)

    def test_parse_reads_false(self) -> None:
        self.assertIs(cc.parse_chat_config({"task_anchor_enabled": False}).task_anchor_enabled, False)
        self.assertIs(cc.parse_chat_config({}).task_anchor_enabled, True)

    def test_template_and_example_state_real_default(self) -> None:
        spec = ct.TARGET_KEYS["task_anchor_enabled"]
        self.assertEqual(spec, {"file": "chat_config.yaml", "default": True, "type": "bool"})
        self.assertIn("task_anchor_enabled: true", ct.CHAT_CONFIG_TEMPLATE)
        from pathlib import Path

        example = (Path(__file__).resolve().parents[1] / "chat_config.example.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("task_anchor_enabled: true", example)


class TaskAnchorPromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())

    def test_default_on_matches_explicit_on(self) -> None:
        for mode in ("standard", "standard_stdio"):
            with self.subTest(mode=mode):
                cc._store.commit(cc.ChatConfig())
                default = _render(mode, None)
                _commit(True)
                explicit = _render(mode, True)
                for name in ("group_system", "private_system", "group_user", "private_user"):
                    self.assertEqual(_norm(default[name]), _norm(explicit[name]), f"{mode}/{name}")

    def test_on_keeps_anchor_guidance(self) -> None:
        for mode in ("standard", "standard_stdio"):
            with self.subTest(mode=mode):
                rendered = _render(mode, True)
                self.assertTrue(anchor_prompt_residue(rendered["group_system"]))
                self.assertIn("<pinned_tasks>", rendered["group_user"])
                self.assertIn("任务锚", rendered["private_system"])

    def test_off_removes_guidance_and_pinned_block(self) -> None:
        for mode in ("standard", "standard_stdio"):
            with self.subTest(mode=mode):
                rendered = _render(mode, False)
                for name, text in rendered.items():
                    self.assertEqual(anchor_prompt_residue(text), [], f"{mode}/{name}")
                    self.assertNotIn("<pinned_tasks>", text)
                self.assertNotIn("pin_anchor", rendered["group_system"])
                self.assertNotIn(ANCHOR_FIELD_NAMES[0], rendered["private_system"])

    def test_off_keeps_non_anchor_controls(self) -> None:
        rendered = _render("standard", False)
        group = rendered["group_system"]
        self.assertIn("should_exit_active=true 表示这轮谈完了要退窗。", group)
        self.assertIn("reply_to 填 `m:<id>`", group)
        self.assertIn("需要引用消息或提前退窗时", group)
        self.assertIn("退窗只在群活跃态生效。", rendered["private_system"])
        # 段落结构与正文协议其余部分不变：分节符信封、控制工具只登记等仍在。
        self.assertIn("只有被两个 § 完整包住的段才会发出去", group)
        self.assertIn("控制工具只登记，不直接发消息，也不会自己退窗。", group)

    def test_off_renders_expected_block_constants(self) -> None:
        """开关选择的是现成常量：开启/关闭分别锚到既有块与去锚块。"""
        _commit(True)
        with patch.object(plugin_config, "agent_acp_backend", "standard"), \
                patch.object(pb, "sticker_feature_enabled", return_value=False):
            on = "\n\n".join(block["text"] for block in prompt_blocks.reactive(
                adapter="onebotv11", group_id="g1", self_id="999"))
            _commit(False)
            off = "\n\n".join(block["text"] for block in prompt_blocks.reactive(
                adapter="onebotv11", group_id="g1", self_id="999"))
        self.assertTrue(on.startswith(pb._GROUP_PROTOCOL))
        self.assertTrue(off.startswith(pb._GROUP_PROTOCOL_NO_ANCHOR))
        self.assertNotEqual(
            pb._GROUP_PROTOCOL, pb._GROUP_PROTOCOL_NO_ANCHOR
        )
        # 去锚块不得反向污染开启块。
        self.assertIn("pin_anchor", pb._GROUP_PROTOCOL)

    def test_user_reminder_follows_switch(self) -> None:
        on = _render("standard", True)["group_user"]
        off = _render("standard", False)["group_user"]
        self.assertIn("需要引用／退窗／锚控制时先调 submit_control 登记", on)
        self.assertIn("需要引用／退窗控制时先调 submit_control 登记", off)
        self.assertNotIn("锚控制", off)



class TaskAnchorRestoreTests(unittest.TestCase):
    """关闭只隐藏，不清理；重开按原规则恢复。"""

    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())
        self.manager = ActiveSessionManager()
        self.session = self.manager.trigger("onebotv11", "g1", "u1", now_ms=NOW)
        self.record = AnchorRecord(
            participants=[Participant(user_id="u1", nickname="u1", joined_ts=NOW)],
            text="原始委托", ts=NOW, m_id=42,
        )
        self.assertTrue(self.manager.pin_anchor(
            self.session, self.record, master_ids=set(), max_age_ms=60_000, now_ms=NOW,
        ))

    def test_off_hides_but_keeps_and_reopen_restores(self) -> None:
        _commit(False)
        # 关闭时 handler 不读锚 → 提示词里没有 pinned 块。
        off_prompt = pb.build_reactive_user_content(
            addressed_to_bot=True, recent_messages=[], rows=[_row_obj()], current_image_urls=[],
            pinned_anchors=[self.record], now_ms=NOW, self_id="999", adapter="onebotv11",
        )
        self.assertNotIn("<pinned_tasks>", off_prompt.pinned_tasks)
        # 状态仍在（读取路径本身不删数据）。
        self.assertEqual(self.manager.pinned_commissioners("onebotv11", "g1"), {"u1"})
        # 重新开启：同一份锚按原规则读回并渲染。
        _commit(True)
        anchors = self.manager.get_anchors("onebotv11", "g1", NOW, max_age_ms=60_000)
        self.assertEqual([a.text for a in anchors], ["原始委托"])
        self.assertEqual(anchors[0].m_id, 42)
        on_prompt = pb.build_reactive_user_content(
            addressed_to_bot=True, recent_messages=[], rows=[_row_obj()], current_image_urls=[],
            pinned_anchors=anchors, now_ms=NOW, self_id="999", adapter="onebotv11",
        )
        self.assertIn("<pinned_tasks>", on_prompt.pinned_tasks)
        self.assertIn("原始委托", on_prompt.pinned_tasks)


class TaskAnchorToolGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(cc._store.commit, cc.ChatConfig())

    def _call(self, **kwargs):
        inp = SubmitControlInput(adapter="onebotv11", group_id="g1", **kwargs)
        return submit_control_impl(inp, scope=attached_scope(inp.adapter, inp.group_id, inp.user_id), interface="acp-standard")

    def test_anchor_only_call_is_an_honest_failure(self) -> None:
        _commit(False)
        result = self._call(pin_anchor=True)
        self.assertFalse(result.ok)
        self.assertFalse(result.registered)
        self.assertEqual(result.ignored_fields, ["pin_anchor"])
        self.assertIn("task_anchor_enabled=false", result.error or "")
        self.assertEqual((result.pending, result.control), (0, {}))

    def test_mixed_call_keeps_non_anchor_fields(self) -> None:
        _commit(False)
        result = self._call(
            reply_to="m:7", should_exit_active=True, pin_anchor=True,
            release_anchor="u2", answer_anchor="all", anchor_merge="u2",
        )
        self.assertTrue(result.ok)
        self.assertTrue(result.registered)
        self.assertEqual(result.fields, ["reply_to", "should_exit_active"])
        self.assertEqual(
            result.ignored_fields,
            ["pin_anchor", "release_anchor", "answer_anchor", "anchor_merge"],
        )
        self.assertEqual(
            result.control,
            {"reply_to": "m:7", "should_exit_active": True},
        )

    def test_non_anchor_control_unchanged_when_off(self) -> None:
        _commit(False)
        result = self._call(reply_to="m:9")
        self.assertTrue(result.ok)
        self.assertEqual(result.ignored_fields, [])
        self.assertEqual(result.control, {"reply_to": "m:9"})

    def test_enabled_switch_keeps_full_anchor_registration(self) -> None:
        _commit(True)
        result = self._call(pin_anchor=True, answer_anchor="all")
        self.assertTrue(result.ok)
        self.assertEqual(result.ignored_fields, [])
        self.assertEqual(
            result.control, {"pin_anchor": True, "answer_anchor": "all"},
        )


if __name__ == "__main__":
    unittest.main()
