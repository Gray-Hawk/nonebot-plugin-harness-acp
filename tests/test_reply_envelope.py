"""分节符正文信封协议：解析矩阵、流式边界、提示词示例。

协议（取消共享分界）：单条 ``§\\nA\\n§``；两条 ``§\\nA\\n§\\n§\\nB\\n§``——每份正文
自己打开、自己闭合，闭合标记随当前正文消费。旧共享形态 ``§\\nA\\n§\\nB\\n§`` 不再解析成
两份（B 缺开头，丢弃），不留兼容协议。静默、严格整行 §、4000 字上限等语义不变。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401

from nonebot_plugin_harness_acp.core import prompt_protocol as pp  # noqa: E402
from nonebot_plugin_harness_acp.core import reply_sections as reply_sections  # noqa: E402

SEP = reply_sections.SEPARATOR


def unit(body: str) -> str:
    return f"{SEP}\n{body}\n{SEP}"


def batch(*bodies: str) -> str:
    """多份正文各自独立闭合：``§\\nA\\n§\\n§\\nB\\n§``。"""
    return "\n".join(unit(body) for body in bodies)


def legacy_batch(*bodies: str) -> str:
    """旧共享分界形态 ``§\\nA\\n§\\nB\\n§``（只用于负对照）。"""
    return SEP + "\n" + ("\n" + SEP + "\n").join(bodies) + "\n" + SEP




class EnvelopeParseTests(unittest.TestCase):
    """纯解析矩阵：闭合才发、静默只有一条规则、标记严格整行。"""

    def test_single_body(self) -> None:
        self.assertEqual(reply_sections.split_text_units(unit("正文")), ["正文"])

    def test_multiple_bodies_have_independent_envelopes(self) -> None:
        self.assertEqual(reply_sections.split_text_units(batch("A", "B")), ["A", "B"])
        self.assertEqual(
            reply_sections.split_text_units(batch("甲", "乙", "丙")), ["甲", "乙", "丙"]
        )

    def test_legacy_shared_boundary_is_no_longer_two_units(self) -> None:
        """旧共享形态 ``§\\nA\\n§\\nB\\n§`` 不再解析成两份：只有 A 完整闭合。"""
        from tests import test_acp_terminal_delivery as _e2

        with _e2._CapturedWarnings() as logs:
            self.assertEqual(reply_sections.split_text_units(legacy_batch("A", "B")), ["A"])
        self.assertIn("reason=missing_open", "\n".join(logs.messages))

    def test_silence_is_two_markers(self) -> None:
        self.assertEqual(reply_sections.split_text_units(f"{SEP}\n{SEP}"), [])

    def test_silence_is_only_markers_and_whitespace(self) -> None:
        for text in (f"{SEP}", f"{SEP}{SEP}", f"{SEP} {SEP}", f"{SEP}\n\n{SEP}", f" {SEP} \n {SEP} "):
            self.assertEqual(reply_sections.split_text_units(text), [], repr(text))
        # 去掉 § 与空白后还有内容就不是静默。
        self.assertEqual(reply_sections.split_text_units(f"{SEP}\n好\n{SEP}"), ["好"])

    def test_empty_segments_are_dropped_without_complaint(self) -> None:
        text = f"{SEP}\nA\n{SEP}\n{SEP}\nB\n{SEP}"
        self.assertEqual(reply_sections.split_text_units(text), ["A", "B"])

    def test_missing_open_drops_only_the_head(self) -> None:
        self.assertEqual(reply_sections.split_text_units(f"裸开头\n{SEP}\nB\n{SEP}"), ["B"])

    def test_missing_close_drops_the_tail(self) -> None:
        self.assertEqual(reply_sections.split_text_units(f"{SEP}\nA\n{SEP}\n裸尾巴"), ["A"])

    def test_bare_tail_after_the_last_close_warns_missing_open(self) -> None:
        """闭合行之后的游离正文：拒发之外还要留准确的 missing_open（可观测性）。"""
        from tests import test_acp_terminal_delivery as _e2

        with _e2._CapturedWarnings() as logs:
            self.assertEqual(
                reply_sections.split_text_units(f"{SEP}\nA\n{SEP}\n裸尾"), ["A"]
            )
        self.assertIn("reason=missing_open", "\n".join(logs.messages))

    def test_bare_tail_after_several_closed_envelopes_warns_once(self) -> None:
        from tests import test_acp_terminal_delivery as _e2

        with _e2._CapturedWarnings() as logs:
            self.assertEqual(
                reply_sections.split_text_units(batch("A", "B") + "\n裸尾"), ["A", "B"]
            )
        self.assertEqual(
            "\n".join(logs.messages).count("reason=missing_open"), 1, logs.messages
        )

    def test_silence_after_close_is_not_a_stray(self) -> None:
        """闭合后只剩空白不是缺开头：静默不报错。"""
        from tests import test_acp_terminal_delivery as _e2

        with _e2._CapturedWarnings() as logs:
            self.assertEqual(reply_sections.split_text_units(unit("A") + "\n\n"), ["A"])
        self.assertEqual(logs.messages, [])

    def test_no_marker_is_not_a_body(self) -> None:
        for text in ("你好", "第一行\n第二段", '{"body":"旧信封"}'):
            self.assertEqual(reply_sections.split_text_units(text), [], text)

    def test_half_line_markers_are_plain_text(self) -> None:
        for line in (f"{SEP}内容", f"内容{SEP}", f"a{SEP}b"):
            body = f"甲\n{line}\n乙"
            self.assertEqual(reply_sections.split_text_units(unit(body)), [body], line)

    def test_spaced_markers_are_plain_text(self) -> None:
        for line in (f" {SEP}", f"{SEP} ", f" {SEP} "):
            body = f"甲\n{line}\n乙"
            self.assertEqual(reply_sections.split_text_units(unit(body)), [body], line)

    def test_fenced_marker_closes_the_unit_and_drops_the_rest(self) -> None:
        # 代码围栏没有豁免：围栏内独立整行 § 同样闭合当前正文；闭合后剩下的
        # “```”缺自己的开头，照旧丢弃。
        self.assertEqual(reply_sections.split_text_units(unit("```\n§\n```")), ["```"])

    def test_over_limit_is_fail_closed(self) -> None:
        with self.assertRaises(reply_sections.TextUnitsError) as ctx:
            reply_sections.split_text_units(unit("长" * (reply_sections.MAX_BODY_CHARS + 1)))
        self.assertEqual(ctx.exception.reason, "body_overflow")

    def test_decision_and_unit_helpers_share_the_parser(self) -> None:
        text = batch("甲", "乙")
        self.assertEqual([d["body"] for d in reply_sections.decisions_from_text(text)], ["甲", "乙"])
        self.assertEqual([u["body"] for u in reply_sections.units_from_text(text)], ["甲", "乙"])








class EnvelopePromptTests(unittest.TestCase):
    """提示词与解析器同批：私聊与群聊都要写明信封，示例能被真解析器读成正文。"""

    def renders(self) -> dict[str, str]:
        return {
            "group": pp.render_decision_protocol(group_rules="群规"),
            "private": pp.render_decision_protocol(),
        }

    def test_both_prompts_state_the_envelope(self) -> None:
        for name, prompt in self.renders().items():
            with self.subTest(block=name):
                self.assertIn("以独立一行 § 开头，以独立一行 § 结尾", prompt)
                self.assertIn("只有被两个 § 完整包住的段才会发出去", prompt)
                self.assertIn("缺开头或缺结尾 § 的段一律不发", prompt)
                self.assertIn("只输出两行 §", prompt)
                self.assertIn("空输出", prompt)  # 明确空输出不再表示静默
                self.assertNotIn("没有 § 就是一条消息", prompt)
                self.assertNotIn("什么都没有输出", prompt)

    def test_prompt_multi_body_examples_are_independent(self) -> None:
        """多条示例必须与解析器同口径：每份自己打开、自己闭合，相邻处是两个 § 行。"""
        for name, prompt in self.renders().items():
            with self.subTest(block=name):
                self.assertNotIn("两条之间也单独写一行 §", prompt)
                self.assertNotIn("多条之间也单独写一行 §", prompt)
                self.assertIn("每份都要自己写开头和结尾", prompt)
                block = _example_block(prompt, "- 三条连发")
                self.assertEqual(
                    block,
                    f"{SEP}\n第一句\n{SEP}\n{SEP}\n第二句\n{SEP}\n{SEP}\n第三句\n{SEP}",
                )

    def test_prompt_three_body_example_parses_to_three(self) -> None:
        for name, prompt in self.renders().items():
            with self.subTest(block=name):
                block = _example_block(prompt, "- 三条连发")
                self.assertEqual(reply_sections.split_text_units(block), ["第一句", "第二句", "第三句"])

    def test_prompt_silence_example_is_silent(self) -> None:
        for name, prompt in self.renders().items():
            with self.subTest(block=name):
                block = _example_block(prompt, "- 静默（本轮什么都不说）")
                self.assertEqual(block, f"{SEP}\n{SEP}")
                self.assertEqual(reply_sections.split_text_units(block), [])

    def test_prompt_literal_marker_example_is_plain_text(self) -> None:
        prompt = self.renders()["group"]
        block = _example_block(prompt, "- 正文里要显示一行 §")
        # 中间那一行末尾多一个空格 → 不是标记，整段是一份正文。
        self.assertEqual(reply_sections.split_text_units(block), ["第一行\n§ \n第三行"])

    def test_prompt_uses_real_multiline_examples_not_escapes(self) -> None:
        for name, prompt in self.renders().items():
            with self.subTest(block=name):
                self.assertNotIn("§\\n", prompt)
                self.assertNotIn("\\n§", prompt)


def _example_block(prompt: str, header: str) -> str:
    """取“正误示例”里某一节的正确示例（从第一行独立 § 开始到空行结束）。"""
    start = prompt.index(header)
    body = prompt[start:]
    body = body[body.index("正确："):]
    body = body.split("\n\n")[0]
    lines = [line for line in body.split("\n")[1:]]
    # 丢掉 § 之前的说明文字
    while lines and lines[0].strip() != SEP:
        lines.pop(0)
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
