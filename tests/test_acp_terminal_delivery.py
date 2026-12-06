"""ACP 纯文本终态（多份）切分、整批计划与按份交付。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests._ledger_assertions import list_components
from tests import _bootstrap  # noqa: E402,F401

from nonebot_plugin_harness_acp.core import reply_sections as reply_sections  # noqa: E402
from nonebot_plugin_harness_acp.core.reply_sections import (  # noqa: E402
    MAX_BODY_CHARS,
    SEPARATOR,
    TextUnitsError,
    decisions_from_text,
    split_text_units,
    units_from_text,
)
from nonebot_plugin_harness_acp.core.delivery_plan import (  # noqa: E402
    TerminalPlanError,
    build_batch_plan,
    observed_batch_contexts as prepare_terminal_batch,
    units_from_decisions,
)
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger  # noqa: E402
from nonebot_plugin_harness_acp.core.control_intent import ControlQueue

# Input to the stubbed ACP host boundary; never used by production.
fixture_controls = ControlQueue()


def units_from_output(text):
    if not text.strip():
        return None
    try:
        return units_from_text(text)
    except TextUnitsError:
        return None


def _intent(tracker, identity):
    tracker.register_intent(delivery_id=identity, idempotency_key=identity,
                            scope_key='qqtpc:group:g1', session_key='sess',
                            source_event_id=None, delivery_generation=0, transport='standard')


def _publish(tracker, identity, plan, components):
    tracker.publish_delivery(delivery_id=identity, session_id='sess', admission_id=None,
                             prompt_id=None, plan=plan, components=components)


def _publish_fixture_result(tracker, result, key):
    """Model the Host boundary: bind controls, then publish the whole batch."""
    from nonebot_plugin_harness_acp.core import control_intent

    for decision in result.terminal_decisions or []:
        if decision.get('should_reply'):
            control_intent.bind_control(decision, key, queue=fixture_controls)
        decision['reply_to'] = control_intent.control_value(decision, 'reply_to')
    if not isinstance(tracker, DeliveryLedger) or not result.run_id or tracker.get_delivery(result.run_id) is None:
        return
    pairs = units_from_decisions(result.terminal_decisions)
    plan, components = build_batch_plan([unit for _, unit in pairs]) if pairs else (None, ())
    _publish(tracker, result.run_id, plan, components)


def unit(control: dict | None = None, body: str = "正文") -> str:
    """分节符信封：一份正文 = 开头一行 § + 正文 + 结尾一行 §（control 只为保留调用形状）。"""
    return f"{SEPARATOR}\n{body}\n{SEPARATOR}"


def batch(*pairs) -> str:
    """多份正文各自独立闭合：每份自己写开头和结尾。"""
    bodies = [str(body) for _control, body in pairs]
    return "\n".join(f"{SEPARATOR}\n{body}\n{SEPARATOR}" for body in bodies)


def decisions(*bodies) -> list[dict]:
    """正文 → 决策序列（空正文不产生决策，也不占发送序）。"""
    return [{"body": body, "should_reply": True} for body in bodies if str(body).strip()]


class _CapturedWarnings:
    """捕获 nonebot(loguru) 的 WARNING 文本，用来断言不可发送段确实留了可见日志。"""

    def __enter__(self) -> "_CapturedWarnings":
        from nonebot import logger

        self.messages: list[str] = []
        self._sink = logger.add(
            lambda message: self.messages.append(message.record["message"]),
            level="WARNING",
        )
        return self

    def __exit__(self, *exc) -> bool:
        from nonebot import logger

        logger.remove(self._sink)
        return False


class TextUnitTests(unittest.TestCase):
    """正文切分：分节符信封，只有完整闭合的段才是正文。"""

    def test_single_sentence_is_one_unit(self) -> None:
        self.assertEqual(split_text_units(unit({}, "你好")), ["你好"])

    def test_multiline_without_separator_stays_one(self) -> None:
        body = "第一行\n\n第二段\n第三行"
        self.assertEqual(split_text_units(unit({}, body)), [body])

    def test_three_units_in_order(self) -> None:
        self.assertEqual(
            split_text_units(unit({}, "甲") + "\n" + unit({}, "乙") + "\n" + unit({}, "丙")),
            ["甲", "乙", "丙"],
        )
        self.assertEqual(
            split_text_units(batch(({}, "甲"), ({}, "乙"), ({}, "丙"))), ["甲", "乙", "丙"]
        )

    def test_inline_separator_is_literal(self) -> None:
        self.assertEqual(split_text_units(unit({}, "第 3 节 §3")), ["第 3 节 §3"])
        self.assertEqual(split_text_units(unit({}, "§ 内容")), ["§ 内容"])

    def test_separator_with_spaces_is_literal(self) -> None:
        # 严格整行匹配：分节符前后只要多一个空格就是普通正文。
        for line in (" §", "§ ", " § "):
            body = f"甲\n{line}\n乙"
            self.assertEqual(split_text_units(unit({}, body)), [body])

    def test_fenced_separator_still_splits(self) -> None:
        # 唯一规则：整行严格等于 § 就是标记；代码围栏不是例外，也不设转义／豁免。
        # 独立信封下围栏内的标记闭合当前正文，围栏剩下的一半缺开头，照旧丢弃。
        self.assertEqual(split_text_units(unit({}, "```\n§\n```")), ["```"])
        self.assertEqual(split_text_units(unit({}, "~~~\n§\n~~~")), ["~~~"])
        self.assertEqual(
            split_text_units(unit({}, "说明\n```\n甲\n§\n乙\n```")),
            ["说明\n```\n甲"],
        )

    def test_backslash_separator_line_is_plain_text(self) -> None:
        # 不设转义协议：`\§` 就是普通正文原样发送。
        self.assertEqual(split_text_units(unit({}, "\\§")), ["\\§"])

    def test_leading_trailing_and_repeated_separators_drop_empties(self) -> None:
        self.assertEqual(split_text_units("§\n甲\n§\n§\n乙\n§"), ["甲", "乙"])

    def test_bare_text_is_not_a_body(self) -> None:
        # 旧裸正文不保留兼容层：没有整行 § 就没有正文。
        for text in ("你好", "第一行\n第二段", '{"body":"旧信封"}', "第 3 节 §3"):
            self.assertEqual(split_text_units(text), [])
            self.assertEqual(reply_sections.units_from_text(text), [])

    def test_missing_open_or_close_is_not_a_body(self) -> None:
        # 缺开头：前导正文丢弃，闭合的 B 照发，并留一条可见 WARNING。
        with _CapturedWarnings() as logs:
            self.assertEqual(split_text_units("没开头\n§\nB\n§"), ["B"])
        self.assertIn("reason=missing_open", "\n".join(logs.messages))
        # 缺末尾：整段丢弃，同样留可见 WARNING。
        with _CapturedWarnings() as logs:
            self.assertEqual(split_text_units("§\nA"), [])
        self.assertIn("reason=missing_close", "\n".join(logs.messages))
        # 完全没有标记：既缺开头也缺末尾，报 no_marker 一条。
        with _CapturedWarnings() as logs:
            self.assertEqual(split_text_units("裸正文"), [])
        self.assertIn("reason=no_marker", "\n".join(logs.messages))

    def test_blank_and_whitespace_only_text_is_silent(self) -> None:
        for text in ("", "   ", "\n\n", "§", "§\n§", "§\n\n§", "§§", "§ §"):
            self.assertEqual(split_text_units(text), [])

    def test_silence_is_only_separators_and_whitespace(self) -> None:
        """静默只有一条规则：去掉 § 与空白后没有任何内容。"""
        # 任何只含 § 与空白的写法都是静默。
        for text in ("§", "§§", "§ §", "§\n§", " § \n § \n", "§\n\n\n§"):
            self.assertEqual(split_text_units(text), [], text)
        # 去掉 § 与空白后还有内容，就不是静默。
        for text in ("§\n§x\n§", "§\n好\n§"):
            self.assertEqual(split_text_units(text), ["§x"] if "§x" in text else ["好"], text)

    def test_over_limit_fails_closed(self) -> None:
        self.assertEqual(len(split_text_units(unit({}, "长" * MAX_BODY_CHARS))[0]), MAX_BODY_CHARS)
        with self.assertRaises(TextUnitsError) as ctx:
            split_text_units(unit({}, "长" * (MAX_BODY_CHARS + 1)))
        self.assertEqual(ctx.exception.reason, "body_overflow")

    def test_units_from_output_uses_same_splitter(self) -> None:
        units = units_from_output(batch(({}, "甲"), ({}, "乙")))
        self.assertEqual([u["body"] for u in units], ["甲", "乙"])
        self.assertEqual([u["reply_to"] for u in units], ["", ""])
        self.assertIsNone(units_from_output("   "))

    def test_units_from_output_keeps_legacy_json_verbatim(self) -> None:
        # 旧 JSON 不再识别：它既不是信封也没有 §，因此不产生任何正文。
        legacy = '{"reply_to":"m:1"}\n{"body":"正文"}'
        self.assertEqual(units_from_output(legacy), [])
        # 但被信封包住时按正文原样发送，不拆壳、不消毒。
        self.assertEqual(
            [u["body"] for u in units_from_output(unit({}, legacy))], [legacy]
        )

    def test_units_from_text_extracts_media(self) -> None:
        units = units_from_text(unit({}, "看这个 MEDIA:/tmp/a.png"))
        self.assertTrue(units[0]["body"].startswith("看这个"))
        self.assertEqual(units[0]["file_paths"], ["/tmp/a.png"])

    def test_decisions_from_text_keeps_raw_body(self) -> None:
        self.assertEqual(
            decisions_from_text(batch(({}, "甲"), ({}, "乙"))),
            [{"body": "甲", "should_reply": True}, {"body": "乙", "should_reply": True}],
        )


class TerminalPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tracker = DeliveryLedger(Path(self._tmp.name) / "tracker.db")
        self.run_id = "run-e2-1"
        self._seed_delivery()

    def tearDown(self) -> None:
        self.tracker.close()
        self._tmp.cleanup()

    def _seed_delivery(self) -> None:
        _intent(self.tracker, self.run_id)

    def _publish(self, units):
        plan, components = build_batch_plan(units)
        _publish(self.tracker, self.run_id, plan, components)

    def _units(self) -> list[dict]:
        return [
            {"body": "第一条", "media_urls": [], "file_paths": [], "reply_to": "m:1"},
            {"body": "第二条", "media_urls": [], "file_paths": [], "reply_to": None},
        ]

    def test_plan_persists_all_components(self) -> None:
        self._publish(self._units())
        contexts = prepare_terminal_batch(
            tracker=self.tracker, run_id=self.run_id, units=self._units()
        )
        self.assertEqual([c.component_id for c in contexts], ["primary:0", "primary:1"])
        comps = {c["component_id"]: c for c in list_components(self.tracker, self.run_id)}
        self.assertEqual(set(comps), {"primary:0", "history:0", "primary:1", "history:1"})
        plan = json.loads(self.tracker.get_delivery(self.run_id)["plan_json"])
        self.assertTrue(plan["batch"])
        self.assertEqual([u["cleaned_text"] for u in plan["units"]], ["第一条", "第二条"])
        self.assertEqual(plan["units"][0]["reply_to"], "m:1")


    def test_changed_plan_is_rejected(self) -> None:
        self._publish(self._units())
        prepare_terminal_batch(tracker=self.tracker, run_id=self.run_id, units=self._units())
        changed = self._units()
        changed[1]["body"] = "改过的第二条"
        with self.assertRaises(TerminalPlanError):
            prepare_terminal_batch(tracker=self.tracker, run_id=self.run_id, units=changed)

    def test_missing_ledger_row_fails_explicitly(self) -> None:
        with self.assertRaises(TerminalPlanError):
            prepare_terminal_batch(tracker=self.tracker, run_id="run-missing", units=self._units())
        with self.assertRaises(TerminalPlanError):
            prepare_terminal_batch(tracker=None, run_id=None, units=self._units())

    def test_file_components_are_per_unit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_text("hello", encoding="utf-8")
            units = self._units()
            units[1]["file_paths"] = [str(path)]
            self._publish(units)
            prepare_terminal_batch(tracker=self.tracker, run_id=self.run_id, units=units)
            comps = {c["component_id"] for c in list_components(self.tracker, self.run_id)}
            self.assertIn("file:1:0", comps)

    def test_build_batch_plan_hash_is_stable(self) -> None:
        plan_a, comps_a = build_batch_plan(self._units())
        plan_b, comps_b = build_batch_plan(self._units())
        self.assertEqual(json.dumps(plan_a, sort_keys=True), json.dumps(plan_b, sort_keys=True))
        self.assertEqual(comps_a, comps_b)


class _ReactiveHarness(unittest.IsolatedAsyncioTestCase):
    """复用 turn 里的真实 _run_reactive_turn，只换掉外部 I/O。"""

    def _tracker(self, output: str = "o", *, record_delivery: bool = True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tracker = DeliveryLedger(Path(tmp.name) / "tracker.db")
        self.addCleanup(tracker.close)
        _intent(tracker, "run-e2-h")
        return tracker

    async def _run(self, result, *, tracker, chat=None,
                   sessions=None, current_buffered=None,
                   replied_msg_id=None, now_ms: int = 1, resolve_reply=None,
                   trigger_msg_id=None, task_anchor_enabled: bool = True, send=None):
        from nonebot_plugin_harness_acp.handlers import message_turns as mt
        from nonebot_plugin_harness_acp.core import prompt_builder

        _publish_fixture_result(tracker, result, ("onebotv11", "group:g1"))
        calls = {"send": [], "settle": [], "history": [], "files": [], "control": {}}
        cfg = MagicMock(reply_segment_interval_sec=0.0)
        cfg.group_profile_enabled = False
        cfg.sticker_vision_enabled = False
        cfg.history_message_limit = 5
        # 锚控制路径要拿真实数值算超龄；MagicMock 参与 `>` 比较会直接 TypeError。
        cfg.anchor_max_age_sec = 3600
        # 任务锚总开关：默认开启（保持既有用例语义），关闭用例显式传 False。
        cfg.task_anchor_enabled = task_anchor_enabled
        bot = MagicMock(self_id=1)
        bot.call_api = AsyncMock(return_value={"file_id": "f"})
        target = SimpleNamespace(private=False, id="g1")

        async def fake_send(*, bot=None, target=None, text="", media_urls=(), delivery=None, **kw):
            calls["send"].append({
                "text": text,
                "component": getattr(delivery, "component_id", None),
                "media_urls": list(media_urls or ()),
            })
            return SimpleNamespace(ok=True, msg_ids=["m:send"])

        async def fake_files(**kw):
            calls["files"].append({
                "prefix": kw.get("component_prefix"),
                "component": getattr(kw.get("delivery"), "component_id", None),
            })
            return 0

        patches = {
            "load_misc_config": MagicMock(return_value=cfg),
            "load_chat_config": MagicMock(return_value=cfg),
            "load_media_config": MagicMock(return_value=cfg),
            "session_manager": MagicMock(
                get_push_watermark=MagicMock(return_value=None),
                get_session_key=MagicMock(return_value="sess"),
            ),
            "_current_delivery_generation": MagicMock(return_value=None),
            "_filter_current_rows": MagicMock(return_value=[]),
            "resolve_custom_dir": MagicMock(return_value=None),
            "build_group_profile_block": MagicMock(return_value=""),
            "get_bot_nickname": AsyncMock(return_value="nano"),
            "split_unpushed_messages": MagicMock(return_value=([], None)),
            "ActiveSession": MagicMock(return_value=SimpleNamespace(
                generation=1, session_id="sess",
                triggered_by="u1", participants=set(),
                should_exit_active=False,
            )),
            "_chat_with_activity": (
                chat if chat is not None else AsyncMock(return_value=result)
            ),
            "_settle": MagicMock(
                side_effect=lambda res, outcome, reason: calls["settle"].append((outcome, reason))
            ),
            "_delivery_identity": MagicMock(
                side_effect=lambda res: (tracker, getattr(res, "run_id", None))
            ),
            "_finalize_delivery": MagicMock(),
            "_finish_history": MagicMock(
                side_effect=lambda *a, **kw: calls["history"].append(kw.get("component_id"))
            ),
            "send_text_with_media": fake_send if send is None else send,
            "send_local_files": fake_files,
            "task_notes": MagicMock(push_plugin_note=MagicMock()),
            "_mcp": MagicMock(
                active_sessions=(
                    sessions if sessions is not None
                    else MagicMock(get_if_trigger_alive=MagicMock(return_value=None))
                ),
                message_buffer=MagicMock(get_recent=MagicMock(return_value=[])),
                delivery_ledger=tracker,
            ),
            "_post_send_feedback": AsyncMock(),
            "_collect_inline_image_urls": MagicMock(return_value=[]),
            "inline_image_frames": AsyncMock(return_value=[]),
            "inline_gif_frames": AsyncMock(return_value=[]),
            "_absent_media_note": MagicMock(return_value=""),
            "build_media_address_index": MagicMock(return_value={}),
            "resolve_reply": (
                resolve_reply if resolve_reply is not None
                else MagicMock(return_value=None)
            ),
        }
        with patch.multiple(mt, **patches):
            await mt._run_reactive_turn(
                bot=bot, target=target, adapter_name="onebotv11",
                user_id="u1", group_id="g1", text="hi", image_urls=[],
                is_direct=True, addressed_to_bot=True, now_ms=now_ms,
                recent_override=[], ephemeral=True,
                current_buffered=current_buffered,
                replied_msg_id=replied_msg_id,
                trigger_msg_id=trigger_msg_id,
            )
        sessions = patches["_mcp"].active_sessions
        calls["control"] = {
            "end_window": getattr(sessions.end_if_current_generation, "call_count", 0),
        }
        # 锚控制只能按调用计数观察（真实 ActiveSessionManager 也可传进来）。
        calls["anchor"] = {
            "pin": getattr(sessions.pin_anchor, "call_count", 0),
            "answer": getattr(sessions.mark_anchor_answered, "call_count", 0),
            "release": getattr(sessions.release_anchor, "call_count", 0),
            "merge": getattr(sessions.merge_into_anchor, "call_count", 0),
        }
        return calls


class ReactiveBatchDeliveryTests(_ReactiveHarness):
    async def test_multi_decisions_send_in_order(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        decisions = decisions_from_text(batch(({}, "第一条"), ({}, "第二条")))
        result = ChatResult(raw_text="x", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-h"
        calls = await self._run(result, tracker=self._tracker())
        self.assertFalse(result.parse_failed)
        self.assertEqual([c["text"] for c in calls["send"]], ["第一条", "第二条"])
        self.assertEqual(
            [c["component"] for c in calls["send"]], ["primary:0", "primary:1"]
        )
        self.assertEqual(calls["history"], ["history:0", "history:1"])
        self.assertEqual(calls["settle"], [])

    async def test_empty_body_unit_not_sent(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        # 尾部空的 § 单元不产生消息，也不占发送序。
        decisions = decisions_from_text(batch(({}, "只有这条"), ({}, "")))
        result = ChatResult(raw_text="x", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-h"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual([c["text"] for c in calls["send"]], ["只有这条"])

    async def test_all_silent_settles_without_send(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        result = ChatResult(raw_text="", structured={"should_reply": False})
        result.terminal_decisions = []
        result.run_id = "run-e2-h"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["settle"], [("silent", "empty_output")])

    async def test_plan_failure_means_zero_sends(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        # tracker 里没有该 run 的 delivery 行 → 真实 upsert 失败 → 必须零发送
        decisions = decisions_from_text(batch(({}, "第一条"), ({}, "第二条")))
        result = ChatResult(raw_text="x", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-without-ledger"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["settle"], [("failed", "terminal_plan_failed")])




class _PassiveHarness(unittest.IsolatedAsyncioTestCase):
    """passive turn 的真实 handler harness（子类只放行为断言）。"""

    def _tracker(self, *, record_delivery: bool = True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tracker = DeliveryLedger(Path(tmp.name) / "tracker.db")
        self.addCleanup(tracker.close)
        _intent(tracker, "run-e2-p")
        return tracker

    async def _run(self, result, *, tracker, is_private: bool = True, group_id: str | None = None,
                   real_files: bool = False, chat=None, resolve_reply=None, send=None):
        from nonebot_plugin_harness_acp.handlers import message_turns as mt

        _publish_fixture_result(tracker, result, ("onebotv11", "private:u1" if is_private else f"group:{group_id}"))
        calls = {"send": [], "settle": [], "history": [], "files": [], "heal": []}
        cfg = MagicMock(reply_segment_interval_sec=0.0)
        cfg.group_profile_enabled = False
        cfg.sticker_vision_enabled = False
        cfg.history_message_limit = 5
        cfg.sticker_enabled = False
        bot = MagicMock(self_id=1)
        bot.call_api = AsyncMock(return_value={"file_id": "f1"})
        target = SimpleNamespace(
            private=is_private, id="u1" if is_private else (group_id or "g1")
        )

        async def fake_send(*, text="", delivery=None, **kw):
            calls["send"].append({
                "text": text, "component": getattr(delivery, "component_id", None),
                "media_urls": list(kw.get("media_urls") or ()),
            })
            return SimpleNamespace(ok=True, msg_ids=["m1"])

        async def fake_files(**kw):
            calls["files"].append({
                "prefix": kw.get("component_prefix"),
                "component": getattr(kw.get("delivery"), "component_id", None),
                "paths": list(kw.get("file_paths") or []),
            })
            return 0

        if real_files:
            from nonebot_plugin_harness_acp.core import outbound as ob

            files_mock = ob.send_local_files
        else:
            files_mock = fake_files

        patches = {
            "load_misc_config": MagicMock(return_value=cfg),
            "load_chat_config": MagicMock(return_value=cfg),
            "load_media_config": MagicMock(return_value=cfg),
            "session_manager": MagicMock(get_session_key=MagicMock(return_value="sess")),
            "_current_delivery_generation": MagicMock(return_value=None),
            "_filter_current_rows": MagicMock(return_value=[]),
            "resolve_custom_dir": MagicMock(return_value=None),
            "build_group_profile_block": MagicMock(return_value=""),
            "build_media_address_index": MagicMock(return_value={}),
            "_collect_inline_image_urls": MagicMock(return_value=[]),
            "inline_image_frames": AsyncMock(return_value=[]),
            "inline_gif_frames": AsyncMock(return_value=[]),
            "_absent_media_note": MagicMock(return_value=""),
            "_chat_with_activity": (
                chat if chat is not None else AsyncMock(return_value=result)
            ),
            "_settle": MagicMock(
                side_effect=lambda res, outcome, reason: calls["settle"].append((outcome, reason))
            ),
            "_finalize_delivery": MagicMock(),
            "_delivery_identity": MagicMock(
                side_effect=lambda res: (tracker, getattr(res, "run_id", None))
            ),
            "_finish_history": MagicMock(
                side_effect=lambda *a, **kw: calls["history"].append(kw.get("component_id"))
            ),
            "send_text_with_media": fake_send if send is None else send,
            "send_local_files": files_mock,
            "resolve_reply": (
                resolve_reply if resolve_reply is not None
                else MagicMock(return_value=None)
            ),
            "_post_send_feedback": AsyncMock(),
            "get_bot_nickname": AsyncMock(return_value="nano"),
            "task_notes": MagicMock(push_plugin_note=MagicMock()),
            "_mcp": MagicMock(
                message_buffer=MagicMock(get_recent=MagicMock(return_value=[])),
                active_sessions=MagicMock(),
                delivery_ledger=tracker,
            ),
        }
        with patch.multiple(mt, **patches):
            await mt._run_passive_turn(
                bot=bot, target=target, adapter_name="onebotv11",
                user_id="u1", group_id=group_id, text="hi", image_urls=[],
                is_private=is_private, now_ms=1,
            )
        return calls

class PassiveBatchDeliveryTests(_PassiveHarness):
    """私聊 passive 路径同样按份发送（ACP 终态）。"""

    async def test_passive_multi_decisions_send_in_order(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        decisions = decisions_from_text(batch(({}, "私聊一"), ({}, "私聊二")))
        result = ChatResult(raw_text="x", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual([c["text"] for c in calls["send"]], ["私聊一", "私聊二"])
        self.assertEqual([c["component"] for c in calls["send"]], ["primary:0", "primary:1"])


class PassiveMultiControlTests(_PassiveHarness):
    """R5：私聊 passive 连续多份终态必须按份顺序消费仍存在的控制（submit_control FIFO）。"""

    def _register(self, *controls) -> None:
        key = ("onebotv11", "private:u1")
        self.addCleanup(fixture_controls.discard, key)
        for control in controls:
            fixture_controls.register(key, control)

    async def test_second_unit_control_kept(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult
        from nonebot_plugin_harness_acp.core import control_intent

        self._register({"reply_to": "m:1"}, {"answer_anchor": "all"})
        output = batch(({}, "先回应"), ({}, "任务已登记"))
        decisions = decisions_from_text(output)
        result = ChatResult(raw_text=output, structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(control_intent.resolve_control(decisions[0])["reply_to"], "m:1")
        self.assertEqual(
            control_intent.resolve_control(decisions[1])["answer_anchor"], "all"
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["先回应", "任务已登记"])

    async def test_silent_body_does_not_consume_control(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        # 静默轮不消费控制：登记了 but 没有正文 → 轮末丢弃，也不发空消息。
        self._register({"answer_anchor": "all"})
        result = ChatResult(raw_text="", structured={"should_reply": False})
        result.terminal_decisions = []
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["settle"], [("silent", "empty_output")])
        self.assertEqual(fixture_controls.pending(("onebotv11", "private:u1")), 1)

    async def test_single_acp_text_unit_keeps_bound_control(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult
        from nonebot_plugin_harness_acp.core import control_intent

        self._register({"reply_to": "m:3"})
        output = unit({}, "单份正文")
        decisions = decisions_from_text(output)
        result = ChatResult(raw_text=output, structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(control_intent.resolve_control(decisions[0])["reply_to"], "m:3")
        self.assertEqual([c["text"] for c in calls["send"]], ["单份正文"])


class EnvelopeBodyLimitTests(_ReactiveHarness):
    """正文长度限制：含内联 data URL 的分节正文不被 base64 长度误判，超长正文仍拒绝。"""


    def test_plain_overlong_naked_text_still_rejected(self) -> None:
        # 信封里的段超长仍 fail-closed；裸正文本身已经不再是正文（零单位）。
        with self.assertRaises(TextUnitsError) as ctx:
            split_text_units(unit({}, "正" * (MAX_BODY_CHARS + 1)))
        self.assertEqual(ctx.exception.reason, "body_overflow")
        with self.assertRaises(TextUnitsError) as ctx:
            split_text_units(unit({}, ("正" * MAX_BODY_CHARS) + "\n" + "正"))
        self.assertEqual(ctx.exception.reason, "body_overflow")
        self.assertEqual(split_text_units("正" * (MAX_BODY_CHARS + 1)), [])


class SilentControlSideEffectTests(_ReactiveHarness):
    """纯文本协议：没有正文就是静默——不合成空决策、不消费控制、不收窗。"""

    async def test_acp_silent_unit_leaves_controls_alone(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        result = ChatResult(raw_text="", structured={"should_reply": False})
        result.terminal_decisions = []
        result.run_id = "run-e2-h"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["control"], {"end_window": 0})
        self.assertEqual(calls["settle"], [("silent", "empty_output")])

    async def test_batch_exit_control_closes_window_after_group(self) -> None:
        from nonebot_plugin_harness_acp.core.acp_client import ChatResult

        key = ("onebotv11", "group:g1")
        self.addCleanup(fixture_controls.discard, key)
        fixture_controls.register(key, {"should_exit_active": True})

        decisions = decisions_from_text(batch(({}, "第一份"), ({}, "第二份")))
        result = ChatResult(raw_text="x", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-h"
        tracker = self._tracker()
        calls = await self._run(result, tracker=tracker)
        self.assertEqual([c["text"] for c in calls["send"]], ["第一份", "第二份"])
        self.assertEqual([c["component"] for c in calls["send"]], ["primary:0", "primary:1"])
        self.assertEqual(calls["settle"], [])
        # 整组末条之后才收窗一次（退窗是轮级控制，不逐份执行）。
        self.assertEqual(calls["control"], {"end_window": 1})
        plan = json.loads(tracker.get_delivery("run-e2-h")["plan_json"])
        self.assertEqual([u["cleaned_text"] for u in plan["units"]], ["第一份", "第二份"])


class PlanConsistencyTests(_ReactiveHarness):
    """空 reply_to 使用同一计划表示。"""


    def test_empty_reply_to_normalized_in_plan(self) -> None:
        base = [{"body": "A", "media_urls": [], "file_paths": [], "reply_to": ""}]
        as_none = [{"body": "A", "media_urls": [], "file_paths": [], "reply_to": None}]
        self.assertEqual(build_batch_plan(base), build_batch_plan(as_none))


class BatchAccountingTests(_ReactiveHarness):
    async def test_unproven_external_marker_does_not_suppress_a_reply(self):
        from nonebot_plugin_harness_acp.core.chat_result import ChatResult

        result = ChatResult(raw_text='', terminal_decisions=[
            {'should_reply': True, 'body': 'independent reply', '_push_body_shown': True},
        ], run_id='run-e2-h')
        tracker = self._tracker()
        calls = await self._run(result, tracker=tracker)
        self.assertEqual([entry['text'] for entry in calls['send']], ['independent reply'])
        self.assertNotIn(('suppressed', 'external_delivery'), calls['settle'])


class GroupPassiveFileTests(_PassiveHarness):
    async def test_group_passive_uses_indexed_file_and_history_components(self):
        from nonebot_plugin_harness_acp.core.chat_result import ChatResult

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.txt'
            path.write_text('report')
            body = f'文件已生成 MEDIA:{path}'
            result = ChatResult(raw_text=unit({}, body), terminal_decisions=decisions(body), run_id='run-e2-p')
            tracker = self._tracker()
            calls = await self._run(result, tracker=tracker, is_private=False, group_id='g1')
            self.assertEqual(calls['history'], ['history:0'])
            self.assertEqual([entry['text'] for entry in calls['send']], ['文件已生成'])
            self.assertEqual(calls['files'], [{'prefix': '0:', 'component': 'primary:0', 'paths': [str(path)]}])
            self.assertIn('file:0:0', [c['component_id'] for c in list_components(tracker, result.run_id)])

    async def test_group_passive_file_only_uploads_without_text(self):
        from nonebot_plugin_harness_acp.core.chat_result import ChatResult
        from nonebot_plugin_harness_acp.core import outbound

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.txt'
            path.write_text('report')
            body = f'MEDIA:{path}'
            result = ChatResult(raw_text=unit({}, body), terminal_decisions=decisions(body), run_id='run-e2-p')
            tracker = self._tracker()
            with patch.object(outbound.platform_compat, 'native_route_matches', return_value=True), \
                 patch('nonebot_plugin_harness_acp.core.media_whitelist.validate_local_file', return_value=path), \
                 patch.object(outbound.qqtpc_api, 'upload_local_file', new_callable=AsyncMock) as upload:
                calls = await self._run(result, tracker=tracker, is_private=False, group_id='g1',
                                        real_files=True, send=outbound.send_text_with_media)
            upload.assert_awaited_once()
            self.assertEqual(upload.await_args.kwargs['path'], path)
            states = {c['component_id']: c['state'] for c in list_components(tracker, result.run_id)}
            self.assertEqual(states['file:0:0'], 'sent')
            self.assertEqual(states['primary:0'], 'not_required')
