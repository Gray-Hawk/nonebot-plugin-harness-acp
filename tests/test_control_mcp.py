"""控制段 MCP 化：控制队列、控制工具与 turn 内落地。

覆盖验收要求：
- 普通 body 零控制工具；
- 每种真实控制（reply_to / should_exit_active / pin_anchor / release_anchor /
  answer_anchor / anchor_merge）都能经工具登记后在原时机生效；
- 控制 → 正文；静默轮不消费控制，未配对控制在轮末丢弃；
- 多控制 FIFO、同文两份；
- 控制丢失（未登记／工具拒收）仍按缺省控制发正文；
- 控制工具不是工作工具的封批边界（3 秒条间节奏与输入暂存不退化）。
"""

from __future__ import annotations

import json
import time
import unittest
from unittest.mock import MagicMock

from tests import _bootstrap  # noqa: F401

from tests import test_acp_terminal_delivery as e2

from tests._acp_scopes import attached_scope
from nonebot_plugin_harness_acp.config import plugin_config
from nonebot_plugin_harness_acp.core import control_intent
from nonebot_plugin_harness_acp.core.active_session import (
    ActiveSessionManager,
    AnchorRecord,
    Participant,
)
from nonebot_plugin_harness_acp.core.acp_client import ChatResult
from nonebot_plugin_harness_acp.core.inflight import make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.mcp.tools.control import (
    SubmitControlInput,
    submit_control_impl,
)

GROUP_KEY = make_inflight_key("onebotv11", False, "u1", "g1")
PRIVATE_KEY = make_inflight_key("onebotv11", True, "u1", None)


def _body_of(text: str) -> str:
    """测试便利：把旧夹具里的 ``{"body": ...}`` 行摊平成**分节符信封**正文。

    生产端已不识别旧信封，且裸正文不再是正文；这里只让既有夹具继续可读，
    控制一律走 submit_control。
    """
    bodies: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            bodies.append(line)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("body"), str):
            if obj["body"].strip():
                bodies.append(obj["body"])
    if not bodies:
        return ""
    return "\n".join(f"§\n{body}\n§" for body in bodies)


class ControlIntentQueueTests(unittest.TestCase):
    """控制队列的纯语义：一份决策一份控制、FIFO、缺省、丢弃。"""

    def setUp(self) -> None:
        self.key = ("onebotv11", "group:queue-test")

    def test_one_control_per_decision_including_empty_body(self) -> None:
        queue = control_intent.ControlQueue()
        queue.register(self.key, {"reply_to": "m:1"})
        first = {}   # 空 body 也是一份决策
        second = {}
        self.assertEqual(control_intent.bind_control(first, self.key, queue=queue), {"reply_to": "m:1"})
        self.assertIsNone(control_intent.bind_control(second, self.key, queue=queue))
        self.assertEqual(control_intent.resolve_control(second)["reply_to"], "")
        self.assertEqual(queue.pending(self.key), 0)

    def test_multiple_controls_consumed_in_registration_order(self) -> None:
        queue = control_intent.ControlQueue()
        queue.register(self.key, {"reply_to": "m:1"})
        queue.register(self.key, {"reply_to": "m:2"})
        bodies = [{}, {}]
        for decision in bodies:
            control_intent.bind_control(decision, self.key, queue=queue)
        self.assertEqual(
            [control_intent.resolve_control(d)["reply_to"] for d in bodies], ["m:1", "m:2"]
        )

    def test_bind_is_idempotent_for_same_decision(self) -> None:
        queue = control_intent.ControlQueue()
        queue.register(self.key, {"reply_to": "m:1"})
        queue.register(self.key, {"reply_to": "m:2"})
        decision = {}
        control_intent.bind_control(decision, self.key, queue=queue)
        control_intent.bind_control(decision, self.key, queue=queue)
        self.assertEqual(control_intent.resolve_control(decision)["reply_to"], "m:1")
        # 第二份控制还留在队列里，等下一份正文。
        self.assertEqual(queue.pending(self.key), 1)

    def test_no_control_means_all_defaults(self) -> None:
        effective = control_intent.resolve_control({})
        self.assertEqual(effective["reply_to"], "")
        self.assertIs(effective["should_exit_active"], False)
        self.assertIs(effective["pin_anchor"], False)
        self.assertEqual(effective["release_anchor"], "")
        self.assertEqual(effective["answer_anchor"], "")
        self.assertEqual(effective["anchor_merge"], "")

    def test_legacy_control_field_is_ignored(self) -> None:
        """旧控制行退役：决策上的裸字段不再生效，只有 submit_control 登记值算控制。"""
        decision = {"reply_to": "m:9", "_control": {"reply_to": "m:1"}}
        self.assertEqual(control_intent.resolve_control(decision)["reply_to"], "m:1")
        self.assertEqual(control_intent.resolve_control({"reply_to": "m:9"})["reply_to"], "")

    def test_invalid_reply_to_is_rejected(self) -> None:
        for bad in ("123", "m:0", "M:1", "[m:1]", "m: 1", 123):
            with self.subTest(value=bad), self.assertRaises(control_intent.ControlIntentError):
                control_intent.build_control(reply_to=bad)

    def test_empty_control_is_not_registered(self) -> None:
        self.assertEqual(control_intent.build_control(should_exit_active=False), {})
        queue = control_intent.ControlQueue()
        self.assertEqual(queue.register(self.key, {}), 0)
        self.assertIsNone(queue.pop(self.key))

    def test_queue_cap_drops_oldest(self) -> None:
        queue = control_intent.ControlQueue(max_pending=2)
        for index in (1, 2, 3):
            queue.register(self.key, {"reply_to": f"m:{index}"})
        self.assertEqual(queue.pop(self.key), {"reply_to": "m:2"})
        self.assertEqual(queue.pop(self.key), {"reply_to": "m:3"})

    def test_discard_drops_leftovers(self) -> None:
        queue = control_intent.ControlQueue()
        queue.register(self.key, {"pin_anchor": True})
        self.assertEqual(queue.discard(self.key), 1)
        self.assertIsNone(queue.pop(self.key))


class SubmitControlToolTests(unittest.TestCase):
    """MCP 工具层：会话绑定的 ACP 专用回执，无全局登记。"""

    def _call(self, *, interface: str = "acp-standard", **kwargs):
        inp = SubmitControlInput(adapter="onebotv11", group_id="g1", **kwargs)
        return submit_control_impl(
            inp, scope=attached_scope(inp.adapter, inp.group_id, inp.user_id), interface=interface,
        )

    def test_registers_one_control_for_next_body(self) -> None:
        result = self._call(reply_to="m:12")
        self.assertTrue(result.ok)
        self.assertTrue(result.registered)
        self.assertEqual(result.fields, ["reply_to"])
        self.assertEqual(result.pending, 1)
        self.assertEqual(result.control, {"reply_to": "m:12"})
        following = self._call(reply_to="m:13")
        self.assertEqual((following.pending, following.control), (1, {"reply_to": "m:13"}))

    def test_all_real_fields_pass_through(self) -> None:
        result = self._call(
            should_exit_active=True, pin_anchor=True, release_anchor="u2",
            answer_anchor="all", anchor_merge="u2",
        )
        self.assertTrue(result.ok)
        self.assertEqual(
            result.control,
            {
                "should_exit_active": True, "pin_anchor": True,
                "release_anchor": "u2", "answer_anchor": "all", "anchor_merge": "u2",
            },
        )

    def test_standard_acp_without_session_returns_no_control(self) -> None:
        result = submit_control_impl(SubmitControlInput(adapter="onebotv11", group_id="g1", reply_to="m:1"),
                                     scope=CallerScope.dev(), interface="acp-standard")
        self.assertFalse(result.ok)
        self.assertFalse(result.registered)
        self.assertIn("require an attached ACP session", result.error)
        self.assertEqual((result.pending, result.control), (0, {}))

    def test_invalid_value_is_a_soft_failure(self) -> None:
        result = self._call(reply_to="12345")
        self.assertFalse(result.ok)
        self.assertFalse(result.registered)
        self.assertEqual((result.pending, result.control), (0, {}))

    def test_empty_call_registers_nothing(self) -> None:
        result = self._call()
        self.assertTrue(result.ok)
        self.assertFalse(result.registered)
        self.assertEqual((result.pending, result.control), (0, {}))

    def test_exactly_one_target_required(self) -> None:
        with self.assertRaises(ValueError):
            SubmitControlInput(adapter="onebotv11", group_id="g1", user_id="u1")
        with self.assertRaises(ValueError):
            SubmitControlInput(adapter="onebotv11")

    def test_private_scope_is_in_receipt(self) -> None:
        inp = SubmitControlInput(adapter="onebotv11", user_id="u1", reply_to="m:3")
        result = submit_control_impl(
            inp, scope=attached_scope(inp.adapter, inp.group_id, inp.user_id), interface="acp-standard",
        )
        self.assertTrue(result.ok)
        self.assertEqual((result.domain, result.scope, result.target_id), ("qqtpc", "private", "u1"))
        self.assertEqual(result.control, {"reply_to": "m:3"})


class _ControlTurnHarness(e2._ReactiveHarness):
    """真实 _run_reactive_turn + 真实控制队列，只换外部 I/O。"""

    def setUp(self) -> None:
        e2.fixture_controls.discard(GROUP_KEY)
        self.addCleanup(e2.fixture_controls.discard, GROUP_KEY)

    def _register(self, **fields) -> None:
        control = control_intent.build_control(**fields)
        e2.fixture_controls.register(GROUP_KEY, control)

    def _result(self, output: str):
        from nonebot_plugin_harness_acp.core.reply_sections import decisions_from_text

        decisions = decisions_from_text(_body_of(output))
        result = ChatResult(
            raw_text=_body_of(output),
            structured=decisions[0] if decisions else {"should_reply": False},
        )
        result.terminal_decisions = decisions
        result.run_id = "run-e2-h"
        return result

    def _live_window(self, now: int):
        manager = ActiveSessionManager()
        session = manager.trigger("onebotv11", "g1", "u1", now_ms=now)
        return manager, session


class ControlToolTurnTests(_ControlTurnHarness):
    async def test_ordinary_body_needs_no_control_tool(self) -> None:
        calls = await self._run(self._result('{"body":"你好"}'), tracker=self._tracker())
        self.assertEqual([c["text"] for c in calls["send"]], ["你好"])
        self.assertEqual(e2.fixture_controls.pending(GROUP_KEY), 0)
        self.assertEqual(
            calls["anchor"], {"pin": 0, "answer": 0, "release": 0, "merge": 0}
        )
        self.assertEqual(calls["control"]["end_window"], 0)

    async def test_reply_to_control_quotes_next_body(self) -> None:
        self._register(reply_to="m:1")
        recorded = []

        def _resolve(*args, **kwargs):
            recorded.append(kwargs.get("reply_to"))
            return None

        calls = await self._run(
            self._result('{"body":"收到"}'), tracker=self._tracker(),
            resolve_reply=MagicMock(side_effect=_resolve),
        )
        self.assertEqual(recorded, ["m:1"])
        self.assertEqual([c["text"] for c in calls["send"]], ["收到"])

    async def test_should_exit_active_control_closes_window_after_send(self) -> None:
        now = int(time.time() * 1000)
        manager, _session = self._live_window(now)
        self._register(should_exit_active=True)
        calls = await self._run(
            self._result('{"body":"再见"}'), tracker=self._tracker(),
            sessions=manager, now_ms=now,
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["再见"])
        self.assertIsNone(manager.get("onebotv11", "g1"))

    async def test_pin_anchor_control_pins_current_request(self) -> None:
        now = int(time.time() * 1000)
        manager, _session = self._live_window(now)
        buffered = BufferedMessage(
            ts=now, adapter="onebotv11", group_id="g1", user_id="u1", nickname="u1",
            content="帮我跟进这件事", origin=MessageOrigin.human(),
        )
        buffered.id = 5
        self._register(pin_anchor=True)
        calls = await self._run(
            self._result('{"body":"收到"}'), tracker=self._tracker(),
            sessions=manager, current_buffered=buffered, now_ms=now,
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["收到"])
        self.assertEqual(manager.pinned_commissioners("onebotv11", "g1"), {"u1"})

    async def test_answer_and_release_control_clear_pinned_anchor(self) -> None:
        now = int(time.time() * 1000)
        manager, session = self._live_window(now)
        manager.pin_anchor(
            session,
            AnchorRecord(
                participants=[Participant(user_id="u1", nickname="u1", joined_ts=now)],
                m_id=1, platform_message_id="p1", text="旧委托", ts=now,
            ),
            master_ids=set(), max_age_ms=3600_000, now_ms=now,
        )
        self._register(answer_anchor="all", release_anchor="all")
        calls = await self._run(
            self._result('{"body":"都办完了"}'), tracker=self._tracker(),
            sessions=manager, now_ms=now,
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["都办完了"])
        self.assertEqual(manager.pinned_commissioners("onebotv11", "g1"), set())

    async def test_anchor_merge_control_joins_participants(self) -> None:
        now = int(time.time() * 1000)
        manager, session = self._live_window(now)
        manager.pin_anchor(
            session,
            AnchorRecord(
                participants=[Participant(user_id="u2", nickname="u2", joined_ts=now)],
                m_id=1, platform_message_id="p1", text="原委托", ts=now,
            ),
            master_ids=set(), max_age_ms=3600_000, now_ms=now,
        )
        self._register(anchor_merge="u2")
        calls = await self._run(
            self._result('{"body":"我补充一句"}'), tracker=self._tracker(),
            sessions=manager, now_ms=now,
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["我补充一句"])
        record = session.anchor_master or session.anchor_guest
        self.assertIn("u1", {p.user_id for p in record.participants})

    async def test_multi_control_fifo_with_same_text_twice(self) -> None:
        self._register(reply_to="m:1")
        self._register(reply_to="m:2")
        recorded = []

        def _resolve(*args, **kwargs):
            recorded.append(kwargs.get("reply_to"))
            return None

        calls = await self._run(
            self._result('{"body":"同一句"}\n{"body":"同一句"}'),
            tracker=self._tracker(), resolve_reply=MagicMock(side_effect=_resolve),
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["同一句", "同一句"])
        self.assertEqual(recorded, ["m:1", "m:2"])
        self.assertEqual(e2.fixture_controls.pending(GROUP_KEY), 0)

    async def test_silent_round_does_not_consume_control(self) -> None:
        # 纯文本协议不造隐式空单元：零正文轮不消费控制，未配对控制在轮末丢弃。
        self._register(should_exit_active=True)
        calls = await self._run(self._result(""), tracker=self._tracker())
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["settle"], [("silent", "empty_output")])
        self.assertEqual(calls["control"]["end_window"], 0)
        self.assertEqual(e2.fixture_controls.pending(GROUP_KEY), 1)

    async def test_lost_control_still_sends_body_with_defaults(self) -> None:
        # 没有登记（工具失败／断流／重启都长这样）：正文照发，控制全缺省。
        recorded = []

        def _resolve(*args, **kwargs):
            recorded.append(kwargs.get("reply_to"))
            return None

        calls = await self._run(
            self._result('{"body":"正文照发"}'), tracker=self._tracker(),
            resolve_reply=MagicMock(side_effect=_resolve),
        )
        self.assertEqual([c["text"] for c in calls["send"]], ["正文照发"])
        self.assertEqual(recorded, [""])
        self.assertEqual(calls["control"]["end_window"], 0)
        self.assertEqual(calls["anchor"]["pin"], 0)


class ControlPrivateTurnTests(e2._PassiveHarness):
    """私聊 passive 也按同一队列消费控制（键与 inflight 同形）。"""

    def setUp(self) -> None:
        e2.fixture_controls.discard(PRIVATE_KEY)
        self.addCleanup(e2.fixture_controls.discard, PRIVATE_KEY)

    async def test_private_control_consumed_by_next_body(self) -> None:
        e2.fixture_controls.register(PRIVATE_KEY, {"reply_to": "m:1"})
        decisions = [{"body": "私聊回复", "should_reply": True}]
        result = ChatResult(raw_text="私聊回复", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual([c["text"] for c in calls["send"]], ["私聊回复"])
        self.assertEqual(e2.fixture_controls.pending(PRIVATE_KEY), 0)

    async def test_private_body_without_control_still_sends(self) -> None:
        decisions = [{"body": "照发", "should_reply": True}]
        result = ChatResult(raw_text="照发", structured=decisions[0])
        result.terminal_decisions = decisions
        result.run_id = "run-e2-p"
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual([c["text"] for c in calls["send"]], ["照发"])




if __name__ == "__main__":
    unittest.main()
