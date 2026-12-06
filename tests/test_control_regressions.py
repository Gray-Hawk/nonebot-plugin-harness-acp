"""控制配对与跨轮清理的回归测试。

三组真实时序：
- 甲乙丙交错：正文乙已到达、正在等 3 秒时登记给丙的控制，不能被乙抢走；
- 接力轮剩余控制：真实 ``_refire`` 正常/异常/交接退出都不许把控制带进下一轮；
- 一组连发的控制作用域：reply_to 只挂首条；should_exit_active 在末条发出后才
  生效；锚控制只在首条执行一次。
"""

from __future__ import annotations

import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from nonebot_plugin_alconna import Target
from tests import _bootstrap  # noqa: F401

from tests import test_acp_terminal_delivery as e2


from tests._acp_scopes import attached_scope
from nonebot_plugin_harness_acp.core.reply_sections import decisions_from_text
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.acp_client import ChatResult
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, PendingRoute, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.handlers import message_relay as relay
from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl

KEY = make_inflight_key("onebotv11", False, "u1", "g1")


def _legacy_units(text: str) -> list[str]:
    """测试便利：把历史上的 ``{"body": ...}`` 夹具行翻成纯文本正文单位。

    生产端已不识别旧信封；这里只让既有夹具继续可读，控制一律走 submit_control 队列。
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
            continue
        # 旧控制行不再存在：纯文本协议里控制只由工具登记。
    return bodies


def _result(text: str) -> ChatResult:
    units = _legacy_units(text)
    framed = "\n".join(f"§\n{body}\n§" for body in units)
    decisions = decisions_from_text(framed) if framed else []
    result = ChatResult(raw_text=framed,
                        structured=decisions[0] if decisions else {"should_reply": False})
    result.terminal_decisions = decisions
    result.run_id = "run-e2-h"
    return result


def _row(text: str = "queued input", *, now: int | None = None) -> BufferedMessage:
    return BufferedMessage(
        ts=now if now is not None else int(time.time() * 1000),
        adapter="onebotv11", group_id="g1", user_id="u1", nickname="user",
        content=text, origin=MessageOrigin.human(),
    )




class RefireControlCleanupTests(e2._ReactiveHarness):
    """An unobserved tool result never becomes relay state."""

    def setUp(self) -> None:
        self.now = int(time.time() * 1000)

    def _runtime(self) -> tuple[SimpleNamespace, InflightRegistry, ActiveSessionManager]:
        inflight = InflightRegistry()
        manager = ActiveSessionManager()
        manager.trigger("onebotv11", "g1", "u1", now_ms=self.now)
        return SimpleNamespace(inflight=inflight, active_sessions=manager, delivery_ledger=None), inflight, manager

    async def test_refire_leftover_control_does_not_leak_to_next_turn(self) -> None:
        runtime, inflight, manager = self._runtime()
        row = _row(now=self.now)
        self.assertEqual(
            inflight.try_enter(KEY, row, is_direct=True, original_msg_id=None, now_ms=self.now),
            "entered",
        )
        tracker = self._tracker()

        async def real_turn_through_harness(**kwargs):
            for reply_to in ("m:11", "m:99"):
                result = submit_control_impl(
                    SubmitControlInput(adapter="onebotv11", group_id="g1", reply_to=reply_to),
                    scope=attached_scope(group='g1'), interface="acp-standard",
                )
                self.assertTrue(result.ok)
            result = _result('{"body":""}')
            first_calls.append(await self._run(
                result, tracker=tracker, sessions=manager, now_ms=self.now,
            ))
            return result

        first_calls = []

        with patch.object(relay, "_mcp", runtime), \
                patch.object(relay, "_run_reactive_turn", real_turn_through_harness):
            await relay._refire(
                key=KEY, trigger_msg=row, is_direct=True, original_msg_id=None,
                depth=1, mode="reactive", addressed_to_bot=True,
                bot=MagicMock(self_id=999), target=SimpleNamespace(private=False),
                adapter_name="onebotv11", group_id="g1",
            )
        self.assertEqual(len(first_calls), 1)
        self.assertEqual(first_calls[0]["send"], [])
        self.assertFalse(inflight.is_inflight(KEY))
        resolved = []
        calls = await self._run(
            _result('{"body":"new unrelated reply"}'), tracker=self._tracker(),
            sessions=manager, now_ms=self.now + 1,
            resolve_reply=MagicMock(side_effect=lambda *a, **kw: resolved.append(kw["reply_to"])),
        )
        self.assertEqual([call["text"] for call in calls["send"]], ["new unrelated reply"])
        # 下一轮零控制工具：若接力轮泄漏，这里会解析出 m:99。
        self.assertEqual(resolved, [""])

    async def test_refire_exception_releases_slot(self) -> None:
        runtime, inflight, manager = self._runtime()
        row = _row(now=self.now)
        self.assertEqual(
            inflight.try_enter(KEY, row, is_direct=True, original_msg_id=None, now_ms=self.now),
            "entered",
        )

        async def exploding_turn(**kwargs):
            result = submit_control_impl(
                SubmitControlInput(adapter="onebotv11", group_id="g1", reply_to="m:99"),
                scope=attached_scope(group='g1'), interface="acp-standard",
            )
            self.assertTrue(result.ok)
            raise RuntimeError("refire boom")

        with patch.object(relay, "_mcp", runtime), \
                patch.object(relay, "_run_reactive_turn", exploding_turn):
            await relay._refire(
                key=KEY, trigger_msg=row, is_direct=True, original_msg_id=None,
                depth=1, mode="reactive", addressed_to_bot=True,
                bot=MagicMock(self_id=999), target=SimpleNamespace(private=False),
                adapter_name="onebotv11", group_id="g1",
            )
        self.assertFalse(inflight.is_inflight(KEY))

    async def test_refire_handoff_spawns_next_hop_after_unobserved_receipt(self) -> None:
        runtime, inflight, manager = self._runtime()
        row = _row(now=self.now)
        queued = _row("next pending", now=self.now + 1)
        from tests.test_poke_tool import _real_bot

        bot, _ = _real_bot({'status': 'ok', 'retcode': 0, 'data': None})
        target = Target('g1', private=False)
        self.assertEqual(
            inflight.try_enter(KEY, row, is_direct=True, original_msg_id=None, now_ms=self.now),
            "entered",
        )
        # 接力开始前已在 inflight 里排队的下一发：本跳结束时会交给下一跳。
        self.assertEqual(
            inflight.try_enter(
                KEY, queued, is_direct=True, original_msg_id=None, now_ms=self.now + 1,
                route=PendingRoute(bot, target, 'reactive'),
            ),
            "queued",
        )

        async def quiet_turn(**kwargs):
            result = submit_control_impl(
                SubmitControlInput(adapter="onebotv11", group_id="g1", reply_to="m:42"),
                scope=attached_scope(group='g1'), interface="acp-standard",
            )
            self.assertTrue(result.ok)
            return _result('{"body":""}')

        spawned = []

        def fake_spawn(coro):
            spawned.append(coro.cr_code.co_name)
            coro.close()

        with patch.object(relay, "_mcp", runtime), \
                patch.object(relay, "_run_reactive_turn", quiet_turn), \
                patch.object(relay, "spawn_bg_task", fake_spawn):
            await relay._refire(
                key=KEY, trigger_msg=row, is_direct=True, original_msg_id=None,
                depth=1, mode="reactive", addressed_to_bot=True,
                bot=bot, target=target,
                adapter_name="onebotv11", group_id="g1",
            )
        self.assertEqual(spawned, ['_refire'])


class ControlGroupScopeTests(e2._ReactiveHarness):
    """一组连发（拆分输出）里的控制作用域。

    行为契约：reply_to 只挂首条；锚（pin/release/answer/merge）只在首条执行一次；
    should_exit_active 在整组末条发出之后才生效。
    """

    def setUp(self) -> None:
        e2.fixture_controls.discard(KEY)
        self.addCleanup(e2.fixture_controls.discard, KEY)
        self.now = int(time.time() * 1000)

    def _manager(self, *, progress: list | None = None):
        manager = ActiveSessionManager()
        session = manager.trigger("onebotv11", "g1", "u1", now_ms=self.now)
        observed = {"marks": 0, "closes": [], "pins": 0, "releases": 0}

        real_mark = manager.mark_bot_replied
        def mark(*args, **kwargs):
            observed["marks"] += 1
            return real_mark(*args, **kwargs)

        real_end = manager.end_if_current_generation
        def end_if(current, generation):
            # 收窗时刻已处理过的份数：必须等于组内份数（末条之后），不能是 0。
            observed["closes"].append(len(progress or []))
            return real_end(current, generation)

        real_pin = manager.pin_anchor
        def pin_anchor(*args, **kwargs):
            observed["pins"] += 1
            return real_pin(*args, **kwargs)

        real_release = manager.release_anchor
        def release_anchor(*args, **kwargs):
            observed["releases"] += 1
            return real_release(*args, **kwargs)

        manager.mark_bot_replied = MagicMock(side_effect=mark)
        manager.end_if_current_generation = MagicMock(side_effect=end_if)
        manager.pin_anchor = MagicMock(side_effect=pin_anchor)
        manager.release_anchor = MagicMock(side_effect=release_anchor)
        return manager, observed

    async def test_reply_to_first_only_and_exit_after_last(self) -> None:
        resolved: list = []
        manager, observed = self._manager(progress=resolved)
        e2.fixture_controls.register(
            KEY, {"reply_to": "m:7", "should_exit_active": True},
        )
        calls = await self._run(
            _result('{"body":"甲"}\n{"body":"乙"}'), tracker=self._tracker(),
            sessions=manager, now_ms=self.now,
            resolve_reply=MagicMock(side_effect=lambda *a, **kw: resolved.append(kw["reply_to"])),
        )
        self.assertEqual([call["text"] for call in calls["send"]], ["甲", "乙"])
        # 引用只挂首条，后续条不得重复引用。
        self.assertEqual(resolved, ["m:7", ""])
        # 两条都发完（都 mark 过）之后才收窗；窗口最终关闭。
        self.assertEqual(observed["closes"], [2])
        self.assertEqual(observed["marks"], 2)
        self.assertIsNone(manager.get("onebotv11", "g1"))

    async def test_anchor_control_runs_once_on_first_message(self) -> None:
        manager, observed = self._manager()
        buffered = _row("帮我跟进这件事", now=self.now)
        buffered.id = 5
        e2.fixture_controls.register(KEY, {"pin_anchor": True})
        calls = await self._run(
            _result('{"body":"甲"}\n{"body":"乙"}'), tracker=self._tracker(),
            sessions=manager, current_buffered=buffered, now_ms=self.now,
        )
        self.assertEqual([call["text"] for call in calls["send"]], ["甲", "乙"])
        # 锚有持续性：只按首条执行一次，不在后续条重复。
        self.assertEqual(observed["pins"], 1)
        self.assertEqual(manager.pinned_commissioners("onebotv11", "g1"), {"u1"})
        # 没有退窗控制 → 窗口仍在。
        self.assertIsNotNone(manager.get("onebotv11", "g1"))

    async def test_legacy_control_line_is_plain_text_now(self) -> None:
        """旧控制行不再有任何控制语义：整段按纯文本发出，控制只来自 submit_control。"""
        resolved: list = []
        manager, observed = self._manager(progress=resolved)
        legacy = '{"should_exit_active":true,"reply_to":"m:9"}\n{"body":"甲"}'
        result = ChatResult(raw_text=legacy, structured={"body": legacy, "should_reply": True})
        result.terminal_decisions = [{"body": legacy, "should_reply": True}]
        result.run_id = "run-e2-h"
        calls = await self._run(
            result,
            tracker=self._tracker(), sessions=manager, now_ms=self.now,
            resolve_reply=MagicMock(side_effect=lambda *a, **kw: resolved.append(kw["reply_to"])),
        )
        self.assertEqual([call["text"] for call in calls["send"]], [legacy])
        self.assertEqual(resolved, [""])
        self.assertEqual(observed["closes"], [])
        self.assertIsNotNone(manager.get("onebotv11", "g1"))



class SingleReplyWindowTests(e2._ReactiveHarness):
    """只有明确正文可绑定退窗控制。"""

    def setUp(self) -> None:
        e2.fixture_controls.discard(KEY)
        self.now = int(time.time() * 1000)

    def _manager(self):
        manager = ActiveSessionManager()
        manager.trigger("onebotv11", "g1", "u1", now_ms=self.now)
        real_end = manager.end_if_current_generation
        manager.end_if_current_generation = MagicMock(side_effect=real_end)
        return manager

    def _exit_result(self, text: str = "再见") -> ChatResult:
        # 分节符信封：正文即消息（要包在独立整行 § 之间），退窗控制来自 submit_control 登记。
        self.addCleanup(e2.fixture_controls.discard, KEY)
        e2.fixture_controls.register(KEY, {"should_exit_active": True})
        framed = f"§\n{text}\n§" if text.strip() else ""
        units = decisions_from_text(framed) if framed else []
        result = ChatResult(
            raw_text=framed,
            structured=units[0] if units else {"should_reply": False},
        )
        result.terminal_decisions = units
        result.run_id = "run-e2-h"
        return result


    async def test_silent_turn_does_not_close_window(self) -> None:
        """纯文本协议：没有正文就是静默，未配对控制在轮末丢弃，不静默退窗。"""
        manager = self._manager()
        calls = await self._run(
            self._exit_result(""), tracker=self._tracker(),
            sessions=manager, now_ms=self.now,
        )
        self.assertEqual(calls["send"], [])
        self.assertEqual(calls["settle"], [("silent", "empty_output")])
        self.assertEqual(manager.end_if_current_generation.call_count, 0)
        self.assertIsNotNone(manager.get("onebotv11", "g1"))

    async def test_normal_single_reply_still_closes_after_send(self) -> None:
        manager = self._manager()
        calls = await self._run(
            self._exit_result(), tracker=self._tracker(),
            sessions=manager, now_ms=self.now,
        )
        self.assertEqual([call["text"] for call in calls["send"]], ["再见"])
        self.assertEqual(calls["settle"], [])
        self.assertEqual(manager.end_if_current_generation.call_count, 1)
        self.assertIsNone(manager.get("onebotv11", "g1"))

if __name__ == "__main__":
    unittest.main()
