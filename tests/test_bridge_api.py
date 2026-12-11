"""公开桥接层单测:群态闸门、消息投影、主动插话调度、退窗与出站外审空钩子。"""

from __future__ import annotations

import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp import bridge_api, mcp as mcp_module
from nonebot_plugin_harness_acp.core import chat_config, fault_breaker, outbound, user_lists
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin

GROUP = "900001"
OTHER_GROUP = "900002"


def _msg(*, mid: int, ts: int, user: str = "10001", text: str = "群友发言", is_bot: bool = False):
    return BufferedMessage(
        ts=ts,
        adapter="onebotv11",
        group_id=GROUP,
        user_id=user,
        nickname=f"昵称{user}",
        content=text,
        origin=MessageOrigin.from_stored(is_bot=is_bot),
        is_bot=is_bot,
        id=mid,
        reply_to_msg_id=None,
    )


class _FakeBuffer:
    """只实现桥接层用到的那一个读口;行为与 MessageStore.get_recent 一致(新→旧)。"""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls: list[tuple[str, str, int]] = []

    def get_recent(self, adapter, group_id, limit, **_kwargs):
        self.calls.append((adapter, group_id, limit))
        return list(self.rows)[:limit]


class _RuntimeCase(unittest.IsolatedAsyncioTestCase):
    """装配一套真实运行时单例(缓冲读口用假实现),结束后原样恢复。"""

    def setUp(self) -> None:
        self._saved = {
            name: getattr(mcp_module, name)
            for name in ("message_buffer", "active_sessions", "bot_registry", "inflight")
        }
        self.buffer = _FakeBuffer()
        self.registry = BotRegistry()
        self.sessions = ActiveSessionManager(default_ttl_sec=300)
        self.inflight = InflightRegistry()
        mcp_module.message_buffer = self.buffer
        mcp_module.active_sessions = self.sessions
        mcp_module.bot_registry = self.registry
        mcp_module.inflight = self.inflight
        bridge_api._reviewers.clear()

    def tearDown(self) -> None:
        for name, value in self._saved.items():
            setattr(mcp_module, name, value)
        bridge_api._reviewers.clear()

    def _route(self, *, adapter: str = "onebotv11", group_id: str = GROUP):
        self.registry.upsert(
            adapter,
            "group",
            group_id,
            "1000",
            SimpleNamespace(id=group_id, private=False),
            int(time.time() * 1000),
        )

    def _allow_groups(self, groups: set[str]):
        return patch.object(
            user_lists, "load_user_lists", lambda: user_lists.UserLists(allow_groups=groups)
        )


class GroupStateTests(_RuntimeCase):
    async def test_state_reports_not_ready_without_singletons(self) -> None:
        mcp_module.message_buffer = None
        mcp_module.active_sessions = None
        mcp_module.bot_registry = None
        mcp_module.inflight = None

        state = bridge_api.get_group_state("onebotv11", GROUP)

        self.assertFalse(state.runtime_ready)
        self.assertTrue(state.group_allowed)
        self.assertFalse(state.active_window_alive)
        self.assertFalse(state.in_flight)
        self.assertFalse(state.fault_tripped)
        self.assertFalse(state.strict_mode)
        self.assertIsNone(state.bot_self_id)
        self.assertEqual(bridge_api.list_known_groups(), [])

    async def test_state_aggregates_window_inflight_and_bot_identity(self) -> None:
        self._route()
        now_ms = int(time.time() * 1000)
        self.sessions.trigger("onebotv11", GROUP, "10001", now_ms)
        self.inflight.try_enter(
            make_inflight_key("onebotv11", False, "", GROUP),
            _msg(mid=1, ts=now_ms),
            is_direct=False,
            original_msg_id=None,
            now_ms=now_ms,
        )

        state = bridge_api.get_group_state("onebotv11", GROUP)

        self.assertTrue(state.runtime_ready)
        self.assertTrue(state.group_allowed)
        self.assertTrue(state.active_window_alive)
        self.assertTrue(state.in_flight)
        self.assertFalse(state.fault_tripped)
        self.assertEqual(state.bot_self_id, "1000")

    async def test_state_group_whitelist_matches_session_domain(self) -> None:
        self._route()

        with self._allow_groups({"qqtpc:" + GROUP}):
            self.assertTrue(bridge_api.get_group_state("onebotv11", GROUP).group_allowed)
            self.assertFalse(bridge_api.get_group_state("onebotv11", OTHER_GROUP).group_allowed)

        with self._allow_groups({GROUP}):
            self.assertTrue(bridge_api.get_group_state("onebotv11", GROUP).group_allowed)

        with self._allow_groups({"qq:" + GROUP}):
            self.assertFalse(bridge_api.get_group_state("onebotv11", GROUP).group_allowed)

    async def test_state_reports_strict_mode_and_fault_breaker(self) -> None:
        self._route()
        try:
            with patch.object(chat_config, "gemini_strict_mode", lambda: True):
                self.assertTrue(bridge_api.get_group_state("onebotv11", GROUP).strict_mode)
            fault_breaker.group_fault_breaker.trip(
                adapter_name="onebotv11", group_id=GROUP, error_code=400, error_detail="bad"
            )
            self.assertTrue(bridge_api.get_group_state("onebotv11", GROUP).fault_tripped)
        finally:
            fault_breaker.group_fault_breaker.reset()
        self.assertFalse(bridge_api.get_group_state("onebotv11", GROUP).fault_tripped)

    async def test_list_known_groups_dedupes_by_session_domain(self) -> None:
        now_ms = int(time.time() * 1000)
        self.registry.upsert("onebotv11", "group", GROUP, "1000", object(), now_ms - 5_000)
        self.registry.upsert("milky", "group", GROUP, "1001", object(), now_ms)
        self.registry.upsert("onebotv11", "group", OTHER_GROUP, "1000", object(), now_ms)
        self.registry.upsert("onebotv11", "private", "10001", "1000", object(), now_ms)

        self.assertEqual(
            bridge_api.list_known_groups(),
            [("milky", GROUP), ("onebotv11", OTHER_GROUP)],
        )


class RecentMessagesTests(_RuntimeCase):
    async def test_messages_are_ascending_with_bot_and_since_filters(self) -> None:
        self.buffer.rows = [
            _msg(mid=4, ts=4_000, user="10003"),
            _msg(mid=3, ts=3_000, user="1000", text="bot 发言", is_bot=True),
            _msg(mid=2, ts=2_000, user="10002"),
            _msg(mid=1, ts=1_000, user="10001"),
        ]

        rows = bridge_api.get_recent_group_messages("onebotv11", GROUP, limit=10)

        self.assertEqual([m.id for m in rows], [1, 2, 3, 4])
        self.assertEqual([m.ts for m in rows], [1_000, 2_000, 3_000, 4_000])
        self.assertTrue(rows[2].is_bot)
        self.assertEqual(rows[0].nickname, "昵称10001")
        self.assertEqual(self.buffer.calls, [("onebotv11", GROUP, 10)])

        without_bot = bridge_api.get_recent_group_messages(
            "onebotv11", GROUP, limit=10, include_bot=False
        )
        self.assertEqual([m.id for m in without_bot], [1, 2, 4])

        recent_only = bridge_api.get_recent_group_messages(
            "onebotv11", GROUP, limit=10, since_ms=3_000
        )
        self.assertEqual([m.id for m in recent_only], [3, 4])

    async def test_messages_return_empty_without_runtime(self) -> None:
        mcp_module.message_buffer = None

        self.assertEqual(bridge_api.get_recent_group_messages("onebotv11", GROUP), [])


class InterjectGateTests(_RuntimeCase):
    async def _trigger(self, **kwargs):
        return await bridge_api.trigger_group_interject("onebotv11", GROUP, **kwargs)

    async def test_refuses_when_runtime_missing(self) -> None:
        mcp_module.message_buffer = None

        self.assertEqual((await self._trigger()).reason, "runtime_not_ready")

    async def test_refuses_in_strict_mode(self) -> None:
        self._route()
        with patch.object(chat_config, "gemini_strict_mode", lambda: True):
            self.assertEqual((await self._trigger()).reason, "strict_mode")

    async def test_refuses_when_fault_breaker_tripped(self) -> None:
        self._route()
        fault_breaker.group_fault_breaker.trip(
            adapter_name="onebotv11", group_id=GROUP, error_code=401, error_detail="unauthorized"
        )
        try:
            self.assertEqual((await self._trigger()).reason, "fault_tripped")
        finally:
            fault_breaker.group_fault_breaker.reset()

    async def test_refuses_outside_whitelist(self) -> None:
        self._route()
        with self._allow_groups({"qqtpc:" + OTHER_GROUP}):
            self.assertEqual((await self._trigger()).reason, "group_not_allowed")

    async def test_refuses_when_window_already_active(self) -> None:
        self._route()
        self.sessions.trigger("onebotv11", GROUP, "10001", int(time.time() * 1000))

        self.assertEqual((await self._trigger()).reason, "window_already_active")

    async def test_refuses_when_turn_in_flight(self) -> None:
        self._route()
        now_ms = int(time.time() * 1000)
        self.inflight.try_enter(
            make_inflight_key("onebotv11", False, "", GROUP),
            _msg(mid=1, ts=now_ms),
            is_direct=False,
            original_msg_id=None,
            now_ms=now_ms,
        )

        self.assertEqual((await self._trigger()).reason, "turn_in_flight")

    async def test_refuses_when_bot_offline(self) -> None:
        self._route()

        # 无 bot 路由表时 get_bot 抛异常;有路由也没有在线 bot 实例。
        self.assertEqual((await self._trigger()).reason, "bot_offline")

    async def test_refuses_without_recent_messages(self) -> None:
        self._route()
        with patch("nonebot.get_bot", lambda _sid: object()):
            self.assertEqual((await self._trigger()).reason, "no_recent_messages")

    async def test_refuses_when_only_bot_messages_pending(self) -> None:
        self._route()
        self.buffer.rows = [_msg(mid=1, ts=1_000, text="bot 自言自语", is_bot=True)]
        with patch("nonebot.get_bot", lambda _sid: object()):
            self.assertEqual((await self._trigger()).reason, "no_recent_messages")


class InterjectDispatchTests(_RuntimeCase):
    async def test_dispatch_passes_ephemeral_recent_override_and_reason(self) -> None:
        self._route()
        self.buffer.rows = [
            _msg(mid=2, ts=2_000, user="10002", text="新话题"),
            _msg(mid=1, ts=1_000, user="10001", text="旧话题"),
        ]
        recorded: dict = {}
        fired = asyncio.Event()

        async def _fake_reactive(**kwargs):
            recorded.update(kwargs)
            fired.set()

        with (
            patch("nonebot.get_bot", lambda _sid: "bot-instance"),
            patch(
                "nonebot_plugin_harness_acp.handlers.message_relay._handle_reactive_path",
                _fake_reactive,
            ),
        ):
            result = await bridge_api.trigger_group_interject(
                "onebotv11", GROUP, reason="话题有接话空间"
            )
            await asyncio.wait_for(fired.wait(), timeout=2.0)

        self.assertTrue(result.accepted)
        self.assertEqual(result.reason, "dispatched")
        self.assertTrue(recorded["ephemeral"])
        self.assertTrue(recorded["droppable"])
        self.assertFalse(recorded["is_direct"])
        self.assertFalse(recorded["addressed_to_bot"])
        self.assertEqual(recorded["group_id"], GROUP)
        self.assertEqual(recorded["adapter_name"], "onebotv11")
        self.assertIn("话题有接话空间", recorded["text"])
        self.assertEqual(
            [m.id for m in recorded["recent_override"]], [1, 2]
        )
        from nonebot_plugin_harness_acp.core.message_origin import MessageSource

        self.assertIs(recorded["origin"].source, MessageSource.PATROL)

    async def test_dispatch_respects_recent_limit_and_custom_prompt(self) -> None:
        self._route()
        self.buffer.rows = [
            _msg(mid=3, ts=3_000, text="第三条"),
            _msg(mid=2, ts=2_000, text="第二条"),
            _msg(mid=1, ts=1_000, text="第一条"),
        ]
        recorded: dict = {}
        fired = asyncio.Event()

        async def _fake_reactive(**kwargs):
            recorded.update(kwargs)
            fired.set()

        with (
            patch("nonebot.get_bot", lambda _sid: "bot-instance"),
            patch(
                "nonebot_plugin_harness_acp.handlers.message_relay._handle_reactive_path",
                _fake_reactive,
            ),
        ):
            result = await bridge_api.trigger_group_interject(
                "onebotv11", GROUP, prompt="自定义提示", recent_limit=2
            )
            await asyncio.wait_for(fired.wait(), timeout=2.0)

        self.assertTrue(result.accepted)
        self.assertEqual(recorded["text"], "自定义提示")
        self.assertEqual([m.id for m in recorded["recent_override"]], [2, 3])


class CloseWindowTests(_RuntimeCase):
    async def test_close_window_ends_alive_window_once(self) -> None:
        now_ms = int(time.time() * 1000)
        self.sessions.trigger("onebotv11", GROUP, "10001", now_ms)

        self.assertTrue(bridge_api.close_group_window("onebotv11", GROUP, reason="外审要求"))
        self.assertFalse(self.sessions.is_alive_for_trigger("onebotv11", GROUP, now_ms))
        self.assertFalse(bridge_api.close_group_window("onebotv11", GROUP, reason="重复"))

    async def test_close_window_is_false_without_manager_or_window(self) -> None:
        mcp_module.active_sessions = None

        self.assertFalse(bridge_api.close_group_window("onebotv11", GROUP))


class OutboundReviewHookTests(_RuntimeCase):
    async def test_no_reviewer_is_zero_cost_allow(self) -> None:
        self.assertFalse(bridge_api.has_outbound_reviewers())

        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=0, is_sticker=False
            )
        )

        self.assertTrue(decision.allow)
        self.assertFalse(decision.close_window)
        self.assertEqual(decision.reason, "")

    async def test_register_and_unregister(self) -> None:
        async def _allow(_ctx):
            return bridge_api.OutboundReviewDecision()

        bridge_api.register_outbound_reviewer("unit", _allow)
        self.assertTrue(bridge_api.has_outbound_reviewers())
        self.assertTrue(bridge_api.unregister_outbound_reviewer("unit"))
        self.assertFalse(bridge_api.unregister_outbound_reviewer("unit"))
        self.assertFalse(bridge_api.has_outbound_reviewers())

        with self.assertRaises(ValueError):
            bridge_api.register_outbound_reviewer("  ", _allow)
        with self.assertRaises(TypeError):
            bridge_api.register_outbound_reviewer("bad", object())

    async def test_allow_decision_keeps_sending(self) -> None:
        async def _allow(_ctx):
            return bridge_api.OutboundReviewDecision(reason="看着没问题")

        bridge_api.register_outbound_reviewer("unit", _allow)
        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=0, is_sticker=False
            )
        )

        self.assertTrue(decision.allow)
        self.assertEqual(decision.reason, "看着没问题")

    async def test_block_decision_stops_before_platform_send(self) -> None:
        sent: list[object] = []

        async def _send(uni, *, bot, target):
            sent.append(uni)
            return ["1"]

        async def _block(ctx):
            self.assertEqual(ctx.text, "群聊正文")
            self.assertFalse(ctx.is_sticker)
            return bridge_api.OutboundReviewDecision(allow=False, reason="不适合群里说")

        bridge_api.register_outbound_reviewer("unit", _block)
        with patch.object(outbound, "_send_unimsg", new=_send):
            result = await outbound.send_text_with_media(
                bot=object(),
                target=SimpleNamespace(private=False, id=GROUP),
                text="群聊正文",
                adapter_name="onebotv11",
            )

        self.assertFalse(result.ok)
        self.assertEqual(sent, [])

    async def test_private_send_skips_review(self) -> None:
        called: list[object] = []
        sent: list[object] = []

        async def _block(_ctx):
            called.append(True)
            return bridge_api.OutboundReviewDecision(allow=False)

        async def _send(uni, *, bot, target):
            sent.append(uni)
            return ["1"]

        bridge_api.register_outbound_reviewer("unit", _block)
        with patch.object(outbound, "_send_unimsg", new=_send):
            result = await outbound.send_text_with_media(
                bot=object(),
                target=SimpleNamespace(private=True, id="10001"),
                text="私聊正文",
                adapter_name="onebotv11",
            )

        self.assertTrue(result.ok)
        self.assertEqual(called, [])
        self.assertEqual(len(sent), 1)

    async def test_group_send_without_reviewer_never_awaits_review(self) -> None:
        sent: list[object] = []

        async def _send(uni, *, bot, target):
            sent.append(uni)
            return ["1"]

        async def _boom(*_args, **_kwargs):
            raise AssertionError("未注册回调时不得进入外审路径")

        with (
            patch.object(outbound, "_send_unimsg", new=_send),
            patch.object(bridge_api, "run_outbound_review", _boom),
        ):
            result = await outbound.send_text_with_media(
                bot=object(),
                target=SimpleNamespace(private=False, id=GROUP),
                text="群聊正文",
                adapter_name="onebotv11",
            )

        self.assertTrue(result.ok)
        self.assertEqual(len(sent), 1)

    async def test_close_window_request_closes_active_window(self) -> None:
        now_ms = int(time.time() * 1000)
        self.sessions.trigger("onebotv11", GROUP, "10001", now_ms)

        async def _close(ctx):
            return bridge_api.OutboundReviewDecision(close_window=True, reason="该收窗了")

        bridge_api.register_outbound_reviewer("unit", _close)
        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=1, is_sticker=False
            )
        )

        self.assertTrue(decision.allow)
        self.assertTrue(decision.close_window)
        self.assertFalse(self.sessions.is_alive_for_trigger("onebotv11", GROUP, now_ms))

    async def test_timeout_fails_open(self) -> None:
        async def _slow(_ctx):
            await asyncio.sleep(5)
            return bridge_api.OutboundReviewDecision(allow=False, reason="不该到这里")

        bridge_api.register_outbound_reviewer("unit", _slow)
        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=0, is_sticker=False
            ),
            timeout_sec=0.01,
        )

        self.assertTrue(decision.allow)

    async def test_exception_and_bad_return_fail_open(self) -> None:
        async def _raise(_ctx):
            raise RuntimeError("外审自身故障")

        async def _bad(_ctx):
            return "not-a-decision"

        bridge_api.register_outbound_reviewer("raise", _raise)
        bridge_api.register_outbound_reviewer("bad", _bad)
        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=0, is_sticker=False
            )
        )

        self.assertTrue(decision.allow)

    async def test_first_block_wins_after_earlier_allow(self) -> None:
        order: list[str] = []

        async def _allow(_ctx):
            order.append("allow")
            return bridge_api.OutboundReviewDecision()

        async def _block(_ctx):
            order.append("block")
            return bridge_api.OutboundReviewDecision(allow=False, reason="第二条就拦")

        async def _never(_ctx):
            order.append("never")
            return bridge_api.OutboundReviewDecision()

        bridge_api.register_outbound_reviewer("a", _allow)
        bridge_api.register_outbound_reviewer("b", _block)
        bridge_api.register_outbound_reviewer("c", _never)
        decision = await bridge_api.run_outbound_review(
            bridge_api.OutboundReviewContext(
                adapter="onebotv11", group_id=GROUP, text="x", media_count=0, is_sticker=False
            )
        )

        self.assertFalse(decision.allow)
        self.assertEqual(decision.reason, "第二条就拦")
        self.assertEqual(order, ["allow", "block"])


if __name__ == "__main__":
    unittest.main()