"""流式 § 正文即时投递回归测试（含 tool_call 边界刷尾、增量台账与终态去重）。"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401

from nonebot_plugin_harness_acp import mcp as _mcp  # noqa: E402
from nonebot_plugin_harness_acp.config import Config  # noqa: E402
from nonebot_plugin_harness_acp.core import control_intent, delivery_plan  # noqa: E402
from nonebot_plugin_harness_acp.core.acp import candidate as candidate_module  # noqa: E402
from nonebot_plugin_harness_acp.core.acp import host as host_module  # noqa: E402
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import client as client_module  # noqa: E402
from nonebot_plugin_harness_acp.core.reply_sections import take_closed_units  # noqa: E402
from nonebot_plugin_harness_acp.core.acp.host import ProductionHost  # noqa: E402
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager  # noqa: E402
from nonebot_plugin_harness_acp.core.chat_result import ChatResult  # noqa: E402
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger  # noqa: E402
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage, MessageBuffer, MessageOrigin  # noqa: E402
from nonebot_plugin_harness_acp.core.outbound import SendResult  # noqa: E402
from nonebot_plugin_harness_acp.core.session import SessionManager  # noqa: E402
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore  # noqa: E402
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore  # noqa: E402
from nonebot_plugin_harness_acp.handlers import message_turns  # noqa: E402


# 独立合成 AGY ACP stdio peer：按 scenario 控制推帧与门闩文件同步。
_FAKE_PEER_CODE = r"""
import json, sys, time
from pathlib import Path

scenario = sys.argv[1]
gate = Path(sys.argv[2])

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

def update(sid, body):
    emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": body}})

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    rid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        emit({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "synthetic-agy", "version": "1.5.28"},
                "agentCapabilities": {
                    "promptCapabilities": {"image": False},
                    "mcpCapabilities": {"http": True},
                    "sessionCapabilities": {"resume": {}, "close": {}},
                    "_meta": {"antigravity": {"systemPrompt": {"append": True}}},
                },
            },
        })
    elif method == "session/new":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "live-1", "models": {}, "modes": {}}})
    elif method == "session/close":
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        if scenario == "tool_flush":
            # 精确复刻 AGY 1.5.28 真机：闭合 § 后没有尾换行，紧接着发 tool_call。
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n第一段受理消息\n§"}})
            update(sid, {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "run_command", "status": "in_progress"})
            deadline = time.monotonic() + 10.0
            while not gate.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "tc-1", "status": "completed"})
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "\n\n§\n第二段完成消息\n§"}})
            emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        elif scenario == "tool_control":
            # 第 0 段无控制流式发出 -> 调 submit_control(reply_to=m:123) -> 第 1 段带控制流式发出。
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n先回第一句\n§"}})
            update(sid, {"sessionUpdate": "tool_call", "toolCallId": "tc-work", "title": "run_command", "status": "in_progress"})
            deadline = time.monotonic() + 10.0
            while not gate.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "tc-work", "status": "completed"})
            receipt = json.dumps({
                "ok": True,
                "registered": True,
                "scope": "private",
                "target_id": "1",
                "domain": "qqtpc",
                "error": None,
                "pending": 1,
                "fields": ["reply_to"],
                "control": {"reply_to": "m:123"},
            })
            update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-ctl",
                "title": "call_mcp_tool",
                "status": "in_progress",
                "rawInput": {"ServerName": "nonebot", "ToolName": "submit_control", "Arguments": {"reply_to": "m:123"}},
            })
            update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-ctl",
                "status": "completed",
                "rawOutput": receipt,
            })
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "\n\n§\n引用回复第二句\n§"}})
            emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        elif scenario == "partial_then_error":
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n已经开始执行啦\n§"}})
            update(sid, {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "run_command", "status": "in_progress"})
            deadline = time.monotonic() + 10.0
            while not gate.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "429 quota exhausted"}})
"""


class FlushTailUnitTests(unittest.TestCase):
    def test_flush_tail_closes_even_separator_without_newline_and_ignores_incomplete(self) -> None:
        # 普通流式：无尾换行时不提前消费
        self.assertEqual(take_closed_units("§\n第一段受理消息\n§"), ([], "§\n第一段受理消息\n§"))
        # 工具边界安全刷尾：偶数闭合 § 立刻吐出
        self.assertEqual(
            take_closed_units("§\n第一段受理消息\n§", flush_tail=True),
            (["第一段受理消息"], ""),
        )
        # 负向边界：未闭合开口、粘连半截标记绝不误刷
        self.assertEqual(
            take_closed_units("§\n半截没写完", flush_tail=True),
            ([], "§\n半截没写完"),
        )
        self.assertEqual(
            take_closed_units("§\n正文\n§B", flush_tail=True),
            ([], "§\n正文\n§B"),
        )


class ProductionHostStreamTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.peer_script = self.root / "fake_agy_peer.py"
        self.peer_script.write_text(_FAKE_PEER_CODE, encoding="utf-8")
        self.gate = self.root / "gate.ok"
        self.ledger = DeliveryLedger(self.root / "delivery_ledger.db")
        self.addCleanup(self.ledger.close)
        self.store = SessionKeyStore(self.root / "session_keys.db")
        self.addCleanup(self.store.close)
        self.manager = SessionManager()
        self.manager.bind_store(self.store)
        for mod in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(mod, "session_manager", self.manager))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_host(self, scenario: str, *, mcp_enabled: bool = False) -> ProductionHost:
        cfg = Config(
            agent_acp_backend="agy_stdio",
            agent_acp_argv=[sys.executable, "-B", str(self.peer_script), scenario, str(self.gate)],
            agent_acp_cwd=str(self.root),
            agent_api_timeout=15,
            agent_mcp_enabled=mcp_enabled,
        )
        host = ProductionHost(cfg)
        self.addAsyncCleanup(host.close)
        return host

    def _scope(self) -> dict:
        return {
            "adapter": "milky",
            "is_private": True,
            "user_id": "1",
            "group_id": None,
            "bot_self_id": "9",
            "expect_structured": True,
            "delivery_generation": 0,
            "source_event_id": None,
        }

    async def test_production_host_streams_unit_before_tool_finishes_and_reconciles_ledger(self) -> None:
        host = self._make_host("tool_flush")
        delivered: list[tuple[str, str, int]] = []
        prepared: dict[int, tuple[int, object]] = {}

        def prepare(decision: dict, run_id: str) -> None:
            pairs = delivery_plan.units_from_decisions([decision])
            if pairs:
                prepared[id(decision)] = delivery_plan.append_stream_unit(
                    tracker=self.ledger, run_id=run_id, unit=pairs[0][1],
                )

        async def stream_cb(decision: dict, run_id: str) -> None:
            idx, ctx = prepared.pop(id(decision))
            claim = self.ledger.claim_component_attempt(run_id=run_id, component_id=ctx.component_id, owner="test")
            self.assertEqual(claim.outcome, "send")
            self.ledger.mark_component_sent(run_id=run_id, component_id=ctx.component_id, msg_ids=["m-stream-0"], token=claim.token)
            self.ledger.mark_component_sent(run_id=run_id, component_id=f"history:{idx}", msg_ids=["m-stream-0"])
            delivered.append((run_id, decision["body"], idx))
            # 只有第一段在工具未完成前真实流式送达，才放行门闩让 peer 结束工具调用！
            if idx == 0:
                self.gate.write_text("go", encoding="utf-8")

        setattr(stream_cb, "prepare", prepare)
        setattr(stream_cb, "interval_sec", 0.0)

        result = await host.chat(
            tracker=self.ledger,
            session_key="qqtpc+private+1-g1",
            content="请干活",
            prompt_blocks=[{"type": "text", "text": "sys"}],
            scope=self._scope(),
            approval_callback=None,
            activity_callback=None,
            stream_callback=stream_cb,
        )
        self.assertFalse(result.parse_failed)
        self.assertTrue(self.gate.exists(), "第一段必须在工具完成前就实时触发流式投递")
        self.assertEqual([item[1] for item in delivered], ["第一段受理消息", "第二段完成消息"])
        self.assertEqual([d["body"] for d in (result.streamed_decisions or [])], ["第一段受理消息", "第二段完成消息"])
        self.assertEqual([d["body"] for d in (result.terminal_decisions or [])], ["第一段受理消息", "第二段完成消息"])
        # 终态台账校验必须与完整两段完全一致，且第 0 段保持 sent 状态。
        pairs = delivery_plan.units_from_decisions(result.terminal_decisions)
        ctxs = delivery_plan.observed_batch_contexts(
            tracker=self.ledger, run_id=result.run_id, units=[u for _, u in pairs],
        )
        self.assertEqual(len(ctxs), 2)
        comp0 = self.ledger.get_component(run_id=result.run_id, component_id="primary:0")
        self.assertEqual(comp0["state"], "sent")

    async def test_streamed_control_binding_order_with_submit_control(self) -> None:
        host = self._make_host("tool_control", mcp_enabled=True)
        delivered: list[tuple[str, str]] = []
        prepared: dict[int, tuple[int, object]] = {}

        def prepare(decision: dict, run_id: str) -> None:
            pairs = delivery_plan.units_from_decisions([decision])
            if pairs:
                prepared[id(decision)] = delivery_plan.append_stream_unit(
                    tracker=self.ledger, run_id=run_id, unit=pairs[0][1],
                )

        async def stream_cb(decision: dict, run_id: str) -> None:
            prepared.pop(id(decision))
            delivered.append((decision["body"], str(decision.get("reply_to") or "")))
            if len(delivered) == 1:
                self.gate.write_text("go", encoding="utf-8")

        setattr(stream_cb, "prepare", prepare)
        setattr(stream_cb, "interval_sec", 0.0)

        session_key = self.manager.get_session_key("milky", True, "1", None)
        result = await host.chat(
            tracker=self.ledger,
            session_key=session_key,
            content="请引用回复",
            prompt_blocks=[{"type": "text", "text": "sys"}],
            scope=self._scope(),
            approval_callback=None,
            activity_callback=None,
            stream_callback=stream_cb,
        )
        self.assertFalse(result.parse_failed, result.parse_failed_reason)
        self.assertEqual(delivered, [("先回第一句", ""), ("引用回复第二句", "m:123")])
        self.assertFalse(result.terminal_decisions[0]["reply_to"])
        self.assertEqual(result.terminal_decisions[1]["reply_to"], "m:123")

    async def test_streamed_partial_survives_trailing_error(self) -> None:
        host = self._make_host("partial_then_error")
        delivered: list[str] = []
        prepared: dict[int, tuple[int, object]] = {}

        def prepare(decision: dict, run_id: str) -> None:
            pairs = delivery_plan.units_from_decisions([decision])
            if pairs:
                prepared[id(decision)] = delivery_plan.append_stream_unit(
                    tracker=self.ledger, run_id=run_id, unit=pairs[0][1],
                )

        async def stream_cb(decision: dict, run_id: str) -> None:
            idx, ctx = prepared.pop(id(decision))
            claim = self.ledger.claim_component_attempt(run_id=run_id, component_id=ctx.component_id, owner="test")
            self.ledger.mark_component_sent(run_id=run_id, component_id=ctx.component_id, msg_ids=["m-ok"], token=claim.token)
            delivered.append(decision["body"])
            self.gate.write_text("go", encoding="utf-8")

        setattr(stream_cb, "prepare", prepare)
        setattr(stream_cb, "interval_sec", 0.0)

        result = await host.chat(
            tracker=self.ledger,
            session_key="qqtpc+private+1-g1",
            content="测试中途429",
            prompt_blocks=[{"type": "text", "text": "sys"}],
            scope=self._scope(),
            approval_callback=None,
            activity_callback=None,
            stream_callback=stream_cb,
        )
        self.assertTrue(result.is_transport_error)
        self.assertEqual(delivered, ["已经开始执行啦"])
        self.assertEqual([d["body"] for d in (result.streamed_decisions or [])], ["已经开始执行啦"])
        self.assertIsNotNone(result.run_id)
        row = self.ledger.get_delivery(result.run_id)
        self.assertEqual(row["expected_state"], "ready")
        self.assertEqual(self.ledger.get_component(run_id=result.run_id, component_id="primary:0")["state"], "sent")


class MessageTurnsStreamDedupeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ledger = DeliveryLedger(self.root / "delivery_ledger.db")
        self.addCleanup(self.ledger.close)
        self.msg_store = MessageStore(self.root / "messages.db")
        self.addCleanup(self.msg_store.close)
        self.buffer = MessageBuffer(store=self.msg_store, fetcher=None)
        self.active = ActiveSessionManager()
        self.enterContext(patch.object(_mcp, "delivery_ledger", self.ledger))
        self.enterContext(patch.object(_mcp, "message_buffer", self.buffer))
        self.enterContext(patch.object(_mcp, "active_sessions", self.active))
        self.enterContext(patch.object(message_turns, "get_bot_nickname", AsyncMock(return_value="Normi")))
        self.enterContext(patch.object(message_turns, "send_local_files", AsyncMock(return_value=[])))
        self.enterContext(patch.object(message_turns, "_recall_memory", AsyncMock(return_value="")))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    async def test_passive_skips_streamed_unit_and_delivers_tail_once(self) -> None:
        sent_texts: list[str] = []

        async def fake_send(*, text, delivery=None, **kwargs):
            if delivery is not None:
                claim = self.ledger.claim_component_attempt(
                    run_id=delivery.run_id, component_id=delivery.component_id, owner="test",
                )
                self.assertEqual(claim.outcome, "send")
                self.ledger.mark_component_sent(
                    run_id=delivery.run_id, component_id=delivery.component_id,
                    msg_ids=[f"msg-{len(sent_texts)}"], token=claim.token,
                )
            sent_texts.append(text)
            return SendResult(ok=True, msg_ids=[f"msg-{len(sent_texts) - 1}"])

        async def fake_chat(**kwargs):
            cb = kwargs["stream_callback"]
            run_id = "acp-delivery-stream-passive"
            self.ledger.register_intent(
                delivery_id=run_id, idempotency_key="idem-1",
                scope_key="qqtpc:private:1000000111", session_key=kwargs["session_key"],
                delivery_generation=kwargs["delivery_generation"], source_event_id=None,
                transport="standard",
            )
            d0 = {"body": "第一段即时消息", "should_reply": True, "reply_to": ""}
            d1 = {"body": "第二段终态补发", "should_reply": True, "reply_to": ""}
            cb.prepare(d0, run_id)
            await cb(d0, run_id)
            pairs = delivery_plan.units_from_decisions([d0, d1])
            plan, comps = delivery_plan.build_batch_plan([u for _, u in pairs])
            self.ledger.publish_delivery(
                delivery_id=run_id, session_id="sid-1", admission_id=None,
                prompt_id=None, plan=plan, components=comps,
            )
            return ChatResult(
                raw_text="§\n第一段即时消息\n§\n§\n第二段终态补发\n§",
                structured=d0,
                terminal_decisions=[d0, d1],
                streamed_decisions=[d0],
                run_id=run_id,
            )

        bot = SimpleNamespace(self_id="1000000101")
        row = BufferedMessage(
            ts=1_796_900_000_000, adapter="milky", group_id=None,
            user_id="1000000111", nickname="FixtureUser", content="干活吧",
            origin=MessageOrigin.human(), image_urls=[], is_bot=False, id=101,
        )
        with patch.object(message_turns, "send_text_with_media", side_effect=fake_send), \
             patch.object(message_turns.acp_client, "chat", side_effect=fake_chat):
            await message_turns._run_passive_turn(
                bot=bot, target=object(), adapter_name="milky",
                user_id="1000000111", group_id=None, text="干活吧",
                image_urls=[], is_private=True, now_ms=1_796_900_000_000,
                current_buffered=row, current_rows=[row],
            )
        # 每段严格只发一次、绝不重发
        self.assertEqual(sent_texts, ["第一段即时消息", "第二段终态补发"])
        self.assertEqual(self.ledger.get_delivery("acp-delivery-stream-passive")["expected_state"], "terminal")

    async def test_passive_skips_transport_fallback_after_partial_stream(self) -> None:
        sent_texts: list[str] = []

        async def fake_send(*, text, delivery=None, **kwargs):
            if delivery is not None:
                claim = self.ledger.claim_component_attempt(
                    run_id=delivery.run_id, component_id=delivery.component_id, owner="test",
                )
                self.ledger.mark_component_sent(
                    run_id=delivery.run_id, component_id=delivery.component_id,
                    msg_ids=["msg-0"], token=claim.token,
                )
            sent_texts.append(text)
            return SendResult(ok=True, msg_ids=["msg-0"])

        async def fake_chat(**kwargs):
            cb = kwargs["stream_callback"]
            run_id = "acp-delivery-stream-partial"
            self.ledger.register_intent(
                delivery_id=run_id, idempotency_key="idem-2",
                scope_key="qqtpc:private:1000000111", session_key=kwargs["session_key"],
                delivery_generation=kwargs["delivery_generation"], source_event_id=None,
                transport="standard",
            )
            d0 = {"body": "已受理开始干活", "should_reply": True, "reply_to": ""}
            cb.prepare(d0, run_id)
            await cb(d0, run_id)
            return ChatResult(
                raw_text="",
                is_transport_error=True,
                parse_failed=True,
                streamed_decisions=[d0],
                run_id=run_id,
            )

        bot = SimpleNamespace(self_id="1000000101")
        row = BufferedMessage(
            ts=1_796_900_000_000, adapter="milky", group_id=None,
            user_id="1000000111", nickname="FixtureUser", content="干活吧",
            origin=MessageOrigin.human(), image_urls=[], is_bot=False, id=102,
        )
        fake_misc = SimpleNamespace(
            group_profile_enabled=False,
            transport_error_fallback_text="服务出错啦兜底文本",
        )
        with patch.object(message_turns, "load_misc_config", return_value=fake_misc), \
             patch.object(message_turns, "send_text_with_media", side_effect=fake_send), \
             patch.object(message_turns.acp_client, "chat", side_effect=fake_chat):
            await message_turns._run_passive_turn(
                bot=bot, target=object(), adapter_name="milky",
                user_id="1000000111", group_id=None, text="干活吧",
                image_urls=[], is_private=True, now_ms=1_796_900_000_000,
                current_buffered=row, current_rows=[row],
            )
        # 部分流式已发出后传输中断：补发显式中断提醒，不再静默挂起，且绝不重复旧段
        self.assertEqual(
            sent_texts,
            ["已受理开始干活", message_turns._PARTIAL_STREAM_INTERRUPTED_NOTICE],
        )

    async def test_passive_partial_stream_respects_empty_fallback_escape_hatch(self) -> None:
        sent_texts: list[str] = []

        async def fake_send(*, text, delivery=None, **kwargs):
            if delivery is not None:
                claim = self.ledger.claim_component_attempt(
                    run_id=delivery.run_id, component_id=delivery.component_id, owner="test",
                )
                self.ledger.mark_component_sent(
                    run_id=delivery.run_id, component_id=delivery.component_id,
                    msg_ids=["msg-0"], token=claim.token,
                )
            sent_texts.append(text)
            return SendResult(ok=True, msg_ids=["msg-0"])

        async def fake_chat(**kwargs):
            cb = kwargs["stream_callback"]
            run_id = "acp-delivery-stream-partial-silent"
            self.ledger.register_intent(
                delivery_id=run_id, idempotency_key="idem-2b",
                scope_key="qqtpc:private:1000000111", session_key=kwargs["session_key"],
                delivery_generation=kwargs["delivery_generation"], source_event_id=None,
                transport="standard",
            )
            d0 = {"body": "已受理开始干活", "should_reply": True, "reply_to": ""}
            cb.prepare(d0, run_id)
            await cb(d0, run_id)
            return ChatResult(
                raw_text="",
                is_transport_error=True,
                parse_failed=True,
                streamed_decisions=[d0],
                run_id=run_id,
            )

        bot = SimpleNamespace(self_id="1000000101")
        row = BufferedMessage(
            ts=1_796_900_000_000, adapter="milky", group_id=None,
            user_id="1000000111", nickname="FixtureUser", content="干活吧",
            origin=MessageOrigin.human(), image_urls=[], is_bot=False, id=102,
        )
        fake_misc = SimpleNamespace(group_profile_enabled=False, transport_error_fallback_text="")
        with patch.object(message_turns, "load_misc_config", return_value=fake_misc), \
             patch.object(message_turns, "send_text_with_media", side_effect=fake_send), \
             patch.object(message_turns.acp_client, "chat", side_effect=fake_chat):
            await message_turns._run_passive_turn(
                bot=bot, target=object(), adapter_name="milky",
                user_id="1000000111", group_id=None, text="干活吧",
                image_urls=[], is_private=True, now_ms=1_796_900_000_000,
                current_buffered=row, current_rows=[row],
            )
        self.assertEqual(sent_texts, ["已受理开始干活"])

    async def test_reactive_partial_stream_notifies_only_when_direct(self) -> None:
        for is_direct, expected_len in ((True, 2), (False, 1)):
            with self.subTest(is_direct=is_direct):
                sent_texts: list[str] = []
                group_id = "1000000129" if is_direct else "1000000130"
                self.active.trigger("milky", group_id, "1000000111", now_ms=1_796_900_000_000)

                async def fake_send(*, text, delivery=None, **kwargs):
                    if delivery is not None:
                        claim = self.ledger.claim_component_attempt(
                            run_id=delivery.run_id, component_id=delivery.component_id, owner="test",
                        )
                        self.ledger.mark_component_sent(
                            run_id=delivery.run_id, component_id=delivery.component_id,
                            msg_ids=[f"g-{len(sent_texts)}"], token=claim.token,
                        )
                    sent_texts.append(text)
                    return SendResult(ok=True, msg_ids=[f"g-{len(sent_texts) - 1}"])

                async def fake_chat(**kwargs):
                    cb = kwargs["stream_callback"]
                    run_id = f"acp-delivery-reactive-partial-{group_id}"
                    self.ledger.register_intent(
                        delivery_id=run_id, idempotency_key=f"idem-r-{group_id}",
                        scope_key=f"qqtpc:group:{group_id}", session_key=kwargs["session_key"],
                        delivery_generation=kwargs["delivery_generation"], source_event_id=None,
                        transport="standard",
                    )
                    d0 = {"body": "我先去查", "should_reply": True, "reply_to": ""}
                    cb.prepare(d0, run_id)
                    await cb(d0, run_id)
                    return ChatResult(
                        raw_text="",
                        is_transport_error=True,
                        parse_failed=True,
                        streamed_decisions=[d0],
                        run_id=run_id,
                    )

                bot = SimpleNamespace(self_id="1000000101")
                row = BufferedMessage(
                    ts=1_796_900_000_000, adapter="milky", group_id=group_id,
                    user_id="1000000111", nickname="FixtureUser", content="帮查下",
                    origin=MessageOrigin.human(), image_urls=[], is_bot=False, id=109,
                )
                fake_misc = SimpleNamespace(
                    group_profile_enabled=False,
                    transport_error_fallback_text="服务出错啦兜底文本",
                )
                with patch.object(message_turns, "load_misc_config", return_value=fake_misc), \
                     patch.object(message_turns, "send_text_with_media", side_effect=fake_send), \
                     patch.object(message_turns.acp_client, "chat", side_effect=fake_chat), \
                     patch.object(message_turns, "build_group_profile_block", return_value=None):
                    await message_turns._run_reactive_turn(
                        bot=bot, target=object(), adapter_name="milky",
                        group_id=group_id, user_id="1000000111",
                        text="帮查下", image_urls=[],
                        is_direct=is_direct, now_ms=1_796_900_000_000,
                        current_buffered=row, current_rows=[row],
                    )
                self.assertEqual(len(sent_texts), expected_len)
                if is_direct:
                    self.assertEqual(sent_texts[1], message_turns._PARTIAL_STREAM_INTERRUPTED_NOTICE)

    async def test_reactive_skips_streamed_resend_and_closes_window_at_turn_end(self) -> None:
        sent_texts: list[str] = []
        self.active.trigger("milky", "1000000121", "1000000111", now_ms=1_796_900_000_000)

        async def fake_send(*, text, delivery=None, **kwargs):
            if delivery is not None:
                claim = self.ledger.claim_component_attempt(
                    run_id=delivery.run_id, component_id=delivery.component_id, owner="test",
                )
                self.ledger.mark_component_sent(
                    run_id=delivery.run_id, component_id=delivery.component_id,
                    msg_ids=[f"g-{len(sent_texts)}"], token=claim.token,
                )
            sent_texts.append(text)
            return SendResult(ok=True, msg_ids=[f"g-{len(sent_texts) - 1}"])

        async def fake_chat(**kwargs):
            cb = kwargs["stream_callback"]
            run_id = "acp-delivery-stream-reactive"
            self.ledger.register_intent(
                delivery_id=run_id, idempotency_key="idem-3",
                scope_key="qqtpc:group:1000000121", session_key=kwargs["session_key"],
                delivery_generation=kwargs["delivery_generation"], source_event_id=None,
                transport="standard",
            )
            d0 = {"body": "好的这就退场", "should_reply": True, "reply_to": "", "_control": {"should_exit_active": True}, "_control_bound": True}
            cb.prepare(d0, run_id)
            await cb(d0, run_id)
            pairs = delivery_plan.units_from_decisions([d0])
            plan, comps = delivery_plan.build_batch_plan([u for _, u in pairs])
            self.ledger.publish_delivery(
                delivery_id=run_id, session_id="sid-g1", admission_id=None,
                prompt_id=None, plan=plan, components=comps,
            )
            return ChatResult(
                raw_text="§\n好的这就退场\n§",
                structured=d0,
                terminal_decisions=[d0],
                streamed_decisions=[d0],
                run_id=run_id,
            )

        bot = SimpleNamespace(self_id="1000000101")
        row = BufferedMessage(
            ts=1_796_900_000_000, adapter="milky", group_id="1000000121",
            user_id="1000000111", nickname="FixtureUser", content="没事了拜拜",
            origin=MessageOrigin.human(), image_urls=[], is_bot=False, id=103,
        )
        with patch.object(message_turns, "send_text_with_media", side_effect=fake_send), \
             patch.object(message_turns.acp_client, "chat", side_effect=fake_chat):
            await message_turns._run_reactive_turn(
                bot=bot, target=object(), adapter_name="milky",
                user_id="1000000111", group_id="1000000121", text="没事了拜拜",
                image_urls=[], is_direct=True, addressed_to_bot=True,
                now_ms=1_796_900_000_000, nickname="FixtureUser",
                current_buffered=row, current_rows=[row],
            )
        self.assertEqual(sent_texts, ["好的这就退场"])
        self.assertIsNone(self.active.get_if_trigger_alive("milky", "1000000121", now_ms=1_796_900_001_000))


class GlobalSplitterBoundaryAndAdapterParityTests(unittest.IsolatedAsyncioTestCase):
    """验证全局唯一切分器：剥离 AGY 私有切分器后，标准 ACP v2／v1／AGY 统一流式＋空闲刷尾。"""

    def test_no_parallel_agy_text_units_splitter_exists(self):
        agy_dir = ROOT / "nonebot_plugin_harness_acp" / "core" / "acp" / "adapters" / "agy_stdio"
        self.assertFalse((agy_dir / "text_units.py").exists())
        self.assertFalse(hasattr(client_module, "CAP_STREAM_UNITS"))
        self.assertFalse(hasattr(client_module.AgyStdioClient, "subscribe_units"))

    async def test_standard_v2_streams_units_before_turn_completion_and_flushes_at_tool_call(self):
        from nonebot_plugin_harness_acp.core.acp.session import Session

        events_in_order: list[str] = []
        finish_gate = asyncio.Event()
        first_unit_arrived = asyncio.Event()

        class _FakeV2Client:
            supports_system_prompt = True
            supports_resume = True
            supports_close = True
            supports_images = False
            disconnected = False

            def __init__(self, on_update):
                self._on_update = on_update
                self.sessions: dict[str, Session] = {}
                self._disc = asyncio.Event()

            async def new_session(self, cwd, *, system_prompt='', mcp_bearer=None):
                self.sessions["s-v2"] = Session(state="idle")
                return "s-v2"

            async def prompt(self, sid, blocks, *, idempotency_key, on_inserted=None, on_rejected=None, **_kw):
                self.sessions[sid].state = "running"
                if on_inserted is not None:
                    on_inserted("u-1")
                self._on_update(sid, {"sessionUpdate": "state_update", "state": "running"})
                self._on_update(sid, {"sessionUpdate": "user_message", "messageId": "u-1"})
                # 1) 发出第一段无尾换行 § 信封，然后立刻调用工具：必须在工具开始前就投递给用户。
                self._on_update(sid, {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": "a-1",
                    "content": {"type": "text", "text": "§\n正在查标准v2\n§"},
                })
                self._on_update(sid, {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "lookup",
                    "status": "in_progress",
                })

                async def _finish_later():
                    await finish_gate.wait()
                    self._on_update(sid, {
                        "sessionUpdate": "agent_message_chunk",
                        "messageId": "a-2",
                        "content": {"type": "text", "text": "§\n标准v2查完啦\n§"},
                    })
                    self._on_update(sid, {
                        "sessionUpdate": "state_update",
                        "state": "idle",
                        "terminal": {"stopReason": "end_turn"},
                    })
                    self.sessions[sid].state = "idle"

                asyncio.create_task(_finish_later())

            async def wait_disconnected(self):
                await self._disc.wait()

            async def close(self):
                self._disc.set()

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionKeyStore(Path(tmp) / "sk.db")
            self.addCleanup(store.close)
            manager = SessionManager()
            manager.bind_store(store)
            with patch.object(candidate_module, "session_manager", manager):
                async def _connect(_url, **_kw):
                    return _FakeV2Client(_kw["on_update"])

                cand = candidate_module.Candidate("http://127.0.0.1:1", tmp, 5.0, "", connect=_connect)
                self.addAsyncCleanup(cand.close)

                def on_unit(dec):
                    events_in_order.append(f"unit:{dec['body']}")
                    first_unit_arrived.set()

                def on_tool_boundary(_event):
                    events_in_order.append("tool_boundary")

                task = asyncio.create_task(cand.chat(
                    session_key="qqtpc+private+1",
                    content="查一下",
                    system_prompt="",
                    idempotency_key="idem-v2-stream",
                    on_unit=on_unit,
                    on_tool_boundary=on_tool_boundary,
                ))
                # 关键断言：回合尚未结束时，工具前的首条气泡已即时吐出且早于 tool_boundary！
                await asyncio.wait_for(first_unit_arrived.wait(), timeout=2.0)
                self.assertFalse(task.done())
                self.assertEqual(events_in_order, ["unit:正在查标准v2", "tool_boundary"])

                finish_gate.set()
                raw, _images = await asyncio.wait_for(task, timeout=2.0)
                self.assertEqual(
                    events_in_order,
                    ["unit:正在查标准v2", "tool_boundary", "unit:标准v2查完啦"],
                )
                from nonebot_plugin_harness_acp.core.reply_sections import split_text_units
                self.assertEqual(split_text_units(raw), ["正在查标准v2", "标准v2查完啦"])

    async def test_idle_tail_flush_releases_closed_section_without_trailing_newline(self):
        """末尾无尾换行的完整 \\n§ 在短空闲超时后自动刷尾，不卡等后续工具或回合结束。"""
        from nonebot_plugin_harness_acp.core.acp.session import Session

        emitted: list[str] = []
        emitted_event = asyncio.Event()
        release_turn = asyncio.Event()

        class _SlowTerminalClient:
            supports_system_prompt = True
            supports_resume = False
            supports_close = False
            supports_images = False
            disconnected = False

            def __init__(self, on_update):
                self._on_update = on_update
                self.sessions: dict[str, Session] = {}

            async def new_session(self, cwd, *, system_prompt='', mcp_bearer=None):
                self.sessions["s-idle"] = Session(state="idle")
                return "s-idle"

            async def prompt_to_completion(self, sid, blocks):
                self.sessions[sid].state = "running"
                # 故意发完不带尾换行的 \n§，然后长时间等待（既无 tool_call 也无 end_turn）。
                self._on_update(sid, {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "§\n后台跑着呢\n§"},
                })
                await release_turn.wait()
                self._on_update(sid, {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "§\n跑完收尾\n§"},
                })
                self.sessions[sid].state = "idle"
                return "end_turn", ("§\n后台跑着呢\n§§\n跑完收尾\n§", [])

            async def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionKeyStore(Path(tmp) / "sk.db")
            self.addCleanup(store.close)
            manager = SessionManager()
            manager.bind_store(store)
            with patch.object(candidate_module, "session_manager", manager), \
                 patch.object(candidate_module, "STREAM_IDLE_FLUSH_SEC", 0.05):
                async def _connect(_url, **_kw):
                    return _SlowTerminalClient(_kw["on_update"])

                cand = candidate_module.Candidate("http://127.0.0.1:1", tmp, 5.0, "", connect=_connect)
                self.addAsyncCleanup(cand.close)

                def on_unit(dec):
                    emitted.append(dec["body"])
                    emitted_event.set()

                task = asyncio.create_task(cand.chat(
                    session_key="qqtpc+private+2",
                    content="跑个后台",
                    system_prompt="",
                    idempotency_key="idem-idle-flush",
                    on_unit=on_unit,
                ))
                await asyncio.wait_for(emitted_event.wait(), timeout=2.0)
                self.assertFalse(task.done())
                self.assertEqual(emitted, ["后台跑着呢"])

                release_turn.set()
                raw, _images = await asyncio.wait_for(task, timeout=2.0)
                self.assertEqual(emitted, ["后台跑着呢", "跑完收尾"])
                from nonebot_plugin_harness_acp.core.reply_sections import split_text_units
                # 规范化终态正文不会把两段粘成 §§。
                self.assertEqual(split_text_units(raw), ["后台跑着呢", "跑完收尾"])


if __name__ == "__main__":
    unittest.main()
