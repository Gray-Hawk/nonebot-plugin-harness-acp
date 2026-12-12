"""多后端通用模型选择、标准 v2 跨边界防 §§ 粘连与无细节上游故障熔断回归测试。"""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from tests.test_acp_v2_wire import answer, handshake, peer

from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core import fault_breaker as fb
from nonebot_plugin_harness_acp.core.acp.candidate import Candidate, CandidateRefusal, _Turn
from nonebot_plugin_harness_acp.core.acp.session import (
    ModelSelectionError,
    Session,
    apply_session_model,
    resolve_model_config_value,
)
from nonebot_plugin_harness_acp.core.chat_result import ChatResult
from nonebot_plugin_harness_acp.core.reply_sections import SectionStreamSplitter
from nonebot_plugin_harness_acp.handlers import message_turns


class ModelConfigResolutionTests(unittest.TestCase):
    def test_flat_list_exact_match_and_miss(self) -> None:
        opt = {
            "configId": "model",
            "category": "model",
            "type": "select",
            "currentValue": "model-a",
            "options": [
                {"value": "model-a", "name": "Model A"},
                {"value": "model-b", "name": "Model B"},
            ],
        }
        val, candidates = resolve_model_config_value(opt, "model-b")
        self.assertEqual(val, "model-b")
        self.assertEqual(candidates, ["model-a", "model-b"])

        miss, candidates2 = resolve_model_config_value(opt, "prov/model-b")
        self.assertIsNone(miss)
        self.assertEqual(candidates2, ["model-a", "model-b"])

    def test_grouped_list_provider_slash_model_and_raw_value(self) -> None:
        dsh_val = json.dumps(["prov-alpha", "fast-v1"], separators=(",", ":"))
        opt = {
            "configId": "model",
            "category": "model",
            "type": "select",
            "currentValue": dsh_val,
            "options": [
                {
                    "groupId": "prov-alpha",
                    "name": "Alpha",
                    "options": [
                        {"value": dsh_val, "name": "Fast V1"},
                        {"value": "plain-v2", "name": "Plain V2"},
                    ],
                },
                {
                    "groupId": "prov-beta",
                    "name": "Beta",
                    "options": [
                        {"value": "prov-beta/pro-v3", "name": "Pro V3"},
                    ],
                },
            ],
        }
        # 折叠式：提供商/模型 精确映射到 JSON 数组原值、纯子串原值、带前缀原值
        val1, cands = resolve_model_config_value(opt, "prov-alpha/fast-v1")
        self.assertEqual(val1, dsh_val)
        self.assertEqual(cands, ["prov-alpha/fast-v1", "prov-alpha/plain-v2", "prov-beta/pro-v3"])

        val2, _ = resolve_model_config_value(opt, "prov-alpha/plain-v2")
        self.assertEqual(val2, "plain-v2")

        val3, _ = resolve_model_config_value(opt, "prov-beta/pro-v3")
        self.assertEqual(val3, "prov-beta/pro-v3")

        # 原始不透明 value 同样精确通过
        val4, _ = resolve_model_config_value(opt, dsh_val)
        self.assertEqual(val4, dsh_val)

        # 折叠式漏写提供商：拒绝模糊猜测
        miss, _ = resolve_model_config_value(opt, "fast-v1")
        self.assertIsNone(miss)

    def test_config_allows_model_on_all_acp_backends(self) -> None:
        c1 = Config(agent_acp_backend="standard", agent_acp_url="ws://127.0.0.1:8742/acp", agent_acp_model="m1")
        self.assertEqual(c1.agent_acp_model, "m1")
        c2 = Config(
            agent_acp_backend="standard_stdio",
            agent_acp_argv=["/bin/true"],
            agent_acp_cwd="/tmp",
            agent_acp_model="p/m2",
        )
        self.assertEqual(c2.agent_acp_model, "p/m2")
        with self.assertRaisesRegex(ValueError, "NUL"):
            Config(agent_acp_backend="standard", agent_acp_url="ws://127.0.0.1:8742/acp", agent_acp_model="m\x001")


class ApplySessionModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_blank_model_is_noop(self) -> None:
        wire = SimpleNamespace(sessions={}, set_config_option=AsyncMock())
        await apply_session_model(wire, "s1", "")
        wire.set_config_option.assert_not_awaited()

    async def test_grouped_model_selects_and_skips_when_already_current(self) -> None:
        raw_v1 = json.dumps(["p1", "m1"], separators=(",", ":"))
        raw_v2 = json.dumps(["p1", "m2"], separators=(",", ":"))
        opt = {
            "configId": "model",
            "category": "model",
            "type": "select",
            "currentValue": raw_v1,
            "options": [
                {
                    "groupId": "p1",
                    "name": "P1",
                    "options": [{"value": raw_v1, "name": "M1"}, {"value": raw_v2, "name": "M2"}],
                }
            ],
        }
        sess = Session(config_options=[opt])
        wire = SimpleNamespace(
            sessions={"s1": sess},
            set_config_option=AsyncMock(return_value=[{**opt, "currentValue": raw_v2}]),
        )
        # 已是当前模型：零 RPC
        await apply_session_model(wire, "s1", "p1/m1")
        wire.set_config_option.assert_not_awaited()

        # 切换到 p1/m2：发送原始 value 并核验确认
        await apply_session_model(wire, "s1", "p1/m2")
        wire.set_config_option.assert_awaited_once_with("s1", "model", raw_v2)

        # 不存在的模型：fail-closed 并带可读候选
        with self.assertRaises(ModelSelectionError) as ctx:
            await apply_session_model(wire, "s1", "p1/nonexistent")
        self.assertEqual(ctx.exception.reason, "unavailable")
        self.assertIn("p1/m2", str(ctx.exception))

    async def test_candidate_new_session_applies_model_and_discards_on_failure(self) -> None:
        raw_v1 = json.dumps(["p1", "m1"], separators=(",", ":"))
        raw_v2 = json.dumps(["p1", "m2"], separators=(",", ":"))
        model_opt = {
            "configId": "model",
            "category": "model",
            "type": "select",
            "currentValue": raw_v1,
            "options": [
                {
                    "groupId": "p1",
                    "name": "P1",
                    "options": [{"value": raw_v1, "name": "M1"}, {"value": raw_v2, "name": "M2"}],
                }
            ],
        }
        closed: list[str] = []
        set_calls: list[dict] = []

        async def server_ok(ws):
            await handshake(ws, capabilities={"session": {"systemPrompt": {}, "close": {}}})
            req = await ws.receive_json()
            self.assertEqual(req["method"], "session/new")
            await answer(ws, req, {"sessionId": "s-ok", "configOptions": [model_opt]})
            req2 = await ws.receive_json()
            self.assertEqual(req2["method"], "session/set_config_option")
            set_calls.append(req2["params"])
            await answer(ws, req2, {"configOptions": [{**model_opt, "currentValue": raw_v2}]})
            req3 = await ws.receive_json()
            self.assertEqual(req3["method"], "session/prompt")
            mid = "u-1"
            await answer(ws, req3, {"messageId": mid})
            await ws.send_json({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s-ok", "update": {"sessionUpdate": "state_update", "state": "running"}},
            })
            await ws.send_json({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s-ok", "update": {"sessionUpdate": "user_message", "messageId": mid, "content": []}},
            })
            await ws.send_json({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s-ok", "update": {"sessionUpdate": "agent_message_chunk", "messageId": "a-1", "content": {"type": "text", "text": "ok"}}},
            })
            await ws.send_json({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s-ok", "update": {"sessionUpdate": "state_update", "state": "idle", "stopReason": "end_turn"}},
            })

        async with peer(server_ok) as url:
            cand = Candidate(url, "/tmp", 10.0, "", model="p1/m2")
            try:
                reply, _ = await cand.chat(session_key="k1", content="hi", system_prompt="sys", idempotency_key="i1")
                self.assertEqual(reply, "ok")
                self.assertEqual(len(set_calls), 1)
                self.assertEqual(set_calls[0]["value"], raw_v2)
            finally:
                await cand.close()

        async def server_fail(ws):
            await handshake(ws, capabilities={"session": {"systemPrompt": {}, "close": {}}})
            req = await ws.receive_json()
            self.assertEqual(req["method"], "session/new")
            await answer(ws, req, {"sessionId": "s-bad", "configOptions": [model_opt]})
            req2 = await ws.receive_json()
            self.assertEqual(req2["method"], "session/close")
            closed.append(req2["params"]["sessionId"])
            await answer(ws, req2, {})

        async with peer(server_fail) as url:
            cand = Candidate(url, "/tmp", 10.0, "", model="p1/missing")
            try:
                with self.assertRaises(CandidateRefusal):
                    await cand.chat(session_key="k2", content="hi", system_prompt="sys", idempotency_key="i2")
                self.assertEqual(closed, ["s-bad"])
                self.assertNotIn("k2", cand._session_ids)
            finally:
                await cand.close()


class V2MultiStepTextBreakTests(unittest.TestCase):
    def test_same_message_id_across_tool_and_user_insert_breaks_line(self) -> None:
        emitted: list[dict] = []
        splitter = SectionStreamSplitter(emitted.append)
        turn = _Turn(approval=None, activity=None, splitter=splitter)
        turn.inserted("u1")
        turn.update({"sessionUpdate": "state_update", "state": "running"})
        turn.update({"sessionUpdate": "user_message", "messageId": "u1"})
        # 第一段无尾换行结束于 §
        turn.update({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a1",
            "content": {"type": "text", "text": "§\n第一句\n§"},
        }, first_agent_message=True)
        # 经历工具调用边界后，同 messageId 续发以 § 开头
        turn.update({"sessionUpdate": "tool_call", "toolCallId": "tc1", "title": "search"})
        turn.update({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a1",
            "content": {"type": "text", "text": "§\n第二句\n§"},
        })
        turn.stream_finalize()
        self.assertEqual([u["body"] for u in emitted], ["第一句", "第二句"])
        raw_text, _ = turn.foreground.output()
        self.assertEqual(raw_text, "§\n第一句\n§\n§\n第二句\n§")

    def test_hermes_style_existing_newline_and_distinct_message_ids_unchanged(self) -> None:
        emitted: list[dict] = []
        splitter = SectionStreamSplitter(emitted.append)
        turn = _Turn(approval=None, activity=None, splitter=splitter)
        turn.inserted("u1")
        turn.update({"sessionUpdate": "state_update", "state": "running"})
        turn.update({"sessionUpdate": "user_message", "messageId": "u1"})
        turn.update({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a1",
            "content": {"type": "text", "text": "§\n第一段\n§\n"},
        }, first_agent_message=True)
        turn.update({"sessionUpdate": "tool_call", "toolCallId": "tc1", "title": "tool"})
        turn.update({
            "sessionUpdate": "agent_message_chunk",
            "messageId": "a2",
            "content": {"type": "text", "text": "§\n第二段\n§\n"},
        }, first_agent_message=True)
        turn.stream_finalize()
        self.assertEqual([u["body"] for u in emitted], ["第一段", "第二段"])


class OpaqueUpstreamFaultBreakerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        fb.group_fault_breaker.reset()

    def tearDown(self) -> None:
        fb.group_fault_breaker.reset()

    async def test_consecutive_opaque_failures_trip_breaker_and_success_resets_streak(self) -> None:
        self.assertTrue(fb.is_opaque_upstream_failure(None, fb.OPAQUE_UPSTREAM_ERROR_DETAIL))
        self.assertFalse(fb.is_opaque_upstream_failure(503, fb.OPAQUE_UPSTREAM_ERROR_DETAIL))
        self.assertFalse(fb.is_opaque_upstream_failure(None, "other transient"))

        res = ChatResult(
            raw_text="",
            parse_failed=True,
            is_transport_error=True,
            transport_error_code=None,
            transport_error_detail=fb.OPAQUE_UPSTREAM_ERROR_DETAIL,
        )
        with patch.object(message_turns, "notify_masters_fault", new=AsyncMock()) as notify_mock:
            # 第一次无细节失败：不误熔断
            handled1 = await message_turns._handle_transport_fault(
                result=res,
                bot=object(),
                target=object(),
                adapter_name="milky",
                is_private=False,
                user_id="10002",
                group_id="20001",
                delivery_generation=1,
            )
            self.assertFalse(handled1)
            self.assertFalse(fb.group_fault_breaker.is_tripped())

            # 中间正常成功一次：清零连续计数
            fb.group_fault_breaker.note_success()

            # 再次第一次无细节失败：仍不误熔断
            handled2 = await message_turns._handle_transport_fault(
                result=res,
                bot=object(),
                target=object(),
                adapter_name="milky",
                is_private=False,
                user_id="10002",
                group_id="20001",
                delivery_generation=1,
            )
            self.assertFalse(handled2)
            self.assertFalse(fb.group_fault_breaker.is_tripped())

            # 紧接着第二次无细节失败：触发熔断并告警显式主人
            handled3 = await message_turns._handle_transport_fault(
                result=res,
                bot=object(),
                target=object(),
                adapter_name="milky",
                is_private=False,
                user_id="10002",
                group_id="20001",
                delivery_generation=1,
            )
            self.assertTrue(handled3)
            self.assertTrue(fb.group_fault_breaker.is_tripped())
            notify_mock.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
