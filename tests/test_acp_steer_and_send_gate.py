"""ACP 发送闸与中途插入（steer）全链路回归测试。"""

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
from nonebot_plugin_harness_acp.core import acp_client as acp_client_mod  # noqa: E402
from nonebot_plugin_harness_acp.core import delivery_plan  # noqa: E402
from nonebot_plugin_harness_acp.core.acp import candidate as candidate_module  # noqa: E402
from nonebot_plugin_harness_acp.core.acp import host as host_module  # noqa: E402
from nonebot_plugin_harness_acp.core.acp.host import ProductionHost  # noqa: E402
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager, AnchorRecord, Participant  # noqa: E402
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger  # noqa: E402
from nonebot_plugin_harness_acp.core.inflight import (  # noqa: E402
    InflightRegistry,
    MAX_PENDING_COMMISSIONS,
    PendingRoute,
    make_inflight_key,
)
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage  # noqa: E402
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource  # noqa: E402
from nonebot_plugin_harness_acp.core.prompt_builder import render_steer_rows  # noqa: E402
from nonebot_plugin_harness_acp.core.session import SessionManager  # noqa: E402
from nonebot_plugin_harness_acp.core.steer_seen import (  # noqa: E402
    _steer_seen_filter,
    _steer_seen_mark,
    _steer_seen_reset_for_test,
)
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore  # noqa: E402
from nonebot_plugin_harness_acp.handlers import message_relay as relay  # noqa: E402


# 独立合成 stdio ACP peer：支持工作工具切批、控制工具不切批与并发 steer 接管。
_STEER_PEER_CODE = r"""
import json, sys, threading, time
from pathlib import Path

scenario = sys.argv[1]
gate = Path(sys.argv[2])
lock = threading.Lock()
prompts = []

def emit(obj):
    with lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()

def update(sid, body):
    emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": body}})

def handle_prompt(rid, params):
    sid = params["sessionId"]
    blocks = params.get("prompt") or []
    text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
    with lock:
        prompts.append((rid, text))
        idx = len(prompts)
    if scenario == "work_tool_releases_steer":
        if idx == 1:
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n第一段受理\n§"}})
            update(sid, {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "run_command", "status": "in_progress"})
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                with lock:
                    if len(prompts) >= 2:
                        break
                time.sleep(0.02)
            update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": "tc-1", "status": "completed"})
            emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        else:
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"§\n收到插话：{text}\n§"}})
            emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
    elif scenario == "control_tool_keeps_batch":
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n甲\n§\n"}})
        update(sid, {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-ctl",
            "title": "call_mcp_tool",
            "status": "in_progress",
            "rawInput": {"ServerName": "nonebot", "ToolName": "submit_control", "Arguments": {"reply_to": "m:9"}},
        })
        update(sid, {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-ctl",
            "status": "completed",
            "rawOutput": json.dumps({
                "ok": True, "registered": True, "scope": "private", "target_id": "1000000101",
                "domain": "qqtpc", "error": None, "pending": 1,
                "fields": ["reply_to"], "control": {"reply_to": "m:9"},
            }),
        })
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "§\n乙\n§\n"}})
        emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})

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
                "agentInfo": {"name": "synthetic-steer", "version": "1.5.28"},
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
        threading.Thread(target=handle_prompt, args=(rid, params), daemon=True).start()
"""


def _human_msg(
    content: str,
    *,
    user_id: str = "1000000101",
    nickname: str = "UserA",
    group_id: str | None = None,
    msg_id: int | None = 101,
    ts: int = 1000,
    image_urls: list[str] | None = None,
    sticker_urls: list[str] | None = None,
    at_user_ids: tuple[str, ...] = (),
) -> BufferedMessage:
    return BufferedMessage(
        id=msg_id,
        ts=ts,
        adapter="milky",
        group_id=group_id,
        user_id=user_id,
        nickname=nickname,
        content=content,
        origin=MessageOrigin.human(),
        image_urls=list(image_urls or []),
        sticker_urls=list(sticker_urls or []),
        reply_to_ts=None,
        is_bot=False,
        at_user_ids=at_user_ids,
    )


class StreamQueueSendGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_batch_holds_gate_and_paces_until_close_batch(self):
        now = [0.0]
        sleeps: list[float] = []
        sends: list[tuple[str, float]] = []
        busy_events: list[bool] = []
        drained: list[list[str]] = []

        async def sleep(delay: float) -> None:
            sleeps.append(delay)
            now[0] += delay
            await asyncio.sleep(0)

        async def callback(decision: dict, _run_id: str) -> None:
            sends.append((decision["body"], now[0]))

        async def on_drained() -> None:
            drained.append([body for body, _ in sends])

        callback.set_busy = busy_events.append
        callback.on_drained = on_drained

        queue = delivery_plan.StreamDeliveryQueue(
            callback, "run-1", [], interval_sec=3.0, clock=lambda: now[0], sleep=sleep,
        )
        queue.put({"body": "甲", "should_reply": True}, batch=0)
        queue.put({"body": "乙", "should_reply": True}, batch=0)
        await asyncio.sleep(0.02)
        # 尚未 close_batch：哪怕队列已排空，发送闸仍保持占用，防碎片间提前 steer。
        self.assertTrue(queue.busy)
        self.assertEqual(drained, [])
        self.assertEqual(sends, [("甲", 0.0), ("乙", 3.0)])
        self.assertEqual(sleeps, [3.0])

        queue.close_batch(0)
        await queue.finish()
        self.assertFalse(queue.busy)
        self.assertEqual(busy_events[0], True)
        self.assertEqual(busy_events[-1], False)
        self.assertEqual(drained, [["甲", "乙"]])

    async def test_work_tool_batch_cut_skips_interval_and_releases_mid_turn(self):
        now = [0.0]
        sleeps: list[float] = []
        sends: list[tuple[str, float]] = []
        drained: list[list[str]] = []

        async def sleep(delay: float) -> None:
            sleeps.append(delay)
            now[0] += delay
            await asyncio.sleep(0)

        async def callback(decision: dict, _run_id: str) -> None:
            sends.append((decision["body"], now[0]))

        async def on_drained() -> None:
            drained.append([body for body, _ in sends])

        callback.set_busy = lambda _v: None
        callback.on_drained = on_drained

        queue = delivery_plan.StreamDeliveryQueue(
            callback, "run-2", [], interval_sec=3.0, clock=lambda: now[0], sleep=sleep,
        )
        queue.put({"body": "先查一下", "should_reply": True}, batch=0)
        queue.close_batch(0)
        await asyncio.sleep(0.02)
        self.assertEqual(drained, [["先查一下"]])
        self.assertFalse(queue.busy)

        # 下一批（工具返回后）无需等 3 秒节流。
        queue.put({"body": "查完了", "should_reply": True}, batch=1)
        await queue.finish()
        self.assertEqual(sends, [("先查一下", 0.0), ("查完了", 0.0)])
        self.assertEqual(sleeps, [])
        self.assertEqual(drained, [["先查一下"], ["先查一下", "查完了"]])

    async def test_cancelled_finish_resets_busy_gate(self):
        gate = asyncio.Event()
        busy_events: list[bool] = []

        async def callback(_decision: dict, _run_id: str) -> None:
            await gate.wait()

        callback.set_busy = busy_events.append
        queue = delivery_plan.StreamDeliveryQueue(callback, "run-3", [], interval_sec=0.0)
        queue.put({"body": "阻塞中", "should_reply": True}, batch=0)
        await asyncio.sleep(0.01)
        self.assertTrue(queue.busy)
        await queue.finish(cancelled=True)
        self.assertFalse(queue.busy)
        self.assertEqual(busy_events[-1], False)


class InflightAndSteerRenderTests(unittest.TestCase):
    def tearDown(self):
        _steer_seen_reset_for_test()

    def test_reply_batch_busy_preserves_extra_commissions_in_followup(self):
        reg = InflightRegistry()
        key = make_inflight_key("milky", False, "1000000101", "1000000121")
        bot = SimpleNamespace(self_id="1000000111")
        target = SimpleNamespace(private=False, id="1000000121")
        route = PendingRoute(bot=bot, target=target, mode="reactive")

        first = _human_msg("主委托", user_id="1000000101", group_id="1000000121", msg_id=1)
        self.assertEqual(
            reg.try_enter(key, first, is_direct=True, original_msg_id="p1", now_ms=100, commission=True, route=route),
            "entered",
        )
        self.assertEqual(reg.live_user_id(key), "1000000101")
        self.assertEqual(reg.live_bot_self_id(key), "1000000111")

        reg.set_reply_batch_busy(key, True)
        self.assertTrue(reg.reply_batch_busy(key))
        for idx in range(MAX_PENDING_COMMISSIONS + 1):
            uid = f"100000020{idx}"
            msg = _human_msg(f"委托{idx}", user_id=uid, group_id="1000000121", msg_id=10 + idx)
            res = reg.try_enter(
                key, msg, is_direct=True, original_msg_id=f"p{idx}", now_ms=200 + idx,
                commission=True, route=route,
            )
            self.assertEqual(res, "queued")
        # 超出 MAX_PENDING_COMMISSIONS 的条目在发送批期间暂存到 followup，不静默丢弃。
        self.assertIsNotNone(reg.peek_followup(key))
        self.assertEqual(len(reg.steer_pending(key)), MAX_PENDING_COMMISSIONS + 1)

    def test_render_steer_rows_unified_grammar_and_gates(self):
        group_row = _human_msg(
            "顺便看一下",
            user_id="1000000101",
            nickname="Alice",
            group_id="1000000121",
            msg_id=42,
            image_urls=["https://example.invalid/a.png"],
            at_user_ids=("1000000111",),
        )
        pres = render_steer_rows(
            [group_row], self_id="1000000111", adapter="milky", is_private=False,
        )
        self.assertIn("[有人@我]", pres.text)
        self.assertIn("[m:42]", pres.text)
        self.assertIn("[id=1000000101 user=Alice]", pres.text)
        self.assertIn("顺便看一下", pres.text)
        self.assertIn("(图#0)", pres.text)

        # 带媒体但无 m:id 必须失败关闭，回退多模态排队。
        no_id_media = _human_msg("看图", msg_id=None, image_urls=["https://example.invalid/b.png"])
        with self.assertRaises(ValueError):
            render_steer_rows([no_id_media], is_private=True)

        # 系统／bot 来源不得进入 steer。
        sys_row = BufferedMessage(
            id=None, ts=1000, adapter="milky", group_id=None, user_id="1000000101",
            nickname="sys", content="系统提示", origin=MessageOrigin.synthetic(MessageSource.FEEDBACK_RELAY),
            image_urls=[], reply_to_ts=None, is_bot=False,
        )
        with self.assertRaises(ValueError):
            render_steer_rows([sys_row], is_private=True)

    def test_steer_seen_filters_recent_without_affecting_unmarked(self):
        scope = make_inflight_key("milky", False, "1000000101", "1000000121")
        _steer_seen_mark(scope, 101)
        rows = [
            _human_msg("已注入", msg_id=101, group_id="1000000121"),
            _human_msg("未注入", msg_id=102, group_id="1000000121"),
            _human_msg("无号行", msg_id=None, group_id="1000000121"),
        ]
        filtered = _steer_seen_filter(scope, rows)
        self.assertEqual([r.id for r in filtered], [102, None])


class RelaySendGateIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.inflight = InflightRegistry()
        self.active = ActiveSessionManager()
        self.tmp = tempfile.TemporaryDirectory()
        self.session_store = SessionKeyStore(Path(self.tmp.name) / "sessions.db")
        self.sessions = SessionManager()
        self.sessions.bind_store(self.session_store)
        _steer_seen_reset_for_test()

    def tearDown(self):
        _steer_seen_reset_for_test()
        self.session_store.close()
        self.tmp.cleanup()

    async def test_private_direct_steer_blocked_by_batch_then_released_on_drain(self):
        key = make_inflight_key("milky", True, "1000000101", None)
        bot = SimpleNamespace(self_id="1000000111")
        target = SimpleNamespace(private=True, id="1000000101")
        route = PendingRoute(bot=bot, target=target, mode="passive")
        first = _human_msg("第一条", msg_id=1, ts=1000)
        self.assertEqual(
            self.inflight.try_enter(key, first, is_direct=True, original_msg_id="p1", now_ms=1000, commission=True, route=route),
            "entered",
        )
        self.inflight.set_reply_batch_busy(key, True)

        steered_calls: list[tuple[str, str]] = []

        async def fake_steer(session_key: str, content) -> bool:
            steered_calls.append((session_key, content))
            return True

        second = _human_msg("补充一下条件", msg_id=2, ts=1001)
        with patch.object(_mcp, "inflight", self.inflight), \
                patch.object(_mcp, "active_sessions", self.active), \
                patch.object(relay, "session_manager", self.sessions), \
                patch.object(relay.acp_client, "steer_acp", side_effect=fake_steer):
            # 1) 发送批占用期间，直注被发送闸拦住并标注 blocked_by_batch=True。
            res = await relay._maybe_steer_direct(
                target=target, adapter_name="milky", user_id="1000000101", nickname="Owner",
                group_id=None, msg_text="补充一下条件", is_direct=True, now_ms=1001,
                origin=MessageOrigin.human(), rows=[second], bot_self_id="1000000111",
            )
            self.assertFalse(res)
            self.assertTrue(res.blocked_by_batch)
            self.assertEqual(steered_calls, [])

            # 2) 消息落入执行槽排队。
            self.assertEqual(
                self.inflight.try_enter(
                    key, second, is_direct=True, original_msg_id="p2", now_ms=1001,
                    commission=True, fragments=[second], route=route,
                ),
                "queued",
            )
            self.assertEqual(len(self.inflight.steer_pending(key)), 1)

            # 3) 发送批排空打开发送闸 -> _release_acp_batch_inputs 自动释放并摘槽。
            self.inflight.set_reply_batch_busy(key, False)
            await relay._release_acp_batch_inputs(key, "milky", True, "1000000101", None)

        self.assertEqual(len(steered_calls), 1)
        self.assertIn("[m:2]:", steered_calls[0][1])
        self.assertIn("补充一下条件", steered_calls[0][1])
        self.assertEqual(self.inflight.steer_pending(key), [])
        # 已注入行记入 steer_seen 去重名单。
        self.assertEqual(_steer_seen_filter(key, [second]), [])

    async def test_group_direct_eligibility_and_followup_steer_fallback(self):
        gid = "1000000121"
        owner = "1000000101"
        pinned_user = "1000000102"
        stranger = "1000000103"
        key = make_inflight_key("milky", False, owner, gid)
        bot = SimpleNamespace(self_id="1000000111")
        target = SimpleNamespace(private=False, id=gid)
        route = PendingRoute(bot=bot, target=target, mode="reactive")

        first = _human_msg("开始查", user_id=owner, group_id=gid, msg_id=10, ts=1000)
        self.assertEqual(
            self.inflight.try_enter(key, first, is_direct=True, original_msg_id="p10", now_ms=1000, commission=True, route=route),
            "entered",
        )
        session = self.active.trigger("milky", gid, owner, now_ms=1000)
        self.active.pin_anchor(
            session,
            AnchorRecord(
                participants=[Participant(user_id=pinned_user, nickname="PeerB", joined_ts=1000)],
                text="测试任务",
                ts=1000,
                m_id=10,
            ),
            master_ids=set(),
            max_age_ms=600_000,
            now_ms=1000,
        )

        steered_calls: list[str] = []
        allow_steer = [True]

        async def fake_steer(_session_key: str, content) -> bool:
            if not allow_steer[0]:
                return False
            steered_calls.append(content)
            return True

        with patch.object(_mcp, "inflight", self.inflight), \
                patch.object(_mcp, "active_sessions", self.active), \
                patch.object(relay, "session_manager", self.sessions), \
                patch.object(relay.acp_client, "steer_acp", side_effect=fake_steer):
            # 1) 陌生人直说 @ 不在资格集合内，不可直注（且非发送批拦截）。
            r_stranger = await relay._maybe_steer_direct(
                target=target, adapter_name="milky", user_id=stranger, nickname="PeerC",
                group_id=gid, msg_text="也帮我查查", is_direct=True, now_ms=1010,
                origin=MessageOrigin.human(),
                rows=[_human_msg("也帮我查查", user_id=stranger, nickname="PeerC", group_id=gid, msg_id=11)],
                bot_self_id="1000000111",
            )
            self.assertFalse(r_stranger)
            self.assertFalse(r_stranger.blocked_by_batch)

            # 2) 在钉锚参与者直说 @ 具备资格，成功直注并带统一身份头。
            r_pinned = await relay._maybe_steer_direct(
                target=target, adapter_name="milky", user_id=pinned_user, nickname="PeerB",
                group_id=gid, msg_text="加个过滤条件", is_direct=True, now_ms=1020,
                origin=MessageOrigin.human(),
                rows=[_human_msg("加个过滤条件", user_id=pinned_user, nickname="PeerB", group_id=gid, msg_id=12)],
                bot_self_id="1000000111",
            )
            self.assertTrue(r_pinned)
            self.assertEqual(len(steered_calls), 1)
            self.assertIn("[id=1000000102 user=PeerB]", steered_calls[0])

            # 3) 群聊非委托跟帖走 _handle_reactive_path -> steer 成功即摘槽。
            await relay._handle_reactive_path(
                bot=bot, target=target, adapter_name="milky", user_id=stranger, nickname="PeerC",
                group_id=gid, text="补充一句旁白", image_urls=[], is_direct=False,
                addressed_to_bot=False, now_ms=1030, origin=MessageOrigin.human(),
                trigger_db_id=13,
            )
            self.assertEqual(len(steered_calls), 2)
            self.assertIn("补充一句旁白", steered_calls[1])
            self.assertIsNone(self.inflight.peek_followup(key))

            # 4) 适配器拒收 steer（如收尾期或非 steer 后端）时，跟帖原样留槽等待接力。
            allow_steer[0] = False
            await relay._handle_reactive_path(
                bot=bot, target=target, adapter_name="milky", user_id=stranger, nickname="PeerC",
                group_id=gid, text="别丢我", image_urls=[], is_direct=False,
                addressed_to_bot=False, now_ms=1040, origin=MessageOrigin.human(),
                trigger_db_id=14,
            )
            queued = self.inflight.peek_followup(key)
            self.assertIsNotNone(queued)
            self.assertIn("别丢我", queued.msg.content)


class HostWorkToolBoundaryAndSteerE2ETests(unittest.IsolatedAsyncioTestCase):
    async def test_work_tool_boundary_opens_gate_and_acp_client_steer_bypasses_mutex(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            peer = tmp_path / "peer.py"
            peer.write_text(_STEER_PEER_CODE, encoding="utf-8")
            gate = tmp_path / "gate"
            ledger = DeliveryLedger(tmp_path / "delivery.db")
            session_store = SessionKeyStore(tmp_path / "sessions.db")
            sessions = SessionManager()
            sessions.bind_store(session_store)
            cfg = Config(
                agent_acp_backend="agy_stdio",
                agent_acp_argv=[sys.executable, "-u", str(peer), "work_tool_releases_steer", str(gate)],
                agent_acp_cwd=str(tmp_path),
                agent_api_timeout=15.0,
                agent_mcp_enabled=False,
            )
            host = ProductionHost(cfg)
            client = acp_client_mod.ACPClient()
            client._acp_host = host

            inflight = InflightRegistry()
            key = make_inflight_key("milky", True, "1000000101", None)
            first = _human_msg("先跑长任务", msg_id=1, ts=1000)
            inflight.try_enter(key, first, is_direct=True, original_msg_id="p1", now_ms=1000, commission=True)

            delivered: list[str] = []
            busy_trace: list[bool] = []
            steer_done = asyncio.Event()

            async def stream_cb(decision: dict, run_id: str) -> None:
                delivered.append(decision["body"])

            def set_busy(val: bool) -> None:
                busy_trace.append(val)
                inflight.set_reply_batch_busy(key, val)

            async def on_drained() -> None:
                # 第 0 批排空且工作工具仍在执行 -> 立刻通过 ACPClient.steer_acp 绕过会话锁插入。
                if not steer_done.is_set():
                    ok = await client.steer_acp("qqtpc+private+1000000101", "顺便带份结果")
                    self.assertTrue(ok)
                    steer_done.set()

            stream_cb.interval_sec = 0.0
            stream_cb.set_busy = set_busy
            stream_cb.on_drained = on_drained

            try:
                with patch.object(host_module, "session_manager", sessions), \
                        patch.object(candidate_module, "session_manager", sessions), \
                        patch.object(_mcp, "delivery_ledger", ledger), \
                        patch.object(acp_client_mod, "plugin_config", cfg):
                    result = await client.chat(
                        text="先跑长任务",
                        session_key="qqtpc+private+1000000101",
                        user_id="1000000101",
                        group_id=None,
                        adapter_name="milky",
                        is_private=True,
                        mode="passive",
                        expect_structured=True,
                        bot_self_id="1000000111",
                        acp_prompt_blocks=[{"type": "text", "text": "SYS"}],
                        stream_callback=stream_cb,
                    )
            finally:
                await client.close_acp()
                ledger.close()
                session_store.close()

            self.assertTrue(steer_done.is_set())
            self.assertFalse(result.parse_failed)
            self.assertEqual(delivered, ["第一段受理", "收到插话：顺便带份结果"])
            self.assertEqual(busy_trace[0], True)
            self.assertEqual(busy_trace[-1], False)

    async def test_control_tool_does_not_close_batch_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            peer = tmp_path / "peer.py"
            peer.write_text(_STEER_PEER_CODE, encoding="utf-8")
            gate = tmp_path / "gate"
            ledger = DeliveryLedger(tmp_path / "delivery.db")
            session_store = SessionKeyStore(tmp_path / "sessions.db")
            sessions = SessionManager()
            sessions.bind_store(session_store)
            cfg = Config(
                agent_acp_backend="agy_stdio",
                agent_acp_argv=[sys.executable, "-u", str(peer), "control_tool_keeps_batch", str(gate)],
                agent_acp_cwd=str(tmp_path),
                agent_api_timeout=15.0,
                agent_mcp_enabled=True,
                agent_mcp_host="127.0.0.1",
            )
            host = ProductionHost(cfg)
            delivered: list[str] = []
            drained_snapshots: list[list[str]] = []

            async def stream_cb(decision: dict, _run_id: str) -> None:
                delivered.append(decision["body"])

            async def on_drained() -> None:
                drained_snapshots.append(list(delivered))

            stream_cb.interval_sec = 0.0
            stream_cb.set_busy = lambda _v: None
            stream_cb.on_drained = on_drained

            try:
                with patch.object(host_module, "session_manager", sessions), \
                        patch.object(candidate_module, "session_manager", sessions):
                    result = await host.chat(
                        tracker=ledger,
                        session_key="qqtpc+private+1000000101",
                        content="测试控制工具不切批",
                        prompt_blocks=[{"type": "text", "text": "SYS"}],
                        scope=dict(
                            adapter="milky", is_private=True, user_id="1000000101", group_id=None,
                            bot_self_id="1000000111", mode="passive", expect_structured=True,
                            delivery_generation=0, source_event_id=None,
                        ),
                        approval_callback=None,
                        activity_callback=None,
                        stream_callback=stream_cb,
                    )
            finally:
                await host.close()
                ledger.close()
                session_store.close()

            self.assertFalse(result.parse_failed)
            self.assertEqual(delivered, ["甲", "乙"])
            # submit_control 不切批，整批只在两段全部发完后释放一次。
            self.assertEqual(drained_snapshots, [["甲", "乙"]])


if __name__ == "__main__":
    unittest.main()
