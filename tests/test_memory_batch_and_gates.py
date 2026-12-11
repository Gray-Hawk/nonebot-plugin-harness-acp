"""回归：记忆 300 条攒批、/clear 前置收集、/compact 与自动压缩后置收集、T1-5m 预刷及维护闭闸。"""
from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.acp.candidate import Candidate, CandidateRefusal
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, PendingRoute, make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore
from nonebot_plugin_harness_acp.handlers import commands, message_relay as relay, message_turns as turns
from nonebot_plugin_harness_acp.memory.ingest import MemoryIngestor
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig
from nonebot_plugin_harness_acp.memory.store import MemoryStore
from nonebot_plugin_harness_acp.tasks.idle_actions import IdleActionScanner, T1_MEMORY_PREFLUSH_SEC


def _make_msg(
    content: str,
    *,
    user_id: str = "10001",
    group_id: str | None = None,
    ts: int = 1000,
    delivery_generation: int | None = 0,
) -> BufferedMessage:
    return BufferedMessage(
        ts=ts,
        adapter="milky",
        group_id=group_id,
        user_id=user_id,
        nickname="tester",
        content=content,
        origin=MessageOrigin.human(),
        delivery_generation=delivery_generation,
    )


class _StubMemoryService:
    """用真实 MemoryStore 驱动游标与入库，隔离外部模型调用。"""

    def __init__(self, store: MemoryStore) -> None:
        self.started = True
        self._store = store
        self.ingest_calls: list[tuple[str, str]] = []
        self.advance_calls: list[tuple[str, int]] = []
        self.gate_started: asyncio.Event | None = None
        self.gate_release: asyncio.Event | None = None
        self.timeline: list[str] | None = None

    def get_cursor_row_id(self, session_key: str) -> int | None:
        row = self._store.get_cursor(session_key)
        return int(row.last_row_id) if row is not None else None

    def get_scope_cursor_row_id(self, logical_scope: str) -> int | None:
        return self._store.max_scope_cursor(logical_scope)

    async def advance_cursor_only(self, session_key: str, *, logical_scope: str, last_row_id: int) -> None:
        self.advance_calls.append((session_key, int(last_row_id)))
        self._store.advance_cursor(session_key, logical_scope=logical_scope, last_row_id=int(last_row_id))

    async def ingest_session(self, session_key: str, *, logical_scope: str, source) -> object:
        self.ingest_calls.append((session_key, logical_scope))
        if self.timeline is not None:
            self.timeline.append("flush_start")
        if self.gate_started is not None:
            self.gate_started.set()
        if self.gate_release is not None:
            await self.gate_release.wait()
        report = await MemoryIngestor(
            self._store, session_id=session_key, logical_scope=logical_scope, source=source,
        ).pull()
        if self.timeline is not None:
            self.timeline.append("flush_done")
        return report


class MemoryBatchAndGateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        turns._memory_flushing.clear()

    def tearDown(self) -> None:
        turns._memory_flushing.clear()

    async def test_300_message_batch_threshold_and_sticker_only_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = MessageStore(root / "messages.sqlite")
            self.addCleanup(messages.close)
            mem_store = MemoryStore(root / "facts.sqlite")
            self.addCleanup(mem_store.close)
            ledger = DeliveryLedger(root / "delivery.sqlite")
            self.addCleanup(ledger.close)
            ledger.register_intent(
                delivery_id="d1", idempotency_key="k1", scope_key="qqtpc:private:10001",
                session_key="nb-g1", delivery_generation=0, source_event_id=None, transport="standard",
            )
            ledger.publish_delivery(
                delivery_id="d1", plan=None, components=(), session_id="s1",
                prompt_id=None, admission_id=None, execution_generation=None,
            )
            service = _StubMemoryService(mem_store)
            result = SimpleNamespace(run_id="d1", acp_memory_sources=())

            # 299 条未达 300 门槛：不派发后台抽取。
            for i in range(299):
                messages.append(_make_msg(f"第 {i} 条对话", ts=1000 + i))

            pending: list = []
            mcp_stub = SimpleNamespace(delivery_ledger=ledger, message_store=messages)
            with patch.object(turns, "plugin_config", SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, "_memory_service", return_value=service), \
                 patch.object(turns, "_mcp", mcp_stub), \
                 patch.object(turns, "spawn_bg_task", side_effect=lambda coro, **_: pending.append(coro)):
                turns._schedule_memory_ingest(
                    result=result, natural=True, scope="qqtpc:private:10001",
                    adapter_name="milky", is_private=True, user_id="10001", group_id=None,
                )
                self.assertEqual(len(pending), 0)

                # 补第 300 条：恰好触发 1 次攒批抽取。
                mid300 = messages.append(_make_msg("第 300 条重要决定", ts=2000))
                turns._schedule_memory_ingest(
                    result=result, natural=True, scope="qqtpc:private:10001",
                    adapter_name="milky", is_private=True, user_id="10001", group_id=None,
                )
                self.assertEqual(len(pending), 1)
                await pending.pop()

                self.assertEqual(len(service.ingest_calls), 1)
                self.assertEqual(mem_store.get_cursor("nb-transcript:nb-g1").last_row_id, mid300)

                # 之后再追加 5 条纯表情包：flush_scope_memory 只推进游标、零模型调用。
                last_sticker = 0
                for j in range(5):
                    last_sticker = messages.append(_make_msg("[表情包]", ts=3000 + j))
                flushed = await turns.flush_scope_memory(
                    session_key="nb-g1", adapter_name="milky", is_private=True,
                    user_id="10001", group_id=None, min_messages=1,
                )
                self.assertTrue(flushed)
                self.assertEqual(len(service.ingest_calls), 1)
                self.assertEqual(len(service.advance_calls), 1)
                self.assertEqual(mem_store.get_cursor("nb-transcript:nb-g1").last_row_id, last_sticker)

                # 换新世代 nb-g2 后：跨世代游标延续 last_sticker，不会重采旧消息。
                flushed_new_gen = await turns.flush_scope_memory(
                    session_key="nb-g2", adapter_name="milky", is_private=True,
                    user_id="10001", group_id=None, min_messages=1,
                )
                self.assertFalse(flushed_new_gen)
                self.assertEqual(len(service.ingest_calls), 1)

    async def test_manual_clear_waits_for_flush_holds_gate_and_drains_post_clear_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = MessageStore(root / "messages.sqlite")
            self.addCleanup(messages.close)
            mem_store = MemoryStore(root / "facts.sqlite")
            self.addCleanup(mem_store.close)
            service = _StubMemoryService(mem_store)
            service.gate_started = asyncio.Event()
            service.gate_release = asyncio.Event()

            old_mid = messages.append(_make_msg("清理前的关键记忆", ts=1000))
            inflight = InflightRegistry()
            manager = SessionManager()
            key = make_inflight_key("milky", True, "10001", None)
            bot = SimpleNamespace(self_id="99999")
            target = commands.alconna.Target("10001", private=True)
            event = SimpleNamespace(get_user_id=lambda: "10001", message_id=88)

            # 预先塞一条清场前已排队的旧输入，确认 /clear 启动即淘汰旧排队。
            pre_msg = _make_msg("清场前的残留", ts=900, delivery_generation=0)
            inflight.try_enter(
                key, _make_msg("运行中老轮", ts=800, delivery_generation=0),
                is_direct=True, original_msg_id=1, now_ms=800, commission=True,
                route=PendingRoute(bot, target, "passive"),
            )
            inflight.try_enter(
                key, pre_msg, is_direct=True, original_msg_id=2, now_ms=900, commission=True,
                route=PendingRoute(bot, target, "passive"),
            )

            clear_acp = AsyncMock(return_value=True)
            refired: list = []
            sent_replies: list[str] = []

            async def fake_send(self_msg, **kwargs):
                sent_replies.append(str(self_msg))

            mcp_stub = SimpleNamespace(inflight=inflight, message_store=messages, delivery_ledger=None)
            with patch.object(turns, "plugin_config", SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, "_memory_service", return_value=service), \
                 patch.object(turns, "_mcp", mcp_stub), \
                 patch.object(commands, "_mcp", mcp_stub), \
                 patch.object(commands, "session_manager", manager), \
                 patch.object(commands, "acp_client", SimpleNamespace(clear_acp_session=clear_acp)), \
                 patch.object(commands.alconna, "get_target", return_value=target), \
                 patch.object(commands, "check_isolation", return_value=True), \
                 patch.object(commands, "get_adapter_name", return_value="milky"), \
                 patch.object(commands.alconna.UniMessage, "send", fake_send), \
                 patch.object(relay, "_spawn_pending_refire", side_effect=lambda k, e, **kw: refired.append((k, e))):
                clear_task = asyncio.create_task(commands.handle_clear(bot, event, None))
                await asyncio.wait_for(service.gate_started.wait(), 2)

                # 1. 小模型收集未结束前：还没真正 clear，世代仍为 0，信息闸紧闭（steer 被挡）。
                self.assertEqual(manager.get_delivery_generation("milky", True, "10001", None), 0)
                self.assertTrue(inflight.is_inflight(key))
                self.assertTrue(inflight.is_maintenance_locked(key))
                self.assertTrue(inflight.reply_batch_busy(key))
                clear_acp.assert_not_awaited()

                # 2. 老轮此刻恰好收尾：exit 只清 turn_active，绝不拆闸。
                inflight.exit(key)
                self.assertTrue(inflight.is_inflight(key))
                self.assertTrue(inflight.is_maintenance_locked(key))

                # 3. 收集等待期间用户发来新消息：必须排队不直开新轮，且不混入本次清场提炼。
                during_mid = messages.append(_make_msg("清场后新话题", ts=2000))
                during_msg = _make_msg("清场后新话题", ts=2000, delivery_generation=0)
                during_msg.id = during_mid
                entered = inflight.try_enter(
                    key, during_msg, is_direct=True, original_msg_id=99, now_ms=2000,
                    commission=True, route=PendingRoute(bot, target, "passive"),
                )
                self.assertEqual(entered, "queued")

                # 4. 放行小模型收集完成。
                service.gate_release.set()
                await asyncio.wait_for(clear_task, 2)

                # 验证顺序与收口：真正清场完成，只提炼到 old_mid（不含 during_mid），开闸后把新话题接力给新世代。
                self.assertEqual(manager.get_delivery_generation("milky", True, "10001", None), 1)
                clear_acp.assert_awaited_once()
                self.assertFalse(inflight.is_maintenance_locked(key))
                self.assertEqual(mem_store.max_scope_cursor("qqtpc:private:10001"), old_mid)
                self.assertEqual(len(refired), 1)
                self.assertEqual(refired[0][1].msg.content, "清场后新话题")
                self.assertEqual(refired[0][1].msg.delivery_generation, 1)
                self.assertTrue(any("会话已重置" in s for s in sent_replies))

    async def test_manual_compact_holds_gate_across_compact_and_post_flush(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = MessageStore(root / "messages.sqlite")
            self.addCleanup(messages.close)
            mem_store = MemoryStore(root / "facts.sqlite")
            self.addCleanup(mem_store.close)
            timeline: list[str] = []
            service = _StubMemoryService(mem_store)
            service.timeline = timeline
            service.gate_started = asyncio.Event()
            service.gate_release = asyncio.Event()

            mid = messages.append(_make_msg("压缩前讨论的架构方案", ts=1000))
            inflight = InflightRegistry()
            manager = SessionManager()
            key = make_inflight_key("milky", True, "10001", None)
            bot = SimpleNamespace(self_id="99999")
            target = commands.alconna.Target("10001", private=True)

            compact_started = asyncio.Event()
            compact_release = asyncio.Event()

            async def fake_chat(**kwargs):
                timeline.append("compact_start")
                self.assertTrue(inflight.is_maintenance_locked(key))
                self.assertTrue(inflight.reply_batch_busy(key))
                compact_started.set()
                await compact_release.wait()
                timeline.append("compact_done")
                return SimpleNamespace(
                    is_interrupted=False, is_stale_generation=False, parse_failed=False,
                    acp_memory_sources=(), terminal_decisions=[], run_id=None, user_notice=None,
                )

            refired: list = []
            mcp_stub = SimpleNamespace(inflight=inflight, message_store=messages, delivery_ledger=None)
            with patch.object(turns, "plugin_config", SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, "_memory_service", return_value=service), \
                 patch.object(turns, "_mcp", mcp_stub), \
                 patch.object(turns, "session_manager", manager), \
                 patch.object(turns, "_spawn_pending_refire", side_effect=lambda k, e, **kw: (timeline.append("refire"), refired.append(e))):
                task = asyncio.create_task(
                    turns.run_native_slash(
                        bot=bot, target=target,
                        client=SimpleNamespace(chat=fake_chat),
                        route=("milky", True, "10001", None),
                        session_key="nb-compact-1",
                        source_event_id=None,
                        text="/compact",
                        name="compact",
                    )
                )
                await asyncio.wait_for(compact_started.wait(), 2)
                # /compact 执行期间：信息闸闭锁，新消息只能排队。
                queued_res = inflight.try_enter(
                    key, _make_msg("压缩期间发的消息", ts=2000, delivery_generation=0),
                    is_direct=True, original_msg_id=55, now_ms=2000, commission=True,
                    route=PendingRoute(bot, target, "passive"),
                )
                self.assertEqual(queued_res, "queued")
                compact_release.set()

                # 压缩完成后立刻进入记忆收集，闸仍保持关闭。
                await asyncio.wait_for(service.gate_started.wait(), 2)
                self.assertTrue(inflight.is_maintenance_locked(key))
                self.assertEqual(refired, [])

                service.gate_release.set()
                await asyncio.wait_for(task, 2)

                self.assertEqual(timeline, ["compact_start", "compact_done", "flush_start", "flush_done", "refire"])
                self.assertFalse(inflight.is_maintenance_locked(key))
                self.assertEqual(mem_store.get_cursor("nb-transcript:nb-compact-1").last_row_id, mid)
                self.assertEqual(len(refired), 1)
                self.assertEqual(refired[0].msg.content, "压缩期间发的消息")

    async def test_idle_auto_compress_flushes_memory_and_t1_5min_preflush_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = MessageStore(root / "messages.sqlite")
            self.addCleanup(messages.close)
            mem_store = MemoryStore(root / "facts.sqlite")
            self.addCleanup(mem_store.close)
            service = _StubMemoryService(mem_store)
            inflight = InflightRegistry()
            session_store = SessionKeyStore(root / "sessions.sqlite")
            self.addCleanup(session_store.close)
            manager = SessionManager()
            manager.bind_store(session_store)

            mid1 = messages.append(BufferedMessage(
                ts=1000, adapter="qq", group_id=None, user_id="10001", nickname="tester",
                content="自动压缩前的重要偏好", origin=MessageOrigin.human(),
            ))
            skey = manager.get_session_key("qq", True, "10001", None)
            manager.mark_activity("qq", True, "10001", None, now=1000.0, force=True)
            manager.advance_push_watermark("qq", "10001", None, mid1, expected_key=skey, is_private=True)

            idle_client = AsyncMock()
            idle_client.idle_acp = AsyncMock(return_value=None)
            idle_client.clear_acp_session = AsyncMock(return_value=True)
            cfg = parse_chat_config(dict(
                session_idle_reset_sec=1800,
                session_auto_compress_sec=600,
                session_cache_keepalive_sec=0,
            ))
            scanner = IdleActionScanner(
                manager=manager, config_loader=lambda: cfg, inflight=inflight, client=idle_client,
            )
            # 确认动作注册顺序不变。
            self.assertEqual([a.name for a in scanner.registered_actions()], ["clear", "compress", "keepalive"])

            mcp_stub = SimpleNamespace(inflight=inflight, message_store=messages, delivery_ledger=None, active_sessions=None)
            with patch.object(turns, "plugin_config", SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, "_memory_service", return_value=service), \
                 patch.object(turns, "_mcp", mcp_stub):
                # 1. t=1600 (空闲 600s)：触发自动压缩 + 压缩后收集记忆（floor 推进不影响回采）。
                done = await scanner.sweep(now=1600.0)
                self.assertEqual([r.action for r in done], ["compress"])
                self.assertEqual(len(service.ingest_calls), 1)
                self.assertEqual(mem_store.get_cursor(f"nb-transcript:{skey}").last_row_id, mid1)

                # 2. 重新武装并追加新消息，验证 T1 前 5 分钟（1800 - 300 = 1500s）预刷。
                mid2 = messages.append(BufferedMessage(
                    ts=2000, adapter="qq", group_id=None, user_id="10001", nickname="tester",
                    content="清理前的新决定", origin=MessageOrigin.human(),
                ))
                manager.mark_activity("qq", True, "10001", None, now=2000.0, force=True)
                cfg = parse_chat_config(dict(
                    session_idle_reset_sec=1800,
                    session_auto_compress_sec=0,
                    session_cache_keepalive_sec=0,
                ))

                # 差 1 秒到 T1-5m：不触发。
                await scanner.sweep(now=2000.0 + 1800 - T1_MEMORY_PREFLUSH_SEC - 1)
                self.assertEqual(len(service.ingest_calls), 1)

                # 到达 T1-5m：触发预刷，不触发 clear，T1 仍保持武装。
                done_pre = await scanner.sweep(now=2000.0 + 1800 - T1_MEMORY_PREFLUSH_SEC)
                self.assertEqual(done_pre, [])
                self.assertEqual(len(service.ingest_calls), 2)
                self.assertEqual(mem_store.get_cursor(f"nb-transcript:{skey}").last_row_id, mid2)

                # 60 秒后再次扫描：幂等不重复预刷。
                await scanner.sweep(now=2000.0 + 1800 - T1_MEMORY_PREFLUSH_SEC + 60)
                self.assertEqual(len(service.ingest_calls), 2)

                # 到达 T1+1s：正常触发自动清理。
                done_clear = await scanner.sweep(now=2000.0 + 1801)
                self.assertEqual([r.action for r in done_clear], ["clear"])

    async def test_candidate_idle_turn_allows_native_compact_extension(self) -> None:
        cand = Candidate(url="ws://127.0.0.1:1", timeout=5, bearer=None, cwd="/tmp")
        cand._session_ids["nb-1"] = "sid-1"
        cand._system_prompts["nb-1"] = "sys"

        # 1. 无 native_compact 能力的非 V2Client 仍被拒绝。
        plain_wire = SimpleNamespace(
            disconnected=False,
            sessions={"sid-1": SimpleNamespace(state="idle", available_commands=[{"name": "compact"}])},
        )
        cand._client = plain_wire
        with self.assertRaises(CandidateRefusal):
            await cand.idle_turn("nb-1", "compress")

        # 2. 声明了 native_compact 能力的适配传输允许执行自动压缩。
        prompted: list = []

        async def prompt_to_completion(sid, blocks):
            prompted.append((sid, blocks))
            return ("end_turn", "")

        ext_wire = SimpleNamespace(
            disconnected=False,
            extension=SimpleNamespace(capabilities=frozenset({"native_compact"})),
            sessions={"sid-1": SimpleNamespace(state="idle", available_commands=[{"name": "compact"}])},
            prompt_to_completion=prompt_to_completion,
        )
        cand._client = ext_wire
        await cand.idle_turn("nb-1", "compress")
        self.assertEqual(len(prompted), 1)
        self.assertEqual(prompted[0][0], "sid-1")
        self.assertEqual(prompted[0][1][0]["text"], "/compact")

    async def test_real_memory_service_cursor_only_and_scope_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_store = MemoryStore(root / "facts.db")
            self.addCleanup(mem_store.close)
            stub_index = SimpleNamespace(open=lambda: None, close=lambda: None)
            stub_embed = SimpleNamespace(embed=lambda texts: [[0.0] * 512 for _ in texts])
            svc = MemoryService(
                MemoryServiceConfig(enabled=True, data_dir=root / "mem"),
                store=mem_store,
                index=stub_index,
                embedding=stub_embed,
            )
            await svc.start()
            self.addAsyncCleanup(svc.stop)
            self.assertIsNone(svc.get_cursor_row_id("nb-transcript:g1"))
            self.assertIsNone(svc.get_scope_cursor_row_id("qqtpc:private:10001"))
            await svc.advance_cursor_only(
                "nb-transcript:g1", logical_scope="qqtpc:private:10001", last_row_id=420,
            )
            self.assertEqual(svc.get_cursor_row_id("nb-transcript:g1"), 420)
            self.assertEqual(svc.get_scope_cursor_row_id("qqtpc:private:10001"), 420)
            self.assertIsNone(svc.get_cursor_row_id("nb-transcript:g2"))
            await svc.advance_cursor_only(
                "nb-transcript:g2", logical_scope="qqtpc:private:10001", last_row_id=505,
            )
            self.assertEqual(svc.get_scope_cursor_row_id("qqtpc:private:10001"), 505)

    async def test_agy_usage_drop_auto_compaction_perception_and_immediate_flush(self) -> None:
        from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio.client import (
            AgySession,
            AgyStdioClient,
            AgyTurn,
        )

        client = AgyStdioClient(workspace="/tmp")
        sid = "sid-auto-compact"
        session = AgySession(state="idle")
        client.sessions[sid] = session
        client._live[sid] = sid
        client._sid_of_live[sid] = sid

        def send_usage(used):
            client._on_notification({
                "method": "session/update",
                "params": {"sessionId": sid, "update": {"sessionUpdate": "usage_update", "used": used, "size": 1048576}},
            })

        # 1. 初始化 0 帧与小会话波动均不误报。
        send_usage(0)
        send_usage(12_000)
        send_usage(4_000)
        self.assertFalse(client.consume_auto_compacted(sid))

        # 2. 上涨到 510k 后，正常 6% 工具输出淘汰不误报。
        send_usage(510_000)
        send_usage(480_000)
        self.assertFalse(client.consume_auto_compacted(sid))

        # 3. 真实上下文压缩断崖回落（510k -> 44k）：立即感知、消费即清零、peak_used 重置。
        send_usage(44_000)
        self.assertEqual(session.peak_used, 44_000)
        self.assertTrue(client.consume_auto_compacted(sid))
        self.assertFalse(client.consume_auto_compacted(sid))

        # 4. 手动／闲置控制轮（/compact）里的同幅度回落只重置峰值，不重复置位 auto_compacted。
        send_usage(400_000)
        ctrl_turn = AgyTurn(sid=sid, live=sid, seq=1, control=True)
        client._streaming_turn[sid] = ctrl_turn
        send_usage(38_000)
        self.assertEqual(session.peak_used, 38_000)
        self.assertFalse(client.consume_auto_compacted(sid))

        # 5. _schedule_memory_ingest 收到 auto_compacted=True 时跳过 300 条门槛，仅 3 条也立即派发抽取。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            messages = MessageStore(root / "messages.sqlite")
            self.addCleanup(messages.close)
            mem_store = MemoryStore(root / "facts.sqlite")
            self.addCleanup(mem_store.close)
            ledger = DeliveryLedger(root / "delivery.sqlite")
            self.addCleanup(ledger.close)
            ledger.register_intent(
                delivery_id="d-auto", idempotency_key="k-auto", scope_key="qqtpc:private:10001",
                session_key="nb-auto", delivery_generation=0, source_event_id=None, transport="standard",
            )
            ledger.publish_delivery(
                delivery_id="d-auto", plan=None, components=(), session_id=sid,
                prompt_id=None, admission_id=None, execution_generation=None,
            )
            for idx in range(3):
                last_mid = messages.append(_make_msg(f"压缩前短对话 {idx}", ts=1000 + idx))
            service = _StubMemoryService(mem_store)
            pending: list = []
            mcp_stub = SimpleNamespace(delivery_ledger=ledger, message_store=messages)
            result = SimpleNamespace(run_id="d-auto", acp_memory_sources=(), auto_compacted=True)
            with patch.object(turns, "plugin_config", SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, "_memory_service", return_value=service), \
                 patch.object(turns, "_mcp", mcp_stub), \
                 patch.object(turns, "spawn_bg_task", side_effect=lambda coro, **_: pending.append(coro)):
                turns._schedule_memory_ingest(
                    result=result, natural=True, scope="qqtpc:private:10001",
                    adapter_name="milky", is_private=True, user_id="10001", group_id=None,
                )
                self.assertEqual(len(pending), 1)
                await pending.pop()
            self.assertEqual(len(service.ingest_calls), 1)
            self.assertEqual(mem_store.get_cursor("nb-transcript:nb-auto").last_row_id, last_mid)
