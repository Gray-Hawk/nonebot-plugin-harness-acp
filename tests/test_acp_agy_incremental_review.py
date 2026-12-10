"""增量独立复审返修（t_d8caef01）：1 MAJOR + 3 MINOR 的最小回归。

每条用例都对应**真实可达链**，不是同名健康路径：

- MAJOR-1：群聊 `/clear` 的截断锚点必须跨重启存活（否则重启后首轮把已落库的
  `push_watermark`／`context_floor` 抹零，第二轮倒灌清场前群史）；边界重置不得抹掉
  新会话与 T1 自动清场刚种下的种子 `context_floor`；`-32602` 死亡重建仍要清干净。
- MINOR-1：`session/new` 在途 + `/clear`，对端未广告 `session/close`（`ACPError`）时
  `clear_session` 不得报成功。
- MINOR-2：跨重启 `known=False` 的 `-32602` 重建不得残留旧 sid 哈希；控制识别只在
  `call_mcp_tool`／空工具名时读 `ToolName`，`name=read_file` 不因 `rawOutput` 碰巧
  含 `submit_control` 而误判。
"""
import asyncio
import json
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from tests.test_acp_agy_adapter import AgyAdapterCase, wait_trace  # noqa: F401
from tests.test_acp_agy_final_review import ROUTE, _HostHarness

from nonebot_plugin_harness_acp.core import control_intent
from nonebot_plugin_harness_acp.core.acp import candidate as candidate_module
from nonebot_plugin_harness_acp.core.acp import host as host_module
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import client as client_module
from nonebot_plugin_harness_acp.core.acp.candidate import CandidateInterrupted
from nonebot_plugin_harness_acp.core.acp.rpc import ACPError
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage, MessageOrigin
from nonebot_plugin_harness_acp.core.prompt_builder import split_unpushed_messages
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore

ADAPTER, PRIVATE, USER, GROUP = ROUTE


def _rows(*ids):
    rows = []
    for msg_id in ids:
        row = BufferedMessage(ts=1_000 + msg_id, adapter='milky', group_id=GROUP,
                              user_id='42', nickname='human', content=f'text{msg_id}',
                              origin=MessageOrigin.human())
        row.id = msg_id
        rows.append(row)
    return rows


class _RestartableHarness(_HostHarness):
    """在 `_HostHarness` 之上提供“真关库 + 全新 SessionManager 重开”。"""

    def setUp(self):
        super().setUp()
        self.db_path = Path(self.workspace) / 'session_keys.db'

    def restart(self) -> SessionManager:
        """模拟 NB 在 `/clear` 与首条消息之间重启：关库，新 manager 从同一库读回。"""
        store = self.manager._store
        assert store is not None
        store.close()
        store = SessionKeyStore(self.db_path)
        self.addCleanup(store.close)
        manager = SessionManager()
        manager.bind_store(store)
        for module in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(module, 'session_manager', manager))
        self.manager = manager
        return manager


class ClearCutoffPersistenceTests(_RestartableHarness):
    """MAJOR-1：`/clear` 截断锚点跨重启存活，且不误伤种子下界。"""

    async def test_clear_cutoff_survives_restart_and_first_turn(self):
        """群聊 clear(500) → 重启 → 首轮成功：watermark/floor 仍 500，只取 >500。"""
        manager = self.manager_for()
        internal = manager._get_internal_id(ADAPTER, PRIVATE, USER, GROUP)
        old_key = manager.get_session_key(*ROUTE)
        manager.advance_push_watermark(ADAPTER, USER, GROUP, 480, old_key, is_private=PRIVATE)
        manager.clear_session(*ROUTE, cutoff_msg_id=500)
        key = manager.get_session_key(*ROUTE)

        restarted = self.restart()
        # 锚点本身必须从库里恢复（不是“水位==下界”的猜测）。
        self.assertEqual(restarted._clear_cutoffs.get(internal), (key, 500))
        self.assertEqual(restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE), 500)
        self.assertEqual(restarted.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 500)

        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')

        self.assertEqual(restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE), 500)
        self.assertEqual(restarted.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 500)
        # 首轮没有把清场前群史当新消息：第二轮的增量窗口只有 >500。
        history = _rows(498, 499, 500, 501)
        fresh, next_watermark = split_unpushed_messages(
            history, restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertEqual([row.id for row in fresh], [501])
        self.assertEqual(next_watermark, 501)
        self.assertEqual(len(self.frames('session/prompt')), 1)

    async def test_clear_cutoff_survives_restart_when_first_turn_fails(self):
        """同样的跨重启场景，首轮超时也不能把锚点与边界抹掉。"""
        manager = self.manager_for()
        internal = manager._get_internal_id(ADAPTER, PRIVATE, USER, GROUP)
        manager.get_session_key(*ROUTE)
        manager.clear_session(*ROUTE, cutoff_msg_id=700)
        key = manager.get_session_key(*ROUTE)

        restarted = self.restart()
        self.assertEqual(restarted._clear_cutoffs.get(internal), (key, 700))
        host = self.host('timeout', timeout=1)
        with self.assertRaises(ACPError):
            await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                      idempotency_key='k')

        self.assertEqual(restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE), 700)
        self.assertEqual(restarted.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 700)
        fresh, _ = split_unpushed_messages(
            _rows(698, 699, 700, 701),
            restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertEqual([row.id for row in fresh], [701])

    async def test_dead_rebuild_clears_floor_even_without_watermark(self):
        """`-32602` 死亡重建：无旧水位但有旧 floor=88 时仍清空（上一轮 F4 目标）。"""
        manager = self.manager_for()
        manager.bind_context_floor_source(lambda internal_id: 88)
        key = manager.get_session_key(*ROUTE)
        self.assertIsNone(manager.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertEqual(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 88)

        self.assertTrue(manager.reset_context_bounds_for_key(key, preserve_clear_cutoff=False))
        self.assertIsNone(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE))

    async def test_new_session_seed_floor_survives_first_turn(self):
        """全新会话的种子下界不是“已推过历史的水位”，首轮不得抹掉。"""
        manager = self.manager_for()
        manager.bind_context_floor_source(lambda internal_id: 300)
        key = manager.get_session_key(*ROUTE)
        self.assertEqual(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 300)

        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        self.assertEqual(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 300)
        self.assertIsNone(manager.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))

    async def test_idle_clear_seed_floor_survives_first_turn(self):
        """T1 自动清场（`clear_internal`）种下的下界同样在首轮后保留。"""
        manager = self.manager_for()
        manager.bind_context_floor_source(lambda internal_id: 300)
        internal = manager._get_internal_id(ADAPTER, PRIVATE, USER, GROUP)
        manager.get_session_key(*ROUTE)
        manager.clear_internal(internal)
        key = manager.get_session_key(*ROUTE)
        self.assertEqual(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 300)

        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        self.assertEqual(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE), 300)

    async def test_advance_clears_cutoff_flag(self):
        """普通推进之后水位就是历史水位：重启不得再把它当 `/clear` 锚点。"""
        manager = self.manager_for()
        internal = manager._get_internal_id(ADAPTER, PRIVATE, USER, GROUP)
        manager.get_session_key(*ROUTE)
        manager.clear_session(*ROUTE, cutoff_msg_id=500)
        key = manager.get_session_key(*ROUTE)
        manager.advance_push_watermark(ADAPTER, USER, GROUP, 505, key, is_private=PRIVATE)

        restarted = self.restart()
        self.assertEqual(restarted._clear_cutoffs, {})
        self.assertEqual(restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE), 505)
        self.assertTrue(restarted.reset_context_bounds_for_key(key))
        self.assertIsNone(restarted.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertIsNone(restarted.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertNotIn(internal, restarted._clear_cutoffs)

    async def test_legacy_database_row_loads_as_non_cutoff(self):
        """老库（没有 cutoff 列）迁移默认 false：旧水位不能变成跨重启隔离锚点。"""
        legacy = Path(self.workspace) / 'legacy.db'
        conn = sqlite3.connect(legacy)
        conn.execute(
            'CREATE TABLE session_keys (internal_id TEXT PRIMARY KEY, session_key TEXT NOT NULL,'
            ' generation INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL,'
            ' last_activity REAL NOT NULL DEFAULT 0, idle_armed INTEGER NOT NULL DEFAULT 0,'
            ' keepalive_last REAL NOT NULL DEFAULT 0, push_watermark_key TEXT,'
            ' push_watermark INTEGER, context_floor_key TEXT, context_floor_msg_id INTEGER)')
        conn.execute(
            'INSERT INTO session_keys (internal_id, session_key, generation, updated_at,'
            ' push_watermark_key, push_watermark, context_floor_key, context_floor_msg_id)'
            ' VALUES (?, ?, 1, 0.0, ?, 77, ?, 70)',
            ('qqtpc+private+1', 'qqtpc+private+1-g1', 'qqtpc+private+1-g1',
             'qqtpc+private+1-g1'))
        conn.commit()
        conn.close()

        store = SessionKeyStore(legacy)
        self.addCleanup(store.close)
        manager = SessionManager()
        manager.bind_store(store)
        self.assertEqual(manager.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE), 77)
        self.assertEqual(manager._clear_cutoffs, {})
        self.assertTrue(manager.reset_context_bounds_for_key('qqtpc+private+1-g1'))
        self.assertIsNone(manager.get_push_watermark(ADAPTER, USER, GROUP, is_private=PRIVATE))
        self.assertIsNone(manager.get_context_floor(ADAPTER, USER, GROUP, is_private=PRIVATE))


class ClearDetachConfirmationTests(_HostHarness):
    """MINOR-1：建会话在途 + 对端不支持关闭，`/clear` 不得报“已确认”。"""

    async def test_unadvertised_close_reports_unconfirmed(self):
        manager = self.manager_for()
        key = self.key()
        host = self.host('slow-new-no-close')
        credential = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        task = asyncio.create_task(host.candidate.chat(
            session_key=key, content='hi', system_prompt='policy', idempotency_key='k',
            issue_mcp=lambda: credential))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/new'
            for direction, frame in rows))

        confirmed = await host.candidate.clear_session(key, cancel=False)
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]

        self.assertFalse(confirmed)
        self.assertIsInstance(outcome, CandidateInterrupted)
        self.assertNotIn(key, host.candidate._session_ids)
        self.assertIsNone(manager.get_acp_binding(key))
        self.assertIsNone(manager.resolve_acp_mcp(credential.token))
        self.assertEqual(host.candidate._mcp_credentials, {})
        self.assertEqual(host.candidate._turns, {})

    async def test_advertised_close_still_reports_confirmed(self):
        """正常路径不变：对端广告 `session/close` 时仍返回已确认。"""
        manager = self.manager_for()
        key = self.key()
        host = self.host('slow-new')
        credential = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        task = asyncio.create_task(host.candidate.chat(
            session_key=key, content='hi', system_prompt='policy', idempotency_key='k',
            issue_mcp=lambda: credential))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/new'
            for direction, frame in rows))

        confirmed = await host.candidate.clear_session(key, cancel=False)
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]

        self.assertTrue(confirmed)
        self.assertIsInstance(outcome, CandidateInterrupted)
        self.assertEqual(len(self.frames('session/close')), 1)


class StaleHashAndControlPayloadTests(_HostHarness):
    """MINOR-2：跨重启 `-32602` 旧哈希清理与控制识别窄边界。"""

    async def test_cross_restart_rebuild_drops_stale_hash(self):
        self.configure('minimal')
        first = self.client('minimal')
        sid = await self.new(first)
        await first.close()
        second = self.client('resume-lost')
        # 跨重启恢复时 Candidate 会把持久化哈希装回旧 sid。
        second.remember_system_digest(sid, 'persisted-hash')

        rebuilt = await second.resume_session(sid, str(self.workspace), system_prompt='policy')

        self.assertNotEqual(rebuilt, sid)
        self.assertNotIn(sid, second._hashes)
        self.assertIn(rebuilt, second._hashes)
        self.assertEqual(second.system_prompt_digest(rebuilt),
                         second._hashes[rebuilt])
        self.assertTrue(second.system_prompt_digest(rebuilt))


class ControlPayloadBoundaryTests(unittest.TestCase):
    """MINOR-2：`is_control_tool_payload` 只对 MCP 入口读 ToolName。"""

    def test_raw_input_json_string_is_recognized(self):
        self.assertTrue(control_intent.is_control_tool_payload({
            'name': 'call_mcp_tool',
            'rawInput': json.dumps({'ServerName': 'nonebot', 'ToolName': 'submit_control'}),
        }))
        self.assertTrue(control_intent.is_control_tool_payload({
            'rawInput': json.dumps({'ServerName': 'nonebot', 'ToolName': 'submit_control'}),
        }))

    def test_builtin_tool_name_never_matches_incidental_output(self):
        self.assertFalse(control_intent.is_control_tool_payload({
            'name': 'read_file',
            'rawInput': {'Path': '/tmp/x'},
            'rawOutput': json.dumps({'ToolName': 'submit_control'}),
        }))
        self.assertFalse(control_intent.is_control_tool_payload({
            'name': 'read_file',
            'rawOutput': {'ServerName': 'nonebot', 'ToolName': 'submit_control'},
        }))

    def test_real_frame_shapes_still_match(self):
        """真机 1.5.27 原帧形态（`call_mcp_tool` + rawInput/rawOutput）不得回归。"""
        raw_input = {'Arguments': {'reply_to': 'm:12345'}, 'ServerName': 'nonebot',
                     'ToolName': 'submit_control'}
        self.assertTrue(control_intent.is_control_tool_payload(
            {'name': 'call_mcp_tool', 'rawInput': raw_input}))
        self.assertTrue(control_intent.is_control_tool_payload({
            'name': 'call_mcp_tool', 'rawInput': raw_input,
            'rawOutput': json.dumps({'ok': True, 'registered': True, 'fields': ['reply_to']}),
        }))
        # 真机 read_file 回执里出现 submit_control 的文本（工具清单）不算控制工具。
        self.assertFalse(control_intent.is_control_tool_payload({
            'name': 'read_file',
            'rawInput': {'Path': '/tmp/submit_control.json'},
            'rawOutput': 'Showing lines 1-1 of 1\n1: {"name":"submit_control","description":"…"}',
        }))