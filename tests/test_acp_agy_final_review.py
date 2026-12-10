"""第二轮独立复审返修：7 项最小回归（F1–F7）。

每条用例都对应一个**真实可达链**，不是同名健康路径：

- F1／MAJOR-1：终态回执前缀不得在轮内首个工具帧处冻结；免权限弹窗也要有起点；
  `/clear` 之后退役轮不再接受工具回调。
- F2／MAJOR-2：同 sid `-32602` 重建必须重置水位／下界、吊销旧 MCP 凭据，且新代
  不带旧控制轮状态；半建会话失败只回收本次新会话。
- F2b／MAJOR-3：群聊 `/clear` 的 `cutoff_msg_id` 不得被新会话首轮抹掉。
- F3／MAJOR-4：`session/resume` 用同步 `on_result` 登记，同批 `available_commands_update`
  不丢。
- F5／MINOR-1：`is_control_tool_payload` 是全函数（非 dict 不崩），并认
  `rawOutput.ToolName`；`_auto_allowed_mcp` 要求 `call_mcp_tool` + 非空 server。
- F6／MINOR-2：`forget_session` 释放挂起 Future，零未检索异常。
- F7：`/clear` 在 `session/new` 在途时换代，旧代不留绑定／凭据／回调。
"""
import asyncio
import gc
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from tests.test_acp_agy_adapter import (  # noqa: F401  (bootstrap helpers)
    AgyAdapterCase, MCP, MCP_TOOLS, PEER, _Credential, client_frames, read_frames, wait_trace,
)

from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core import control_intent
from nonebot_plugin_harness_acp.core.acp import candidate as candidate_module
from nonebot_plugin_harness_acp.core.acp import host as host_module
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import client as client_module
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import AgyStdioClient
from nonebot_plugin_harness_acp.core.acp.candidate import (
    Candidate, CandidateInterrupted, CandidateRefusal,
)
from nonebot_plugin_harness_acp.core.acp.rpc import ACPError, ACPRequestError
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore

ROUTE = ('milky', True, '1', None)


class _HostHarness(AgyAdapterCase):
    """一个绑定真实 ``session_keys.db`` 的 manager + 生产宿主（各用例独立）。"""

    def setUp(self):
        super().setUp()
        self.manager_for()

    def configure(self, scenario=None, **options):
        if getattr(self, 'workspace', None) is None:
            return super().configure(scenario, **options)
        self.scenario = scenario or self.scenario
        return Config(agent_acp_backend='agy_stdio',
                      agent_acp_argv=[sys.executable, '-B', str(PEER), self.scenario, str(self.trace)],
                      agent_acp_cwd=str(self.workspace), agent_api_timeout=options.pop('timeout', 2),
                      **options)

    def manager_for(self):
        if getattr(self, 'manager', None) is not None:
            return self.manager
        if getattr(self, 'workspace', None) is None:
            self.configure(self.scenario)
        store = SessionKeyStore(Path(self.workspace) / 'session_keys.db')
        self.addCleanup(store.close)
        manager = SessionManager()
        manager.bind_store(store)
        for module in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(module, 'session_manager', manager))
        self.manager = manager
        return manager

    def host(self, scenario=None, **options):
        from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
        config = self.configure(scenario, **options)
        host = ProductionHost(config)
        self.addAsyncCleanup(host.close)
        return host

    def client(self, scenario=None, **options):
        """复用当前 workspace／trace 的直连客户端（不新建临时目录）。"""
        if getattr(self, 'workspace', None) is None:
            self.configure(scenario or self.scenario)
        client = AgyStdioClient(
            cli_path=sys.executable,
            cli_args=['-B', str(PEER), scenario or self.scenario, str(self.trace)],
            workspace=self.workspace,
            prompt_timeout=float(options.pop('prompt_timeout', 5)),
            rpc_timeout=2.0,
            sandbox_shell_dir=self.workspace / 'shell',
            agy_settings_file=self.workspace / 'settings.json',
            **options,
        )
        self.addAsyncCleanup(client.close)
        return client

    def scope(self, **overrides):
        return {'adapter': 'milky', 'is_private': True, 'user_id': '1', 'group_id': None,
                'bot_self_id': '9', 'expect_structured': True, 'delivery_generation': 0,
                'source_event_id': None} | overrides

    def ledger(self):
        tracker = DeliveryLedger(Path(self.trace).with_name('runs.sqlite'))
        self.addCleanup(tracker.close)
        return tracker

    def key(self) -> str:
        """本用例的 NB 会话键：必须来自同一个 manager，MCP 凭据才解析得到。"""
        return self.manager.get_session_key(*ROUTE)


class ControlReceiptBoundaryTests(_HostHarness):
    """F1／MAJOR-1：控制回执的前缀快照与事件入口。"""

    async def test_tool_before_text_does_not_freeze_control_prefix(self):
        """轮内先有普通工具、后有正文：控制只能绑到它真正跟在后面的那一段。"""
        host = self.host('control-after-tool', agent_mcp_enabled=True)
        result = await host.chat(
            tracker=self.ledger(), session_key=self.key(), content='记一下',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
        )
        self.assertFalse(result.parse_failed,
                         msg=getattr(result, 'parse_failed_reason', ''))
        decisions = result.terminal_decisions
        self.assertEqual([decision['body'] for decision in decisions], ['第一段', '第二段'])
        self.assertEqual(decisions[0]['reply_to'], '')
        self.assertEqual(decisions[1]['reply_to'], 'm:12345')

    async def test_control_without_permission_restores_receipt(self):
        """免权限弹窗（`tool_call` → `tool_call_update(completed)`）仍需恢复回执。"""
        host = self.host('control-no-permission', agent_mcp_enabled=True)
        result = await host.chat(
            tracker=self.ledger(), session_key=self.key(), content='记一下',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
        )
        self.assertFalse(result.parse_failed,
                         msg=getattr(result, 'parse_failed_reason', ''))
        self.assertEqual([decision['body'] for decision in result.terminal_decisions],
                         ['准备登记', '已完成'])
        self.assertEqual(result.terminal_decisions[0]['reply_to'], '')
        self.assertEqual(result.terminal_decisions[1]['reply_to'], 'm:12345')
        # 起点帧真的被送进宿主（否则 completed 只能配到空起点）。
        starts = [frame for direction, frame in read_frames(self.trace)
                  if direction == 'agent' and frame.get('method') == 'session/update'
                  and frame['params']['update'].get('sessionUpdate') in ('tool_call', 'tool_call_update')
                  and frame['params']['update'].get('status') == 'in_progress']
        self.assertTrue(starts)

    async def test_control_tool_name_from_raw_output(self):
        """起点只在 `rawOutput.ToolName` 里给工具名：仍要恰好登记一次控制。"""
        host = self.host('control-rawoutput', agent_mcp_enabled=True)
        result = await host.chat(
            tracker=self.ledger(), session_key=self.key(), content='记一下',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
        )
        self.assertFalse(result.parse_failed,
                         msg=getattr(result, 'parse_failed_reason', ''))
        bound = [decision for decision in result.terminal_decisions if decision['reply_to']]
        self.assertEqual(len(bound), 1)
        self.assertEqual(bound[0]['reply_to'], 'm:12345')
        self.assertEqual(bound[0]['body'], '已完成')

    async def test_retired_or_credentialless_turn_ignores_tool_updates(self):
        """终态 RPC 路径：退役／已收尾／无活凭据的轮不得回调 ``on_tool``。"""
        calls: list[str] = []
        self.configure('minimal')
        candidate = Candidate('', str(self.workspace), 2, '')
        self.addAsyncCleanup(candidate.close)
        turn = candidate_module._Turn(None, None, on_tool=lambda *args: calls.append('x'))
        turn.terminal_rpc = True
        candidate._turns['s1'] = turn
        event = {'sessionUpdate': 'tool_call_update', 'toolCallId': 't1', 'status': 'completed'}

        turn.retired = True
        candidate._update('s1', event)
        self.assertEqual(calls, [])
        turn.retired = False
        turn.done.set()
        candidate._update('s1', event)
        self.assertEqual(calls, [])
        # 活的轮但凭据不在：同样必须在回调之前挡住（旧代残留凭据不算数）。
        turn.done.clear()
        candidate._update('s1', event)
        self.assertEqual(calls, [])
        # 正对照：活轮 + 活凭据 + 适配器仍持有该会话 → 恰好一次回调。
        client = self.client('minimal')
        sid = await self.new(client)
        credential = _Credential(session_id=sid, token='tok-live')
        candidate._client = client
        candidate._turns[sid] = turn
        candidate._mcp_credentials[sid] = credential
        with patch.object(candidate_module, 'session_manager') as manager:
            manager.resolve_acp_mcp.return_value = credential
            candidate._update(sid, {'sessionUpdate': 'tool_call_update', 'toolCallId': 't1',
                                    'status': 'completed'})
        self.assertEqual(calls, ['x'])

    async def test_tool_frames_after_close_never_reach_host(self):
        """`/clear` 已关闭会话后，迟到的工具终态不得触发新 turn 的回调。"""
        host = self.host('tool-then-close', agent_mcp_enabled=True)
        seen: list[dict] = []
        original = host_module._accept_control_receipt

        def spy(request, decisions, receipt):
            seen.append({'receipt': receipt, 'decisions': decisions})
            return original(request, decisions, receipt)

        with patch.object(host_module, '_accept_control_receipt', side_effect=spy):
            task = asyncio.create_task(host.chat(
                tracker=self.ledger(), session_key=self.key(), content='记一下',
                prompt_blocks=[{'type': 'text', 'text': 'policy'}],
                scope=self.scope(), approval_callback=None, activity_callback=None,
            ))
            await wait_trace(self.trace, lambda rows: any(
                direction == 'agent' and frame.get('method') == 'session/update'
                and frame['params']['update'].get('sessionUpdate') == 'tool_call'
                for direction, frame in rows))
            await host.candidate.clear_session(self.key(), cancel=False)
            result = (await asyncio.gather(task, return_exceptions=True))[0]
        self.assertTrue(isinstance(result, host_module.ChatResult) or isinstance(result, Exception))
        self.assertEqual(seen, [])  # 关闭后的 completed 帧没有配到起点，也没有第二次登记
        self.assertEqual(host.candidate._turns, {})
        self.assertEqual(host.candidate._mcp_credentials, {})


class RebuildBoundaryTests(_HostHarness):
    """F2／F3：`-32602` 重建、半建会话失败与 `/clear` 截断锚点。"""

    async def test_32602_rebuild_resets_bounds_and_retires_old_credential(self):
        manager = self.manager_for()
        key = manager.get_session_key(*ROUTE)
        manager.advance_push_watermark('milky', '1', None, 88, key, is_private=True)
        self.assertTrue(manager.advance_context_floor_to_watermark(
            'milky', True, '1', None, session_key=key))
        host = self.host('resume-lost')
        first = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k', issue_mcp=lambda: first)
        old = host.candidate._session_ids[key]
        self.assertIs(manager.resolve_acp_mcp(first.token), first)
        second = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        self.assertIsNot(first, second)
        await host.candidate.chat(session_key=key, content='再来', system_prompt='policy2',
                                  idempotency_key='k2', issue_mcp=lambda: second)
        new = host.candidate._session_ids[key]
        wire = host.candidate._client
        self.assertNotEqual(new, old)
        self.assertEqual(manager.get_acp_binding(key)[0], new)
        # 旧上游会话已不存在：旧凭据与旧活表项都必须立刻失效。
        self.assertIsNone(manager.resolve_acp_mcp(first.token))
        self.assertNotIn(old, host.candidate._mcp_credentials)
        self.assertNotIn(old, wire._live)
        self.assertNotIn(old, wire._hashes)
        self.assertNotIn(old, wire._mcp_tokens)
        # 新空白会话不得沿用旧水位／下界。
        self.assertIsNone(manager.get_push_watermark('milky', '1', None, is_private=True))
        self.assertIsNone(manager.get_context_floor('milky', '1', None, is_private=True))

    async def test_migrate_sid_starts_new_generation_without_control_state(self):
        """同 sid 重建：旧 live 别名清除，控制轮标志不搬进新代。"""
        client = self.client('minimal')
        sid = await self.new(client)
        client._control_turns[sid] = True
        client._migrate_sid(sid, 's-rebuilt')
        self.assertNotIn(sid, client._live)
        self.assertEqual(client._live.get('s-rebuilt'), 's-rebuilt')
        self.assertFalse(client.control_turn('s-rebuilt'))
        self.assertNotIn(sid, client._control_turns)
        self.assertNotIn(sid, client._sid_of_live)

    async def test_failed_rebuild_keeps_old_session_and_retires_dead_token(self):
        """半建会话 set_model 失败：只回收新会话，旧会话与旧轮终态路径保留。"""
        manager = self.manager_for()
        key = manager.get_session_key(*ROUTE)
        host = self.host('resume-lost-model-empty', agent_acp_model='gemini-4-neon')
        first = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k', issue_mcp=lambda: first)
        old = host.candidate._session_ids[key]
        wire = host.candidate._client
        with self.assertRaises(ACPError):
            await host.candidate.chat(session_key=key, content='再来', system_prompt='policy2',
                                      idempotency_key='k2',
                                      issue_mcp=lambda: manager.issue_acp_mcp(key, ROUTE, 0, '9'))
        # 旧会话仍是映射目标（下一次可以重试），但它的上游已确定消失 → 凭据失效。
        self.assertEqual(host.candidate._session_ids[key], old)
        self.assertEqual(manager.get_acp_binding(key)[0], old)
        self.assertIn(old, wire.sessions)
        self.assertEqual([sid for sid in wire.sessions if sid != old], [])
        self.assertIsNone(manager.resolve_acp_mcp(first.token))
        self.assertNotIn(old, wire._mcp_tokens)
        # 半建会话留下的轮／审批一样不能残留。
        self.assertEqual(host.candidate._turns, {})
        self.assertEqual(host.candidate._permissions, {})

    async def test_clear_cutoff_anchor_survives_first_turn(self):
        """群聊 `/clear` 的 cutoff 是新代首轮的推送边界，不得被新会话首轮抹掉。"""
        manager = self.manager_for()
        old_key = manager.get_session_key(*ROUTE)
        manager.advance_push_watermark('milky', '1', None, 40, old_key, is_private=True)
        manager.clear_session(*ROUTE, cutoff_msg_id=500)
        key = manager.get_session_key(*ROUTE)
        self.assertEqual(manager.get_push_watermark('milky', '1', None, is_private=True), 500)
        self.assertEqual(manager.get_context_floor('milky', '1', None, is_private=True), 500)
        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        self.assertEqual(manager.get_push_watermark('milky', '1', None, is_private=True), 500)
        self.assertEqual(manager.get_context_floor('milky', '1', None, is_private=True), 500)
        # 首轮失败也不得抹掉：否则下一轮会把 /clear 之前的群聊历史倒灌进新会话。
        manager.clear_session(*ROUTE, cutoff_msg_id=700)
        failing_key = manager.get_session_key(*ROUTE)
        failing = self.host('timeout', timeout=1)
        with self.assertRaises(ACPError):
            await failing.candidate.chat(session_key=failing_key, content='hi',
                                         system_prompt='policy', idempotency_key='k2')
        self.assertEqual(manager.get_push_watermark('milky', '1', None, is_private=True), 700)
        self.assertEqual(manager.get_context_floor('milky', '1', None, is_private=True), 700)

    async def test_new_blank_session_still_resets_pushed_bounds(self):
        """F4：没有 `/clear` 锚点的空白新会话仍按旧行为重置已推送水位。"""
        manager = self.manager_for()
        key = manager.get_session_key(*ROUTE)
        manager.advance_push_watermark('milky', '1', None, 99, key, is_private=True)
        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        self.assertIsNone(manager.get_push_watermark('milky', '1', None, is_private=True))
        self.assertIsNone(manager.get_context_floor('milky', '1', None, is_private=True))


class ResumeSetupTests(_HostHarness):
    """F3／MAJOR-4：`session/resume` 的同步登记点。"""

    async def test_resume_registers_commands_sent_in_same_batch(self):
        self.configure('minimal')
        first = self.client('minimal')
        sid = await self.new(first)
        await first.close()
        second = self.client('resume-batch')
        resumed = await second.resume_session(sid, str(self.workspace))
        self.assertEqual(resumed, sid)
        names = {item.get('name') for item in second.sessions[sid].available_commands
                 if isinstance(item, dict)}
        self.assertIn('compact', names)
        # 同批命令真的可用：控制命令识别得到它。
        self.assertEqual(second._control_command(sid, [{'type': 'text', 'text': '/compact'}]),
                         'compact')


class ControlPayloadTests(unittest.TestCase):
    """F5／MINOR-1：控制工具识别是全函数，且不放大来源放行。"""

    def test_is_control_tool_payload_is_total(self):
        for payload in (None, 'submit_control', 7, [], {'rawInput': None}):
            self.assertFalse(control_intent.is_control_tool_payload(payload))
        self.assertTrue(control_intent.is_control_tool_payload(
            {'rawInput': {'ServerName': 'nonebot', 'ToolName': 'submit_control'}}))
        self.assertTrue(control_intent.is_control_tool_payload(
            {'rawOutput': json.dumps({'ToolName': 'submit_control'})}))
        self.assertTrue(control_intent.is_control_tool_payload(
            {'rawOutput': {'ServerName': 'nonebot', 'ToolName': 'submit_control'}}))
        self.assertFalse(control_intent.is_control_tool_payload(
            {'rawInput': {'ServerName': 'nonebot', 'ToolName': 'get_recent_messages'}}))
        self.assertFalse(control_intent.is_control_tool_payload(
            {'name': 'run_command', 'rawOutput': '{"ToolName": "run_command"}'}))
        self.assertTrue(control_intent.is_control_tool_payload({'name': 'mcp__nonebot__submit_control'}))

    def test_auto_allow_requires_exact_gateway_tool_and_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = AgyStdioClient(
                cli_path=sys.executable, cli_args=['-B', str(PEER), 'minimal', str(Path(tmp) / 'tr')],
                workspace=Path(tmp), prompt_timeout=2, rpc_timeout=2.0,
                sandbox_shell_dir=Path(tmp) / 'shell',
                mcp_server={'type': 'http', 'name': 'nonebot', 'url': 'http://127.0.0.1:1/mcp'},
                mcp_tools=MCP_TOOLS,
            )
            credential = _Credential(session_id='s1', token='tok')
            client._mcp_tokens['s1'] = 'tok'
            with patch.object(client_module, 'session_manager') as manager:
                manager.resolve_acp_mcp.return_value = credential
                origin = {'rawInput': {'ServerName': 'nonebot', 'ToolName': 'get_recent_messages'}}
                self.assertTrue(client._auto_allowed_mcp({'name': 'call_mcp_tool', **origin}, 's1'))
                # 同名 rawInput 但入口不是 call_mcp_tool：不得放行。
                self.assertFalse(client._auto_allowed_mcp({'name': 'run_command', **origin}, 's1'))
                # 空 server 名不得与空串「相等」而放行。
                self.assertFalse(client._auto_allowed_mcp(
                    {'name': 'call_mcp_tool', 'rawInput': {'ServerName': '', 'ToolName': 'submit_control'}},
                    's1'))
                # 对不上 server 的第三方工具照旧拒绝。
                self.assertFalse(client._auto_allowed_mcp(
                    {'name': 'call_mcp_tool',
                     'rawInput': {'ServerName': 'github', 'ToolName': 'get_recent_messages'}}, 's1'))


class CleanupFutureTests(_HostHarness):
    """F6／MINOR-2：`forget_session` 释放挂起 Future。"""

    async def test_forget_session_releases_pending_future(self):
        notices: list[dict] = []
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: notices.append(ctx))
        self.addCleanup(loop.set_exception_handler, previous)
        client = self.client('timeout', prompt_timeout=60)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        pending = list(client._pending)
        self.assertTrue(pending)
        client.forget_session(sid)
        for request_id in pending:
            self.assertNotIn(request_id, client._pending)
        await client.close()
        await asyncio.gather(task, return_exceptions=True)
        gc.collect()
        await asyncio.sleep(0)
        self.assertFalse([ctx for ctx in notices if 'never retrieved' in str(ctx.get('message', ''))])


class ClearHandoffTests(_HostHarness):
    """F7：首轮 `session/new` 在途时 `/clear` 换代。"""

    async def test_clear_during_first_new_session_leaves_no_binding(self):
        manager = self.manager_for()
        key = manager.get_session_key(*ROUTE)
        host = self.host('slow-new')
        credential = manager.issue_acp_mcp(key, ROUTE, 0, '9')
        task = asyncio.create_task(host.candidate.chat(
            session_key=key, content='hi', system_prompt='policy', idempotency_key='k',
            issue_mcp=lambda: credential))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/new'
            for direction, frame in rows))
        await host.candidate.clear_session(key, cancel=False)
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]
        self.assertIsInstance(outcome, CandidateInterrupted)
        self.assertIsNone(manager.get_acp_binding(key))
        self.assertEqual(host.candidate._mcp_credentials, {})
        self.assertNotIn(key, host.candidate._session_ids)
        self.assertEqual(host.candidate._turns, {})
        self.assertIsNone(manager.resolve_acp_mcp(credential.token))
        # 下一代首轮仍然正常：同一 session_key 重新建会话。
        raw, _ = await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                           idempotency_key='k2')
        self.assertIn('你好', raw)
        self.assertIsNotNone(manager.get_acp_binding(key))
        self.assertEqual(len(self.frames('session/new')), 2)


class CrashRecoveryTests(_HostHarness):
    """F7：真实子进程 SIGKILL 后重开——持久绑定恢复、零重复 prompt。"""

    async def test_restart_after_persisted_binding_uses_resume_without_replay(self):
        manager = self.manager_for()
        key = manager.get_session_key(*ROUTE)
        first = self.host('minimal')
        await first.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                   idempotency_key='k')
        sid = first.candidate._session_ids[key]
        binding = manager.get_acp_binding(key)
        self.assertEqual(binding[0], sid)
        # 模拟进程被杀：不调用任何优雅关闭，直接丢掉 host 与 manager 的内存态。
        await first.close()
        reopened_store = SessionKeyStore(Path(self.workspace) / 'session_keys.db')
        self.addCleanup(reopened_store.close)
        restarted = SessionManager()
        restarted.bind_store(reopened_store)
        for module in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(module, 'session_manager', restarted))
        second = self.host('minimal')
        self.assertEqual(restarted.get_acp_binding(key)[0], sid)
        raw, _ = await second.candidate.chat(session_key=key, content='继续',
                                             system_prompt='policy', idempotency_key='k2')
        self.assertIn('你好', raw)
        self.assertEqual(len(self.frames('session/new')), 1)
        resume, = self.frames('session/resume')
        self.assertEqual(resume['params']['sessionId'], sid)
        prompts = self.frames('session/prompt')
        self.assertEqual([frame['params']['prompt'][0]['text'] for frame in prompts], ['hi', '继续'])


if __name__ == '__main__':
    unittest.main()