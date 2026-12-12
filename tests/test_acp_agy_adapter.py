"""AGY 独立适配器：经 Candidate(connect=...) 接入的定向回归。

覆盖独立审查返修的 6 组、14 项：会话持久化／重连（BLOCKER-1）、宿主控制回执
（BLOCKER-2，真机帧形态）、不确定态跨重连（BLOCKER-3）、子进程环境与 MCP 放行
收紧（BLOCKER-4）、同步建会话防丢动态命令（BLOCKER-5）、记忆抽取与手动压缩
（MAJOR-1/6）、正文协议与终态（MAJOR-2/3）、resume 清理（MAJOR-4）、steer 校验
（MAJOR-5）、配置边界（MINOR-1）、并发清理（MINOR-2）、空壳测试补真（MINOR-3）。

真实 AGY 1.5.27 帧形态来源：
``EVIDENCE/agy-mcp-control-probe/frames.json``（MCP 调用 = ``call_mcp_tool`` +
``rawInput`` 三元组 + ``rawOutput`` 回执）与
``old-agy-steer-trace-2w1dc9ma/trace.json``（steer 无 `user_message_chunk`）。
"""
import ast
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.config import Config, acp_backend, section_reply_enabled
from nonebot_plugin_harness_acp.core import config_templates
from nonebot_plugin_harness_acp.core.acp import candidate as candidate_module
from nonebot_plugin_harness_acp.core.acp import host as host_module
from nonebot_plugin_harness_acp.core.acp import internal_task
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import client as client_module
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import sandbox
from nonebot_plugin_harness_acp.core.acp.candidate import (
    Candidate, CandidateFailed, CandidateInterrupted, CandidateRefusal,
)
from nonebot_plugin_harness_acp.core.acp.rpc import ACPError, ACPRequestError
from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import (
    CAP_MODEL_SELECT, CAP_NATIVE_COMPACT, CAP_STEER,
    CAP_SYSTEM_PROMPT_APPEND, AgySession, AgyStdioClient, AgyTurn,
)
from nonebot_plugin_harness_acp.core.reply_sections import (
    SectionStreamSplitter, TextUnitsError, split_text_units, take_closed_units,
)
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore

PEER = Path(__file__).parent / 'fixtures' / 'agy_v1_peer.py'
PNG = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8A'
       'AwMCAO+/l2QAAAAASUVORK5CYII=')
PNG2 = 'QUJD'  # 第二张图的字节（内容校验只认 base64 与 mime；顺序才是断言对象）
MCP = {'type': 'http', 'name': 'nonebot', 'url': 'http://127.0.0.1:8643/mcp'}
MCP_TOOLS = ['submit_control', 'get_recent_messages']


async def wait_commands(client, sid, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if client.sessions[sid].available_commands:
            return
        await asyncio.sleep(0.01)
    session = client.sessions.get(sid)
    raise AssertionError(
        f'available_commands_update not observed (sid={sid!r} sessions={list(client.sessions)!r} '
        f'commands={session.available_commands if session is not None else None!r} '
        f'live={client._live!r})')


def read_frames(trace):
    path = Path(trace)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def client_frames(trace, method=None):
    frames = [frame for direction, frame in read_frames(trace) if direction == 'client']
    return [frame for frame in frames if method is None or frame.get('method') == method]


async def wait_trace(trace, predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate(read_frames(trace)):
            return
        await asyncio.sleep(0.02)
    raise AssertionError('trace condition not observed')


class AgyAdapterCase(unittest.IsolatedAsyncioTestCase):
    scenario = 'minimal'

    def configure(self, scenario=None, **options):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = workspace
        self.trace = workspace / 'wire.ndjson'
        self.scenario = scenario or self.scenario
        extra_argv = list(options.pop('extra_argv', ()))
        return Config(agent_acp_backend='agy_stdio',
                      agent_acp_argv=[sys.executable, '-B', str(PEER), self.scenario, str(self.trace), *extra_argv],
                      agent_acp_cwd=str(workspace), agent_api_timeout=options.pop('timeout', 2), **options)

    def make_client(self, scenario=None, **options):
        self.configure(scenario, **options)
        client = AgyStdioClient(
            cli_path=sys.executable,
            cli_args=['-B', str(PEER), self.scenario, str(self.trace)],
            workspace=self.workspace,
            prompt_timeout=float(options.pop('prompt_timeout', 2)),
            rpc_timeout=2.0,
            sandbox_shell_dir=self.workspace / 'shell',
            agy_settings_file=self.workspace / 'settings.json',
            **options,
        )
        self.addAsyncCleanup(client.close)
        return client

    def frames(self, method=None):
        return client_frames(self.trace, method)

    async def new(self, client, system_prompt='', **kw):
        return await client.new_session(str(self.workspace), system_prompt=system_prompt, **kw)


class AdapterWireTests(AgyAdapterCase):
    async def test_capabilities_and_system_prompt_append(self):
        client = self.make_client('minimal')
        sid = await self.new(client, system_prompt='ADR policy')
        await wait_commands(client, sid)
        caps = client.extension.capabilities
        self.assertTrue({CAP_STEER, CAP_MODEL_SELECT,
                         CAP_NATIVE_COMPACT, CAP_SYSTEM_PROMPT_APPEND} <= caps)
        self.assertTrue(client.supports_resume and client.supports_close)
        self.assertTrue(client.supports_system_prompt)
        self.assertTrue(client.supports_images)
        setup, = [frame['params'] for frame in self.frames('session/new')]
        append = setup['_meta']['antigravity']['systemPrompt']['append']
        self.assertIn('ADR policy', append)
        self.assertIn('相对路径的读写都以此目录为准', append)
        self.assertNotIn('systemPrompt', setup)  # 标准字段不会发，AGY 只认官方扩展。
        self.assertEqual(setup['mcpServers'], [])
        self.assertEqual(client.advertised_models(sid)[0]['modelId'], 'gemini-4-neon')
        self.assertIn('compact', {item['name'] for item in client.sessions[sid].available_commands})

    async def test_two_turns_and_resume_same_session(self):
        client = self.make_client('minimal')
        sid = await self.new(client)
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}])
        self.assertEqual((stop, output), ('end_turn', ('§\n你好\n§\n', [])))
        self.assertEqual(await client.resume_session(sid, str(self.workspace), system_prompt=''), sid)
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': '再来'}])
        self.assertEqual(output[0], '§\n你好\n§\n')
        prompts = self.frames('session/prompt')
        self.assertEqual([frame['params']['sessionId'] for frame in prompts], [sid, sid])
        self.assertEqual(len(self.frames('session/new')), 1)
        self.assertEqual(len(self.frames('session/resume')), 1)

    async def test_system_prompt_reapplies_on_every_resume_when_non_empty(self):
        client = self.make_client('minimal')
        sid = await self.new(client, system_prompt='A')
        await client.resume_session(sid, str(self.workspace), system_prompt='A')
        resumes = self.frames('session/resume')
        self.assertIn('A', resumes[0]['params']['_meta']['antigravity']['systemPrompt']['append'])
        await client.resume_session(sid, str(self.workspace), system_prompt='B')
        resumes = self.frames('session/resume')
        self.assertIn('B', resumes[1]['params']['_meta']['antigravity']['systemPrompt']['append'])
        await client.resume_session(sid, str(self.workspace), system_prompt='B')
        resumes = self.frames('session/resume')
        self.assertIn('B', resumes[2]['params']['_meta']['antigravity']['systemPrompt']['append'])
        await client.resume_session(sid, str(self.workspace), system_prompt='')
        resumes = self.frames('session/resume')
        self.assertNotIn('_meta', resumes[3]['params'])

    async def test_stream_closed_units_and_terminal_fill(self):
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            kind = update.get('sessionUpdate')
            if kind in ('agent_message_chunk', 'agent_message'):
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('stream', on_update=on_update)
        sid = await self.new(client)
        stop, output = await client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'hi'}])
        splitter.finalize()
        self.assertEqual(stop, 'end_turn')
        # 增量只发已经闭合的单位；终态补发剩余 A3，且不重复 A1/A2。
        self.assertEqual([item['body'] for item in units], ['A1', 'A2', 'A3'])
        self.assertEqual(output, ('§\nA1\n§\n\n§\nA2\n§\n\n§\nA3\n§', []))

    async def test_cross_turn_same_text_is_two_deliveries(self):
        """MINOR-3：跨轮同文必须真的数到 2 次 on_unit，而不只是看帧数。"""
        units = []
        splitter = None

        def on_update(_sid, update):
            if splitter is not None and update.get('sessionUpdate') == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('same-text', on_update=on_update)
        sid = await self.new(client)
        for _ in range(2):
            splitter = SectionStreamSplitter(units.append)
            stop, _ = await client.prompt_to_completion(
                sid, [{'type': 'text', 'text': '说同一句'}])
            splitter.finalize()
            self.assertEqual(stop, 'end_turn')
        self.assertEqual([item['body'] for item in units], ['同一句', '同一句'])
        self.assertEqual(len(self.frames('session/prompt')), 2)

    async def test_unclosed_tail_is_not_delivered(self):
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            if update.get('sessionUpdate') == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('tail', on_update=on_update)
        sid = await self.new(client)
        stop, output = await client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'hi'}])
        splitter.finalize()
        self.assertEqual([item['body'] for item in units], ['A'])
        self.assertEqual(output[0], '§\nA\n§\n§\nB')

    async def test_steer_without_boundary_keeps_current_turn_and_fabricates_nothing(self):
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            if update.get('sessionUpdate') == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('steer-no-boundary', on_update=on_update)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'A'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await client.steer(sid, 'B'))
        stop, output = await task
        splitter.finalize()
        self.assertEqual(stop, 'end_turn')
        # 正文仍按当前流式轮归集：旧 RPC 结束后旧正文继续，不猜边界、不丢正文。
        self.assertIn('A3', output[0])
        self.assertIn('STEER_OK', output[0])
        self.assertEqual([item['body'] for item in units], ['A1', 'A2', 'A3', 'STEER_OK'])
        # 适配器自己不伪造 user_message_chunk / state_update。
        notifications = [frame for direction, frame in read_frames(self.trace)
                         if direction == 'agent' and 'method' in frame]
        kinds = [frame['params']['update'].get('sessionUpdate') for frame in notifications]
        self.assertNotIn('user_message_chunk', kinds)
        self.assertNotIn('state_update', kinds)

    async def test_steer_boundary_adopts_new_turn(self):
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            kind = update.get('sessionUpdate')
            if kind == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])
            elif kind == 'user_message_chunk':
                splitter.reset_segment()

        client = self.make_client('steer-boundary', on_update=on_update)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'A'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await client.steer(sid, 'B'))
        stop, output = await task
        splitter.finalize()
        self.assertEqual(stop, 'end_turn')
        self.assertEqual([item['body'] for item in units], ['A1', 'B1'])
        self.assertIn('B1', output[0])
        turns = client._turns.get(sid) or []
        self.assertEqual(turns, [])  # 收尾后不留第二份轮台账

    async def test_consecutive_steer_b_then_c(self):
        """MINOR-3：连续两条 steer（B 再 C）也必须各自接管、不丢不合并。"""
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            if update.get('sessionUpdate') == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('steer-no-boundary', on_update=on_update)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'A'}]))
        await wait_trace(self.trace, lambda rows: sum(
            1 for direction, frame in rows
            if direction == 'client' and frame.get('method') == 'session/prompt') >= 1)
        self.assertTrue(await client.steer(sid, 'B'))
        self.assertTrue(await client.steer(sid, 'C'))
        stop, _ = await task
        splitter.finalize()
        self.assertEqual(stop, 'end_turn')
        prompts = [frame['params']['prompt'][0]['text'] for frame in self.frames('session/prompt')]
        self.assertEqual(prompts, ['A', 'B', 'C'])
        self.assertEqual([item['body'] for item in units], ['A1', 'A2', 'A3', 'STEER_OK'])

    async def test_steer_refuses_control_turn(self):
        client = self.make_client('compact')
        sid = await self.new(client)
        client._latest_turn[sid] = AgyTurn(sid=sid, live=sid, seq=0, control=True)
        self.assertFalse(await client.steer(sid, 'B'))
        client._latest_turn.pop(sid, None)

    async def test_steer_submit_failure_restores_latest_turn(self):
        client = self.make_client('minimal')
        sid = await self.new(client)
        live = client._live[sid]
        first = client._new_turn(sid=sid, live=live, stream_here=True)
        client._reader_task = asyncio.create_task(asyncio.sleep(30))
        original = client._send

        async def broken(payload):
            if payload.get('method') == 'session/prompt':
                raise ACPError('write failed')
            return await original(payload)

        with patch.object(client, '_send', side_effect=broken):
            self.assertFalse(await client.steer(sid, 'B'))
        self.assertIs(client._latest_turn[sid], first)
        self.assertFalse(first.superseded)
        self.assertEqual(len(client._turns[sid]), 1)
        self.assertFalse(first.cancelled)

    async def test_steer_rejects_invalid_blocks_without_writing(self):
        """MAJOR-5：非法内容块零写帧（能力校验与 prompt 同一条）。"""
        client = self.make_client('steer-no-boundary')
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'A'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        before = len(self.frames('session/prompt'))
        self.assertFalse(await client.steer(sid, [{'type': 'bogus', 'text': 'x'}]))
        self.assertFalse(await client.steer(sid, [{'type': 'image', 'mimeType': 'image/png',
                                                   'data': 'not-base64!!'}]))
        self.assertEqual(len(self.frames('session/prompt')), before)
        self.assertTrue(await client.steer(sid, 'B'))
        await task

    async def test_permission_once_and_deny(self):
        for choice, expected in (('oa', '许可结案'), ('od', '已拒绝')):
            with self.subTest(choice=choice):
                seen = []

                async def approve(_sid, params, _choice=choice):
                    seen.append(params['subject']['toolCall']['title'])
                    return _choice

                client = self.make_client('permission-once', on_permission=approve)
                sid = await self.new(client)
                stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'run'}])
                self.assertEqual(stop, 'end_turn')
                self.assertIn(expected, output[0])
                self.assertEqual(seen, ['fixture operation'])
                answers = [frame for direction, frame in read_frames(self.trace)
                           if direction == 'client' and frame.get('id') == 'perm-1']
                self.assertEqual(answers[0]['result']['outcome'], {'outcome': 'selected',
                                                                   'optionId': choice})

    async def test_mcp_permission_auto_allow_needs_live_credential(self):
        credential = _Credential(session_id=None, token='tok')
        asked = []

        async def approve(_sid, params):
            asked.append(params)
            return 'od'

        client = self.make_client('permission-mcp', mcp_server=MCP, mcp_tools=MCP_TOOLS,
                                   on_permission=approve)
        sid = await self.new(client, mcp_bearer='tok')
        with patch.object(client_module.session_manager, 'resolve_acp_mcp',
                          side_effect=lambda token: credential if token == 'tok' else None):
            stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'go'}])
        self.assertEqual(stop, 'end_turn')
        self.assertIn('MCP 放行', output[0])
        self.assertEqual(asked, [])  # 本 server 已知工具自动放行，不进人工审批
        setup, = [frame['params'] for frame in self.frames('session/new')]
        server, = setup['mcpServers']
        self.assertEqual(server['url'], MCP['url'])
        self.assertEqual(server['headers'][0]['value'], 'Bearer tok')

    async def test_mcp_permission_without_live_credential_goes_to_approval(self):
        asked = []

        async def approve(_sid, params):
            asked.append(params['subject']['toolCall']['title'])
            return 'od'

        client = self.make_client('permission-mcp', mcp_server=MCP, mcp_tools=MCP_TOOLS,
                                   on_permission=approve)
        sid = await self.new(client, mcp_bearer='tok')
        with patch.object(client_module.session_manager, 'resolve_acp_mcp', return_value=None):
            stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'go'}])
        self.assertEqual(stop, 'end_turn')
        self.assertIn('MCP 拒绝', output[0])
        self.assertEqual(asked, ['MCP Tool get_recent_messages'])

    async def test_third_party_mcp_is_never_auto_allowed(self):
        """BLOCKER-4：第三方 MCP server 的工具必须走人工审批，不按裸前缀放行。"""
        credential = _Credential(session_id=None, token='tok')
        asked = []

        async def approve(_sid, params):
            asked.append(params['subject']['toolCall']['title'])
            return 'od'

        client = self.make_client('permission-mcp-other', mcp_server=MCP, mcp_tools=MCP_TOOLS,
                                   on_permission=approve)
        sid = await self.new(client, mcp_bearer='tok')
        with patch.object(client_module.session_manager, 'resolve_acp_mcp',
                          side_effect=lambda token: credential if token == 'tok' else None):
            stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'go'}])
        self.assertEqual(stop, 'end_turn')
        self.assertIn('MCP 拒绝', output[0])
        self.assertEqual(asked, ['MCP Tool delete_all'])

    async def test_unknown_tool_of_same_server_is_not_auto_allowed(self):
        credential = _Credential(session_id=None, token='tok')
        asked = []

        async def approve(_sid, params):
            asked.append(params['subject']['toolCall']['title'])
            return 'od'

        client = self.make_client('permission-mcp-unknown', mcp_server=MCP, mcp_tools=MCP_TOOLS,
                                   on_permission=approve)
        sid = await self.new(client, mcp_bearer='tok')
        with patch.object(client_module.session_manager, 'resolve_acp_mcp',
                          side_effect=lambda token: credential if token == 'tok' else None):
            stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'go'}])
        self.assertIn('MCP 拒绝', output[0])
        self.assertEqual(asked, ['MCP Tool rm_rf'])

    async def test_image_order_is_preserved(self):
        client = self.make_client('images')
        sid = await self.new(client)
        blocks = [{'type': 'text', 'text': '看图'},
                  {'type': 'image', 'mimeType': 'image/png', 'data': PNG},
                  {'type': 'image', 'mimeType': 'image/png', 'data': PNG2}]
        stop, output = await client.prompt_to_completion(sid, blocks)
        self.assertEqual(stop, 'end_turn')
        self.assertIn('收到图片', output[0])
        sent, = [frame['params']['prompt'] for frame in self.frames('session/prompt')]
        self.assertEqual([block['type'] for block in sent], ['text', 'image', 'image'])
        self.assertEqual(sent[2]['data'], PNG2)

    async def test_model_selection_uses_set_model_and_advertised_models(self):
        client = self.make_client('model', model='gemini-4-carbon')
        sid = await self.new(client)
        self.assertEqual(self.frames('session/set_model')[0]['params'],
                         {'sessionId': sid, 'modelId': 'gemini-4-carbon'})
        selected = await client.extension.set_model(sid, 'gemini-4-neon')
        self.assertEqual([m['modelId'] for m in selected],
                         ['gemini-4-neon', 'gemini-4-carbon'])
        self.assertEqual(self.frames('session/set_model')[-1]['params']['modelId'], 'gemini-4-neon')

    async def test_model_commands_survive_set_model(self):
        """BLOCKER-5：设模型后 available_commands 仍被登记，/compact 可执行。"""
        client = self.make_client('model', model='gemini-4-carbon')
        sid = await self.new(client)
        # 响应与通知同批：new_session 返回时命令就已经在会话上（同步登记点）。
        self.assertIn('compact', {item['name'] for item in client.sessions[sid].available_commands})
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': '/compact'}])
        self.assertEqual((stop, output), ('end_turn', ('', [])))
        self.assertTrue(client.control_turn(sid))

    def test_late_setup_does_not_wipe_observed_commands(self):
        """先到的 available_commands_update 不被之后的 setup 结果清空（BLOCKER-5 邻近）。"""
        session = client_module.AgySession(state='unknown')
        session.apply_update({'sessionUpdate': 'available_commands_update',
                              'availableCommands': [{'name': 'compact'}]})
        session.apply_setup({'sessionId': 's9'})  # 结果里没有 availableCommands
        self.assertEqual([item['name'] for item in session.available_commands], ['compact'])
        session.apply_setup({'sessionId': 's9', 'availableCommands': [{'name': 'help'}]})
        self.assertEqual([item['name'] for item in session.available_commands], ['help'])

    async def test_unadvertised_or_empty_model_fails_closed(self):
        client = self.make_client('model')
        sid = await self.new(client)
        with self.assertRaises(ACPError) as caught:
            await client.set_model(sid, 'gemini-not-advertised')
        self.assertEqual(getattr(caught.exception, 'code', ''), 'extract_model_unavailable')
        empty = self.make_client('model-empty', model='gemini-4-neon')
        with self.assertRaises(ACPError) as empty_case:
            await self.new(empty)
        self.assertEqual(getattr(empty_case.exception, 'code', ''),
                         'extract_model_selection_unsupported')
        # 半建会话不留：远端按已广告的 close 回收。
        self.assertIn('session/close', [frame.get('method') for frame in self.frames()])

    async def test_compact_is_control_only_when_advertised(self):
        client = self.make_client('compact')
        sid = await self.new(client)
        await wait_commands(client, sid)
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': '/compact'}])
        self.assertEqual((stop, output), ('end_turn', ('', [])))
        self.assertIn('/compact', self.frames('session/prompt')[0]['params']['prompt'][0]['text'])
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}])
        self.assertIn('压缩后还记得', output[0])

        plain = self.make_client('plain')
        sid = await self.new(plain)
        stop, output = await plain.prompt_to_completion(sid, [{'type': 'text', 'text': '/compact'}])
        self.assertIn('命令被当正文', output[0])  # 未广告就不算已验证控制命令

    async def test_accepted_error_is_not_retried(self):
        client = self.make_client('app-error')
        sid = await self.new(client)
        with self.assertRaises(ACPRequestError) as caught:
            await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}])
        self.assertEqual(caught.exception.code, -32603)
        self.assertEqual(len(self.frames('session/prompt')), 1)

    async def test_cancel_maps_to_interrupted_without_partial_output(self):
        client = self.make_client('cancel')
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await client.cancel(sid))
        with self.assertRaises(ACPRequestError) as caught:
            await task
        self.assertEqual(caught.exception.code, -32800)
        self.assertEqual(len(self.frames('session/prompt')), 1)

    async def test_late_end_turn_after_stop_is_interrupted(self):
        """MAJOR-3：/stop 之后迟到的 end_turn 不得当成正常回复发出。"""
        client = self.make_client('late-end-turn')
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await client.cancel(sid))
        with self.assertRaises(ACPRequestError) as caught:
            await task
        self.assertEqual(caught.exception.code, -32800)

    async def test_final_stop_reason_comes_from_steer_turn(self):
        """MAJOR-3：steer 接管轮以 max_tokens 收尾时，不得被首轮 end_turn 掩盖。"""
        client = self.make_client('steer-max-tokens')
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'A'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await client.steer(sid, 'B'))
        stop, output = await task
        self.assertEqual((stop, output), ('max_tokens', ('', [])))

    async def test_missing_stop_reason_marks_uncertain(self):
        """MAJOR-3：缺失 stopReason 必须 fail-closed，绝不静默当 end_turn。"""
        client = self.make_client('stop-missing')
        sid = await self.new(client)
        with self.assertRaises(ACPError):
            await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}])
        self.assertIn(sid, client._uncertain)
        with self.assertRaises(Exception):
            await client.prompt_to_completion(sid, [{'type': 'text', 'text': '再来'}])
        self.assertEqual(len(self.frames('session/prompt')), 1)

    async def test_body_overflow_is_parse_failure_not_transport_uncertainty(self):
        """MAJOR-2：正文超限是解析失败，会话健康、不需要 /clear。"""
        units = []
        splitter = SectionStreamSplitter(units.append)

        def on_update(_sid, update):
            if update.get('sessionUpdate') == 'agent_message_chunk':
                content = update.get('content')
                if isinstance(content, dict) and content.get('type') == 'text':
                    splitter.feed(content['text'])

        client = self.make_client('body-overflow', on_update=on_update)
        sid = await self.new(client)
        await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}])
        with self.assertRaises(TextUnitsError):
            splitter.finalize()
        self.assertNotIn(sid, client._uncertain)
        self.assertEqual(client.sessions[sid].state, 'idle')
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': '再来'}])
        self.assertEqual(stop, 'end_turn')

    async def test_json_task_without_on_unit_skips_envelope_check(self):
        """MAJOR-1/2：无 on_unit 订阅的纯 JSON 任务不做 § 校验。"""
        client = self.make_client('json')
        sid = await self.new(client)
        stop, output = await client.prompt_to_completion(sid, [{'type': 'text', 'text': 'extract'}])
        self.assertEqual(stop, 'end_turn')
        self.assertEqual(json.loads(output[0])['facts'][0]['text'], '用户喜欢蓝色')

    async def test_cancelled_after_submit_marks_uncertain_and_sends_cancel(self):
        """BLOCKER-3：prompt 已写出后被取消 → 标不确定 + best-effort session/cancel。"""
        client = self.make_client('timeout', prompt_timeout=10)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIn(sid, client._uncertain)
        self.assertTrue(self.frames('session/cancel'))

    async def test_disconnect_revokes_mcp_credential_immediately(self):
        """BLOCKER-3：子进程崩溃后旧 MCP 凭据立即失效，不等下一次聊天。"""
        from nonebot_plugin_harness_acp.core.session import session_manager as global_manager
        route = ('milky', True, '1', None)
        key = global_manager.get_session_key(*route)
        credential = global_manager.issue_acp_mcp(key, route,
                                                  global_manager.get_delivery_generation(*route), '9')
        revoked = []
        client = self.make_client('timeout', on_attachment_retired=revoked.append)
        sid = await self.new(client, mcp_bearer=credential.token)
        self.assertEqual(sid, sid)
        credential.session_id = sid
        client._mcp_tokens[sid] = credential.token
        self.assertIsNotNone(global_manager.resolve_acp_mcp(credential.token))
        client._proc.terminate()  # 模拟子进程崩溃
        await asyncio.wait_for(client.wait_disconnected(), 5)
        self.assertEqual(revoked, [sid])


class _Credential:
    """最小凭据替身：只给适配器的来源判定用（不是生产凭据）。"""

    def __init__(self, session_id=None, token='tok'):
        self.session_id = session_id
        self.token = token


class HostTests(AgyAdapterCase):
    def setUp(self):
        super().setUp()
        # 每个用例一份真实 session_keys.db：HostTests 共享模块级单例会让首个写入
        # 's1' 的用例把绑定留给后续用例，导致意外走 session/resume → -32602 重建。
        self.store_manager()

    def host(self, scenario=None, **options):
        from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
        config = self.configure(scenario, **options)
        host = ProductionHost(config)
        self.addAsyncCleanup(host.close)
        return host

    def scope(self, **overrides):
        return {'adapter': 'milky', 'is_private': True, 'user_id': '1', 'group_id': None,
                'bot_self_id': '9', 'expect_structured': True, 'delivery_generation': 0,
                'source_event_id': None} | overrides

    def ledger(self):
        tracker = DeliveryLedger(Path(self.trace).with_name('runs.sqlite'))
        self.addCleanup(tracker.close)
        return tracker

    def store_manager(self):
        """一个绑定真实 session_keys.db 的 SessionManager，替换三个模块级单例。"""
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

    async def test_standard_backends_are_untouched(self):
        from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
        with tempfile.TemporaryDirectory() as tmp:
            stdio = Config(agent_acp_backend='standard_stdio',
                           agent_acp_argv=[sys.executable, '-B', str(PEER), 'minimal', str(Path(tmp) / 't')],
                           agent_acp_cwd=tmp, agent_api_timeout=2)
            host = ProductionHost(stdio)
            self.addAsyncCleanup(host.close)
            self.assertIsNone(host.candidate._connect)
            self.assertIsNotNone(host.candidate._standard_connect)
            self.assertEqual(host.candidate.cwd, tmp)
        self.assertEqual(acp_backend(_Ns(agent_acp_backend='standard')), 'standard')
        self.assertTrue(section_reply_enabled(_Ns(agent_acp_backend='agy_stdio')))
        with self.assertRaisesRegex(ValueError, 'must be standard'):
            acp_backend(_Ns(agent_acp_backend='off'))

    async def test_v1_standard_backend_runs_without_extension(self):
        """MINOR-3：V1Client 扩展缺席时 on_unit／steer 走既有排队语义，真实跑一遍。"""
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / 'wire.ndjson'
            stdio = Config(agent_acp_backend='standard_stdio',
                           agent_acp_argv=[sys.executable, '-B', str(PEER), 'minimal', str(trace)],
                           agent_acp_cwd=tmp, agent_api_timeout=2)
            from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
            host = ProductionHost(stdio)
            self.addAsyncCleanup(host.close)
            units = []
            raw, _images = await host.candidate.chat(
                session_key='local', content='hi', system_prompt='',
                idempotency_key='k', on_unit=units.append)
            self.assertEqual(raw, '§\n你好\n§\n')
            # 全局切分器对标准 V1 同样默认流式产出已闭合 § 单位；steer 仍按扩展缺席回退。
            self.assertEqual([item['body'] for item in units], ['你好'])
            self.assertFalse(await host.candidate.steer('local', 'B'))
            prompts = client_frames(trace, 'session/prompt')
            self.assertEqual(len(prompts), 1)  # steer 零写帧

    async def test_host_chat_text_and_system_prompt(self):
        host = self.host('minimal')
        raw, images = await host.candidate.chat(session_key='local', content='hi',
                                                system_prompt=[{'type': 'text', 'text': 'ADR policy'}],
                                                idempotency_key='k')
        self.assertEqual((raw, images), ('§\n你好\n§\n', []))
        wire = host.candidate._client
        self.assertIsInstance(wire, AgyStdioClient)
        self.assertTrue(wire.supports_system_prompt)
        setup, = [frame['params'] for frame in self.frames('session/new')]
        self.assertIn('ADR policy', setup['_meta']['antigravity']['systemPrompt']['append'])
        self.assertNotIn('systemPrompt', setup)

    async def test_host_structured_delivery_and_memory_compat(self):
        host = self.host('minimal')
        header = '【记忆参考】以下为既往记录，仅在相关时参考：'
        result = await host.chat(
            tracker=self.ledger(), session_key='local', content='hi',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            memory_block=f'{header}\n旧事实',
        )
        self.assertEqual(result.raw_text, '§\n你好\n§\n')
        self.assertEqual(result.terminal_decisions, [{'body': '你好', 'should_reply': True,
                                                      'reply_to': '', '_control_bound': True}])
        prompt, = [frame['params']['prompt'] for frame in self.frames('session/prompt')]
        joined = '\n'.join(block['text'] for block in prompt if block.get('type') == 'text')
        self.assertIn(header, joined)
        self.assertIn('旧事实', joined)

    async def test_host_agy_skips_v1_system_context_wrapper_and_clock(self):
        host = self.host('minimal')
        await host.chat(
            tracker=self.ledger(), session_key='local', content='[m:10]:\n你好',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            turn_context={
                'requestClock': '（当前时间：2026-12-10 周四 20:34）',
                'closingReminder': '请直接输出正文',
            },
        )
        prompt, = [frame['params']['prompt'] for frame in self.frames('session/prompt')]
        self.assertEqual(prompt, [{'type': 'text', 'text': '[m:10]:\n你好'}])
        joined = '\n'.join(block['text'] for block in prompt if block.get('type') == 'text')
        self.assertNotIn('本轮系统上下文', joined)
        self.assertNotIn('当前时间：', joined)
        self.assertNotIn('请直接输出正文', joined)

    async def test_host_agy_forwards_non_empty_context_notices_without_v1_wrapper(self):
        host = self.host('minimal')
        notice = '<系统通知区域起始>\n[戳一戳]\n<系统通知区域结束>'
        await host.chat(
            tracker=self.ledger(), session_key='local', content='[m:11]:\n在吗',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            turn_context={
                'requestClock': '（当前时间：2026-12-10 周四 20:34）',
                'contextNotices': notice,
            },
        )
        prompt, = [frame['params']['prompt'] for frame in self.frames('session/prompt')]
        joined = '\n'.join(block['text'] for block in prompt if block.get('type') == 'text')
        self.assertIn(notice, joined)
        self.assertNotIn('本轮系统上下文', joined)
        self.assertNotIn('当前时间：', joined)

    async def test_host_native_compact_and_recall(self):
        host = self.host('compact')
        await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                  idempotency_key='k1')
        sid = host.candidate._session_ids['local']
        await wait_commands(host.candidate._client, sid)
        result = await host.chat(
            tracker=self.ledger(), session_key='local', content='/compact', prompt_blocks=[],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            native_command='compact',
        )
        self.assertEqual(result.raw_text, '')
        self.assertEqual(result.terminal_decisions, [])
        self.assertEqual([frame['params']['prompt'][0]['text'] for frame in self.frames('session/prompt')],
                         ['hi', '/compact'])
        raw, _ = await host.candidate.chat(session_key='local', content='还记得吗',
                                           system_prompt='policy', idempotency_key='k2')
        self.assertIn('压缩后还记得', raw)

    async def test_manual_compact_advances_context_floor(self):
        """MAJOR-6：手动 /compact 得到 end_turn 后，压缩下界推进到压缩前水位。"""
        manager = self.store_manager()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        host = self.host('compact')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k1')
        sid = host.candidate._session_ids[key]
        await wait_commands(host.candidate._client, sid)
        # 本代会话此前已经推过 m:42：手动压缩之后，下界应推进到这个水位。
        manager.advance_push_watermark('milky', '1', None, 42, key, is_private=True)
        self.assertIsNone(manager.get_context_floor("milky", "1", None, is_private=True))
        result = await host.chat(
            tracker=self.ledger(), session_key=key, content='/compact', prompt_blocks=[],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            native_command='compact',
        )
        self.assertEqual(result.raw_text, '')
        self.assertEqual(manager.get_context_floor("milky", "1", None, is_private=True), 42)

    async def test_host_native_command_requires_peer_advertisement(self):
        host = self.host('plain')
        await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                  idempotency_key='k1')
        result = await host.chat(
            tracker=self.ledger(), session_key='local', content='/compact', prompt_blocks=[],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            native_command='compact',
        )
        self.assertTrue(result.parse_failed)
        self.assertIn('未声明', result.parse_failed_reason)
        self.assertEqual(len(self.frames('session/prompt')), 1)  # 命令没有提交

    async def test_delayed_available_commands_update_settled_before_return(self):
        """session/new 与 session/resume 响应后延迟到达的 available_commands_update 在返回前自动落稳。"""
        client = self.make_client('delayed-commands')
        sid = await client.new_session(str(self.workspace), system_prompt='policy')
        self.assertIn('compact', {item['name'] for item in client.sessions[sid].available_commands})
        await client.close()

        client2 = self.make_client('delayed-commands')
        resumed = await client2.resume_session(sid, str(self.workspace), system_prompt='policy')
        self.assertEqual(resumed, sid)
        self.assertIn('compact', {item['name'] for item in client2.sessions[sid].available_commands})

    def _write_headless_compact_stub(self, *, mode: str = 'ok') -> tuple[Path, Path]:
        record_file = Path(self.workspace) / f'headless-compact-{mode}.jsonl'
        stub = Path(self.workspace) / f'fake_agy_compact_{mode}.py'
        stub.write_text(
            "import json, os, pathlib, sys\n"
            f"rec = pathlib.Path({str(record_file)!r})\n"
            "argv = sys.argv[1:]\n"
            "sid = argv[argv.index('-r') + 1] if '-r' in argv else ''\n"
            "with rec.open('a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'argv': argv, 'cwd': os.getcwd(), 'has_nb_secret': 'AGENT_API_TOKEN' in os.environ}) + '\\n')\n"
            f"mode = {mode!r}\n"
            "if mode == 'fail':\n"
            "    sys.stderr.write('simulated compact failure\\n')\n"
            "    raise SystemExit(2)\n"
            "if mode == 'chat-reply':\n"
            "    print(json.dumps({'conversation_id': sid, 'status': 'SUCCESS', 'response': 'empty session'}))\n"
            "    raise SystemExit(0)\n"
            "print(json.dumps({'conversation_id': sid, 'status': 'SUCCESS', 'response': ''}))\n",
            encoding='utf-8',
        )
        return stub, record_file

    async def test_custom_agent_headless_compact_via_host_and_idle(self):
        """自定义 --agent 在 ACP 未广告 compact 时，手动与闲置 /compact 透明走官方 headless CLI 并无缝接回。"""
        manager = self.store_manager()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        with patch.dict('os.environ', {'AGENT_API_TOKEN': 'nb-secret-should-not-leak'}):
            host = self.host('custom-agent-no-compact', extra_argv=['--agent', 'custom-agent'], agent_acp_model='gemini-4-neon')
            stub, record_file = self._write_headless_compact_stub(mode='ok')
            await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                      idempotency_key='k1')
            client = host.candidate._client
            sid = host.candidate._session_ids[key]
            client._headless_compact_argv_prefix = (sys.executable, '-B', str(stub))
            self.assertNotIn('compact', {item['name'] for item in client.sessions[sid].available_commands})
            self.assertTrue(client.supports_native_command(sid, 'compact'))

            manager.advance_push_watermark('milky', '1', None, 77, key, is_private=True)
            result = await host.chat(
                tracker=self.ledger(), session_key=key, content='/compact', prompt_blocks=[],
                scope=self.scope(), approval_callback=None, activity_callback=None,
                native_command='compact',
            )
            self.assertFalse(result.parse_failed)
            self.assertEqual(result.raw_text, '')
            self.assertEqual(manager.get_context_floor('milky', '1', None, is_private=True), 77)

            # 闲置自动压缩路径同样透明生效
            await host.candidate.idle_turn(key, 'compress')

            # 压缩接回后下一句正常聊天无缝继续
            raw, _ = await host.candidate.chat(session_key=key, content='继续聊',
                                               system_prompt='policy', idempotency_key='k2')
            self.assertIn('你好', raw)

        calls = [json.loads(line) for line in record_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertFalse(call['has_nb_secret'])
            self.assertIn('-r', call['argv'])
            self.assertIn(sid, call['argv'])
            self.assertIn('--agent', call['argv'])
            self.assertIn('custom-agent', call['argv'])
            self.assertIn('--model', call['argv'])
            self.assertIn('gemini-4-neon', call['argv'])
            self.assertIn('-p=/compact', call['argv'])
        # 两次压缩各触发一次 session/close 与 session/resume，且接回时均重挂已缓存的 systemPrompt
        self.assertEqual(len(self.frames('session/close')), 2)
        resumes = self.frames('session/resume')
        self.assertEqual(len(resumes), 2)
        for frame in resumes:
            append = frame['params']['_meta']['antigravity']['systemPrompt']['append']
            self.assertIn('policy', append)

    async def test_custom_agent_prefers_native_acp_compact_when_advertised(self):
        """若未来对端在 --agent 下已广告 compact，优先走原生 ACP 路径，不额外起 headless 子进程。"""
        host = self.host('compact', extra_argv=['--agent=custom-agent'])
        stub, record_file = self._write_headless_compact_stub(mode='ok')
        await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                  idempotency_key='k1')
        client = host.candidate._client
        client._headless_compact_argv_prefix = (sys.executable, '-B', str(stub))
        result = await host.chat(
            tracker=self.ledger(), session_key='local', content='/compact', prompt_blocks=[],
            scope=self.scope(), approval_callback=None, activity_callback=None,
            native_command='compact',
        )
        self.assertFalse(result.parse_failed)
        self.assertFalse(record_file.exists())
        self.assertEqual(len(self.frames('session/close')), 0)
        self.assertEqual([frame['params']['prompt'][0]['text'] for frame in self.frames('session/prompt')],
                         ['hi', '/compact'])

    async def test_custom_agent_headless_compact_fail_closed_and_recoverable(self):
        """headless /compact 退出非零或返回聊天正文时 fail-closed，不锁死 uncertain，下条新消息可 resume 恢复。"""
        for mode in ('fail', 'chat-reply'):
            with self.subTest(mode=mode):
                manager = self.store_manager()
                route = ('milky', True, '1', None)
                key = manager.get_session_key(*route)
                host = self.host('custom-agent-no-compact', extra_argv=['--agent', 'custom-agent'])
                stub, _ = self._write_headless_compact_stub(mode=mode)
                await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                          idempotency_key=f'k1-{mode}')
                client = host.candidate._client
                sid = host.candidate._session_ids[key]
                client._headless_compact_argv_prefix = (sys.executable, '-B', str(stub))
                manager.advance_push_watermark('milky', '1', None, 55, key, is_private=True)

                result = await host.chat(
                    tracker=self.ledger(), session_key=key, content='/compact', prompt_blocks=[],
                    scope=self.scope(), approval_callback=None, activity_callback=None,
                    native_command='compact',
                )
                self.assertTrue(result.parse_failed)
                self.assertIsNone(manager.get_context_floor('milky', '1', None, is_private=True))
                self.assertNotIn(sid, client._uncertain)
                self.assertEqual(client.sessions[sid].state, 'unknown')

                # 下一条新消息可自然 resume 接回，不被迫 /clear
                raw, _ = await host.candidate.chat(session_key=key, content='继续',
                                                   system_prompt='policy', idempotency_key=f'k2-{mode}')
                self.assertIn('你好', raw)

    def test_headless_compact_argv_forwards_safe_flags_only(self):
        client = AgyStdioClient(
            cli_path='/usr/local/bin/agy',
            cli_args=(
                'acp', '--process-per-session', '--dangerously-skip-permissions',
                '--gemini-dir', '/tmp/g', '--app-data-dir=custom-app', '--sandbox=false',
            ),
            agent='custom-agent',
            model='gemini-4-neon-high',
            workspace=self.workspace,
        )
        argv = client._headless_compact_argv('sid-1', '/compact')
        self.assertEqual(
            argv,
            [
                '/usr/local/bin/agy',
                '--dangerously-skip-permissions',
                '--gemini-dir', '/tmp/g',
                '--app-data-dir=custom-app',
                '--sandbox=false',
                '-r', 'sid-1',
                '--agent', 'custom-agent',
                '--model', 'gemini-4-neon-high',
                '--output-format', 'json',
                '-p=/compact',
            ],
        )

    async def test_host_clear_generation_and_new_session(self):
        host = self.host('clear')
        task = asyncio.create_task(host.candidate.chat(session_key='local', content='hi',
                                                       system_prompt='policy', idempotency_key='k'))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await host.candidate.clear_session('local', cancel=True))
        with self.assertRaises(CandidateInterrupted):
            await task
        methods = [frame.get('method') for frame in self.frames()]
        self.assertIn('session/cancel', methods)
        self.assertIn('session/close', methods)
        await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                  idempotency_key='k2')
        self.assertEqual(len(self.frames('session/new')), 2)
        self.assertIn('清理后正常', (await host.candidate.chat(
            session_key='local', content='hi', system_prompt='policy', idempotency_key='k3'))[0])

    async def test_host_cancel_current(self):
        host = self.host('cancel')
        task = asyncio.create_task(host.candidate.chat(session_key='local', content='hi',
                                                       system_prompt='policy', idempotency_key='k'))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await host.candidate.cancel_current('local'))
        with self.assertRaises(CandidateInterrupted):
            await task
        self.assertEqual(len(self.frames('session/prompt')), 1)
        self.assertEqual(len(self.frames('session/cancel')), 1)

    async def test_host_timeout_keeps_session_unknown_without_replay(self):
        host = self.host('timeout', timeout=1)
        with self.assertRaises(ACPError):
            await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                      idempotency_key='k')
        self.assertEqual(len(self.frames('session/prompt')), 1)
        self.assertTrue(self.frames('session/cancel'))
        with self.assertRaises(CandidateRefusal):
            await host.candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                      idempotency_key='k2')
        self.assertEqual(len(self.frames('session/prompt')), 1)

    async def test_host_mcp_config_and_source_isolation(self):
        route = ('milky', True, '1', None)
        key = self.manager.get_session_key(*route)
        credential = self.manager.issue_acp_mcp(key, route,
                                                self.manager.get_delivery_generation(*route), '9')
        host = self.host('permission-mcp', agent_mcp_enabled=True)
        asked = []

        async def approve(notice):
            asked.append(notice)
            host.respond(notice['run_id'], notice['request_id'], 'deny')

        raw, _ = await host.candidate.chat(session_key=key, content='go', system_prompt='policy',
                                           idempotency_key='k', approval_callback=approve,
                                           issue_mcp=lambda: credential)
        self.assertIn('MCP 放行', raw)
        self.assertEqual(asked, [])  # 本 server 已知工具自动放行，不进人工审批
        setup, = [frame['params'] for frame in self.frames('session/new')]
        server, = setup['mcpServers']
        self.assertEqual(server['url'], 'http://127.0.0.1:8643/mcp')
        self.assertTrue(server['headers'][0]['value'].startswith('Bearer nb-acp-'))

    async def test_host_mcp_disabled_routes_mcp_permission_to_human(self):
        host = self.host('permission-mcp', agent_mcp_enabled=False)
        asked = []

        async def approve(notice):
            asked.append(notice)
            host.respond(notice['run_id'], notice['request_id'], 'deny')

        raw, _ = await host.candidate.chat(session_key='local', content='go', system_prompt='policy',
                                           idempotency_key='k', approval_callback=approve)
        self.assertIn('MCP 拒绝', raw)
        self.assertEqual(len(asked), 1)
        self.assertIn('MCP Tool', asked[0]['command'])

    async def test_host_images_multimodal_order(self):
        host = self.host('images')
        content = [{'type': 'text', 'text': '看图'},
                   {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{PNG}'}},
                   {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{PNG2}'}}]
        raw, images = await host.candidate.chat(session_key='local', content=content,
                                                system_prompt='policy', idempotency_key='k')
        self.assertEqual(images, [])
        self.assertIn('收到图片', raw)
        prompt, = [frame['params']['prompt'] for frame in self.frames('session/prompt')]
        self.assertEqual([block['type'] for block in prompt], ['text', 'image', 'image'])
        self.assertEqual(prompt[2]['data'], PNG2)

    async def test_host_candidate_steer_uses_extension_capability(self):
        host = self.host('steer-no-boundary')
        task = asyncio.create_task(host.candidate.chat(session_key='local', content='A',
                                                       system_prompt='policy', idempotency_key='k'))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertTrue(await host.candidate.steer('local', 'B'))
        raw, _ = await task
        self.assertIn('STEER_OK', raw)

    async def test_host_candidate_steer_multimodal_conversion(self):
        """MAJOR-5：Candidate.steer 也复用内容块转换（data URL → ACP image）。"""
        host = self.host('steer-no-boundary')
        task = asyncio.create_task(host.candidate.chat(session_key='local', content='A',
                                                       system_prompt='policy', idempotency_key='k'))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        self.assertFalse(await host.candidate.steer('local', [{'type': 'bogus'}]))
        said = await host.candidate.steer('local', [
            {'type': 'text', 'text': '看图'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{PNG}'}},
        ])
        self.assertTrue(said)
        raw, _ = await task
        self.assertIn('STEER_OK', raw)
        prompts = self.frames('session/prompt')
        self.assertEqual([block['type'] for block in prompts[1]['params']['prompt']], ['text', 'image'])

    async def test_host_control_receipt_restores_reply_to(self):
        """BLOCKER-2：真实 AGY 帧形态下 submit_control 回执恢复正文控制。"""
        route = ('milky', True, '1', None)
        key = self.manager.get_session_key(*route)
        host = self.host('control-receipt', agent_mcp_enabled=True)
        result = await host.chat(
            tracker=self.ledger(), session_key=key, content='记一下',
            prompt_blocks=[{'type': 'text', 'text': 'policy'}],
            scope=self.scope(), approval_callback=None, activity_callback=None,
        )
        self.assertFalse(result.parse_failed, msg=getattr(result, 'parse_failed_reason', ''))
        self.assertEqual([decision['body'] for decision in result.terminal_decisions],
                         ['准备登记', '已完成'])
        self.assertEqual(result.terminal_decisions[1]['reply_to'], 'm:12345')
        # 回执来自真实工具终态（rawOutput JSON 字符串），不是伪造的中间帧。
        done = [frame for direction, frame in read_frames(self.trace)
                if direction == 'agent' and frame.get('method') == 'session/update'
                and (frame['params']['update'].get('sessionUpdate') == 'tool_call_update')
                and frame['params']['update'].get('status') == 'completed']
        self.assertTrue(done)
        self.assertIn('registered', done[-1]['params']['update']['rawOutput'])

    async def test_host_control_tool_is_accepted_for_agy_interface(self):
        from nonebot_plugin_harness_acp.core.routing import CallerScope
        from nonebot_plugin_harness_acp.mcp.tools.control import SubmitControlInput, submit_control_impl
        route = ('milky', True, '1', None)
        key = self.manager.get_session_key(*route)
        credential = self.manager.issue_acp_mcp(key, route, 0, '9')
        credential.session_id = 's-live'
        result = submit_control_impl(
            SubmitControlInput(adapter='milky', user_id='1', reply_to='m:42'),
            scope=CallerScope('dev', credential), interface='acp-agy_stdio',
        )
        self.assertTrue(result.ok)
        self.assertTrue(result.registered)
        self.assertEqual(result.control, {'reply_to': 'm:42'})


class PersistenceTests(AgyAdapterCase):
    """BLOCKER-1：跨进程／跨管理器恢复必须经过真实存储，不手工写私有字典。"""

    def configure(self, scenario=None, **options):
        """同一用例内的多个 host 共用一份 workspace／trace（模拟同一部署目录）。"""
        if getattr(self, 'workspace', None) is None:
            return super().configure(scenario, **options)
        self.scenario = scenario or self.scenario
        return Config(agent_acp_backend='agy_stdio',
                      agent_acp_argv=[sys.executable, '-B', str(PEER), self.scenario, str(self.trace)],
                      agent_acp_cwd=str(self.workspace), agent_api_timeout=options.pop('timeout', 2),
                      **options)

    def manager_for(self):
        if getattr(self, 'workspace', None) is None:
            self.configure(self.scenario)
        store = SessionKeyStore(Path(self.workspace) / 'session_keys.db')
        manager = SessionManager()
        manager.bind_store(store)
        for module in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(module, 'session_manager', manager))
        return manager, store

    def host(self, scenario=None, **options):
        from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
        config = self.configure(scenario, **options)
        host = ProductionHost(config)
        self.addAsyncCleanup(host.close)
        return host

    async def test_resume_after_restart_uses_persisted_binding(self):
        manager, store = self.manager_for()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        manager.advance_push_watermark('milky', '1', None, 7, key, is_private=True)
        first = self.host('minimal')
        await first.candidate.chat(session_key=key, content='hi',
                                   system_prompt=[{'type': 'text', 'text': 'policy'}],
                                   idempotency_key='k')
        sid = first.candidate._session_ids[key]
        self.assertEqual(manager.get_acp_binding(key)[0], sid)
        saved = Path(str(self.trace) + '.sessions.json').read_text(encoding='utf-8')
        await first.close()
        store.close()

        # 全新进程语义：新的 SessionManager + 新 SessionKeyStore + 新 ProductionHost。
        Path(str(self.trace) + '.sessions.json').write_text(saved, encoding='utf-8')
        reopened = SessionKeyStore(Path(self.workspace) / 'session_keys.db')
        self.addCleanup(reopened.close)
        restarted = SessionManager()
        restarted.bind_store(reopened)
        for module in (candidate_module, host_module, client_module):
            self.enterContext(patch.object(module, 'session_manager', restarted))
        second = self.host('minimal')
        raw, _ = await second.candidate.chat(session_key=key, content='继续',
                                             system_prompt=[{'type': 'text', 'text': 'policy'}],
                                             idempotency_key='k2')
        self.assertIn('你好', raw)
        self.assertEqual(len(self.frames('session/new')), 1)  # 只有第一轮新建
        resume, = self.frames('session/resume')
        self.assertEqual(resume['params']['sessionId'], sid)
        self.assertEqual(second.candidate._session_ids[key], sid)
        # 跨进程重启后即使提示词哈希未变，resume 必须重挂 systemPrompt 防丢失。
        append = resume['params']['_meta']['antigravity']['systemPrompt']['append']
        self.assertIn('policy', append)

    async def test_clear_invalidates_binding_and_creates_new_session(self):
        manager, _store = self.manager_for()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        first = host.candidate._session_ids[key]
        manager.clear_session(*route)
        await host.candidate.clear_session(key, cancel=False)
        self.assertIsNone(manager.get_acp_binding(key))
        new_key = manager.get_session_key(*route)
        self.assertNotEqual(new_key, key)
        await host.candidate.chat(session_key=new_key, content='hi', system_prompt='policy',
                                  idempotency_key='k2')
        self.assertNotEqual(host.candidate._session_ids[new_key], first)
        self.assertEqual(len(self.frames('session/new')), 2)

    async def test_new_blank_session_resets_stale_watermark(self):
        """BLOCKER-1：空白新会话不沿用旧水位／下界，下一轮重新补全上下文。"""
        manager, _store = self.manager_for()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        manager.advance_push_watermark('milky', '1', None, 99, key, is_private=True)
        host = self.host('minimal')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k')
        self.assertIsNone(manager.get_push_watermark('milky', '1', None, is_private=True))
        self.assertIsNone(manager.get_context_floor("milky", "1", None, is_private=True))

    async def test_rebuild_on_32602_updates_candidate_binding_and_mcp_token(self):
        """MAJOR-2：-32602 重建后 Candidate／持久映射／MCP token 同步更新，旧 token 立即失效。"""
        manager, _store = self.manager_for()
        route = ('milky', True, '1', None)
        key = manager.get_session_key(*route)
        # 生产每次 issue_mcp() 都签发新凭据：这里也必须按同一形态断言，否则会掩盖
        # “旧 sid 凭据从未吊销”的泄漏。
        first = manager.issue_acp_mcp(key, route, manager.get_delivery_generation(*route), '9')
        host = self.host('resume-lost')
        await host.candidate.chat(session_key=key, content='hi', system_prompt='policy',
                                  idempotency_key='k', issue_mcp=lambda: first)
        old = host.candidate._session_ids[key]
        self.assertEqual(manager.get_acp_binding(key)[0], old)
        second = manager.issue_acp_mcp(key, route, manager.get_delivery_generation(*route), '9')
        self.assertIsNot(first, second)
        # 换一段系统提示 → needs_setup 走 resume → 对端 -32602 → 必须重建并同步映射。
        raw, _ = await host.candidate.chat(session_key=key, content='再来', system_prompt='policy2',
                                           idempotency_key='k2', issue_mcp=lambda: second)
        self.assertEqual(raw, '§\n你好\n§\n')
        new = host.candidate._session_ids[key]
        self.assertNotEqual(new, old)
        wire = host.candidate._client
        self.assertIn(new, wire.sessions)
        self.assertEqual(manager.get_acp_binding(key)[0], new)
        self.assertEqual(wire._live_mcp_token(new), second.token)
        self.assertIsNone(manager.resolve_acp_mcp(first.token))
        self.assertNotIn(old, host.candidate._mcp_credentials)

    async def test_failed_resume_leaves_no_dirty_entries(self):
        """MAJOR-4：非 -32602 的 resume 失败不得在会话表里留下未确认条目。"""
        client = self.make_client('minimal')
        await client._ensure_started()
        with patch.object(client, '_rpc', side_effect=ACPRequestError(-32603, 'boom')):
            with self.assertRaises(ACPRequestError):
                await client.resume_session('ghost', str(self.workspace))
        self.assertNotIn('ghost', client.sessions)
        self.assertNotIn('ghost', client._live)
        self.assertNotIn('ghost', client._sid_of_live)


class UncertaintyTests(AgyAdapterCase):
    async def test_uncertain_blocks_same_live_process_until_clear(self):
        """存活子进程内发生超时：继续锁定直到 /clear，绝不并发撞车或重放。"""
        from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import connection_factory
        config = self.configure('timeout', timeout=1)
        connect = connection_factory(config.agent_acp_argv, config.agent_acp_cwd,
                                     {'HOME': str(self.workspace / 'home')})
        candidate = Candidate('', config.agent_acp_cwd, 1, '', connect=connect)
        self.addAsyncCleanup(candidate.close)
        with self.assertRaises(ACPError):
            await candidate.chat(session_key='local', content='hi', system_prompt='policy',
                                 idempotency_key='k')
        first = candidate._client
        sid = candidate._session_ids.get('local')
        self.assertFalse(first.disconnected)
        self.assertIn(sid, first._uncertain)
        # 同一存活子进程上再发消息：必须继续拒接
        with self.assertRaises(CandidateRefusal):
            await candidate.chat(session_key='local', content='next', system_prompt='policy',
                                 idempotency_key='k2')
        self.assertIs(candidate._client, first)
        methods = [f['method'] for f in self.frames() if 'method' in f]
        self.assertEqual(methods.count('session/prompt'), 1)

    async def test_dead_process_reconnect_allows_new_message_resume_without_replay(self):
        """旧子进程确认退出并重建后：绝不重放旧消息，但允许下一条新消息 resume 续聊。"""
        from nonebot_plugin_harness_acp.core.acp.adapters.agy_stdio import connection_factory
        config = self.configure('crash-first', timeout=2)
        connect = connection_factory(config.agent_acp_argv, config.agent_acp_cwd,
                                     {'HOME': str(self.workspace / 'home')})
        candidate = Candidate('', config.agent_acp_cwd, 2, '', connect=connect)
        self.addAsyncCleanup(candidate.close)
        with self.assertRaises(ACPError):
            await candidate.chat(session_key='local', content='旧消息', system_prompt='policy',
                                 idempotency_key='k1')
        first = candidate._client
        sid = candidate._session_ids.get('local')
        self.assertTrue(first.disconnected)
        self.assertIn(sid, first._uncertain)

        # 下一条全新消息触发 Candidate 重建子进程并 session/resume，无需 /clear
        text, _images = await candidate.chat(
            session_key='local', content='新消息', system_prompt='policy',
            idempotency_key='k2',
        )
        second = candidate._client
        self.assertIsNot(first, second)
        self.assertEqual(candidate._session_ids.get('local'), sid)
        self.assertNotIn(sid, second._uncertain)
        self.assertIn('重连后收到:新消息', text)
        prompts = [f['params']['prompt'][0]['text'] for f in self.frames() if f.get('method') == 'session/prompt']
        # 严格零重放：旧消息只发过一次，重连后只发了新消息
        self.assertEqual(prompts, ['旧消息', '新消息'])
        methods = [f['method'] for f in self.frames() if 'method' in f]
        self.assertIn('session/resume', methods)


class CleanupTests(AgyAdapterCase):
    """MINOR-2：/clear 与超时收尾并发、close 时权限任务都不留残留。"""

    async def test_forget_session_during_timeout_leaves_no_residue(self):
        client = self.make_client('timeout', prompt_timeout=0.2)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'client' and frame.get('method') == 'session/prompt'
            for direction, frame in rows))
        # /clear 的 forget_session 先到：轮次与挂起 Future 一起清；
        # 随后的 ACPTimeout 收尾不得把已遗忘的 sid 回插 uncertain。
        client.forget_session(sid)
        with self.assertRaises(ACPError):
            await task
        self.assertNotIn(sid, client._uncertain)
        self.assertNotIn(sid, client._turns)
        self.assertNotIn(sid, client.sessions)
        self.assertNotIn(sid, client._sid_of_live)

    async def test_close_awaits_pending_permission_tasks(self):
        gate = asyncio.Event()

        async def slow_permission(_sid, _payload):
            await gate.wait()
            return {'outcome': 'cancelled'}

        client = self.make_client('permission-once', on_permission=slow_permission)
        sid = await self.new(client)
        task = asyncio.create_task(client.prompt_to_completion(
            sid, [{'type': 'text', 'text': 'hi'}]))
        await wait_trace(self.trace, lambda rows: any(
            direction == 'agent' and frame.get('method') == 'session/request_permission'
            for direction, frame in rows))
        self.assertTrue(client._permission_tasks)
        await client.close()
        # 取消之后必须收尾：停机不留 pending task，也不留集合残项。
        self.assertEqual(client._permission_tasks, set())
        results = await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(results)


class TextUnitTests(unittest.TestCase):
    def test_independent_envelope_pairs(self):
        """MAJOR-2：独立开闭对——闭合标记不兼任下一份的开头。"""
        self.assertEqual(split_text_units('§\nA\n§\n§\nB\n§'), ['A', 'B'])
        self.assertEqual(split_text_units('§\nA\n§\n尾巴'), ['A'])
        self.assertEqual(split_text_units('§\nA\n§\nB\n§'), ['A'])  # 旧共享分界不再成立
        self.assertEqual(split_text_units('§\nA3\n§§\nSTEER_OK\n§'), ['A3\n§§\nSTEER_OK'])

    def test_matches_host_reply_sections_exactly(self):
        from nonebot_plugin_harness_acp.core import reply_sections
        samples = [
            '§\nA\n§\n§\nB\n§', '§\nA\n§\n游离\n§\nB\n§', '§\nA\n§\n游离',
            '§\nA\n§\n§\n§\nB\n§', '游离\n§\nA\n§', '§\nA', '§§', '§ §',
            '§\nA\n§\n§\nB',
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(split_text_units(sample),
                                 reply_sections.split_text_units(sample))

    def test_take_closed_units_does_not_emit_text_between_envelopes(self):
        units, remainder = take_closed_units('§\nA\n§\n游离\n§\n')
        self.assertEqual(units, ['A'])
        self.assertEqual(remainder, '§\n')
        self.assertEqual(take_closed_units(remainder + 'B\n§\n')[0], ['B'])

    def test_take_closed_units_keeps_partial_marker(self):
        units, remainder = take_closed_units('§\nA\n§\n§')
        self.assertEqual(units, ['A'])
        self.assertEqual(remainder, '§')
        # 半个标记不猜：等下一帧把换行补齐才成为整行标记。
        self.assertEqual(take_closed_units(remainder + '\nB\n§')[0], [])
        self.assertEqual(take_closed_units(remainder + '\nB\n§\n')[0], ['B'])

    def test_overflow_raises(self):
        with self.assertRaises(TextUnitsError) as caught:
            split_text_units('§\n' + 'x' * 4001 + '\n§')
        self.assertEqual(caught.exception.reason, 'body_overflow')


class SandboxTests(AgyAdapterCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.trace = self.workspace / 'wire.ndjson'

    def test_env_whitelist_strips_nb_credentials(self):
        with patch.dict('os.environ', {'AGENT_API_KEY': 'secret-test',
                                       'MY_SECRET_TOKEN': 'xyz',
                                       'ONEBOT_ACCESS_TOKEN': 'qq-token',
                                       'PATH': '/usr/bin'}, clear=False):
            env = sandbox.child_env({'EXTRA': '1', 'BASH_ENV': '/tmp/evil'})
        self.assertNotIn('AGENT_API_KEY', env)
        self.assertNotIn('MY_SECRET_TOKEN', env)
        self.assertNotIn('ONEBOT_ACCESS_TOKEN', env)
        self.assertEqual(env['EXTRA'], '1')
        self.assertEqual(env['PATH'], '/usr/bin')

    def test_bash_env_cannot_be_overridden(self):
        client = self.make_client('minimal', env_overrides={'BASH_ENV': '/tmp/evil'})
        env = client._prepare_sandbox_env()
        self.assertEqual(env['BASH_ENV'], str(client._bash_env))
        self.assertTrue(client._bash_env.exists())

    def test_bash_env_write_is_atomic(self):
        target = Path(self.workspace) / 'bash_env'
        sandbox.write_bash_env(target, Path('/tmp/shell'))
        first = target.read_bytes()
        sandbox.write_bash_env(target, Path('/tmp/other'))
        self.assertNotEqual(first, target.read_bytes())
        self.assertEqual([p.name for p in target.parent.iterdir() if p.name.startswith('.bash_env')], [])

    def test_isolated_home_drives_settings_and_workspace(self):
        iso = Path(self.workspace) / 'iso-home'
        env = sandbox.child_env({'HOME': str(iso)})
        self.assertEqual(sandbox.agy_settings_path((), env),
                         iso / '.gemini' / 'antigravity-cli' / 'settings.json')
        self.assertEqual(sandbox.sandbox_shell_workspace(env),
                         iso / '.cache' / 'agent-adapter' / 'acp-workspace')

    def test_sandbox_args_follow_settings_unless_flag_overrides(self):
        self.assertEqual(sandbox.effective_sandbox_args((), False), ((), False))
        self.assertEqual(sandbox.effective_sandbox_args(('--sandbox',), False),
                         (('--sandbox',), False))
        self.assertEqual(sandbox.effective_sandbox_args((), True), ((), True))
        expected = ('--sandbox=false', '--dangerously-skip-permissions')
        self.assertEqual(sandbox.effective_sandbox_args(expected, False), (expected, False))
        self.assertEqual(sandbox.effective_sandbox_args(expected, True), (expected, False))

    def test_persisted_sandbox_setting_is_read_only(self):
        settings = Path(self.workspace) / 'settings.json'
        settings.write_text('{"enableTerminalSandbox": true}', encoding='utf-8')
        before = settings.read_bytes()
        self.assertTrue(sandbox.persisted_sandbox_enabled(settings))
        self.assertEqual(settings.read_bytes(), before)

    def test_agent_flag_appended_only_when_configured(self):
        self.assertEqual(sandbox.build_acp_args(('acp',), ''), ('acp',))
        self.assertEqual(sandbox.build_acp_args(('acp',), 'normi'), ('acp', '--agent', 'normi'))
        self.assertEqual(sandbox.build_acp_args(('acp', '--agent', 'normi'), 'normi'), ('acp', '--agent', 'normi'))
        self.assertEqual(sandbox.extract_agent_name(('acp', '--agent', 'normi')), 'normi')
        self.assertEqual(sandbox.extract_agent_name(('acp', '--agent=normi')), 'normi')
        self.assertEqual(sandbox.strip_agent_args(('acp', '--agent', 'normi', '--process-per-session')),
                         ('acp', '--process-per-session'))
        self.assertEqual(sandbox.strip_agent_args(('acp', '--agent=normi', '--process-per-session')),
                         ('acp', '--process-per-session'))


class ExtractionTests(AgyAdapterCase):
    """MAJOR-1：run_text_task → ModelFactExtractor 的真实端到端。"""

    def config(self, scenario, **options):
        return self.configure(scenario, **options)

    async def test_run_text_task_parses_json_through_model_extractor(self):
        from nonebot_plugin_harness_acp.memory.extract import ModelFactExtractor
        config = self.config('json')
        reply = await internal_task.run_text_task(config, '摘要内容', 5)
        extractor = ModelFactExtractor(runner=_reply(reply))
        payload = await extractor.extract(summary='摘要内容', scope='qqtpc:private:1')
        self.assertEqual(payload['facts'][0]['text'], '用户喜欢蓝色')
        methods = [frame.get('method') for frame in self.frames()]
        self.assertIn('session/prompt', methods)
        self.assertIn('session/close', methods)
        self.assertNotIn('--agent', self.frames('initialize')[0].get('params', {}).get('argv', []))
        self.assertNotIn('--agent', ' '.join(sys.argv))

    async def test_run_text_task_rejects_invalid_json_reply(self):
        from nonebot_plugin_harness_acp.memory.extract import ExtractInvalidReply, ModelFactExtractor
        config = self.config('json-prose')
        reply = await internal_task.run_text_task(config, '摘要内容', 5)
        extractor = ModelFactExtractor(runner=_reply(reply))
        with self.assertRaises(ExtractInvalidReply):
            await extractor.extract(summary='摘要内容', scope='qqtpc:private:1')

    async def test_extract_model_selection_fail_closed(self):
        config = self.config('model-empty')
        with self.assertRaises(internal_task.IndependentTaskUnsupported) as caught:
            await internal_task.run_text_task(config, '摘要', 5, model='gemini-4-neon')
        self.assertEqual(caught.exception.code, 'extract_model_selection_unsupported')

    async def test_extract_unadvertised_model_rejected(self):
        config = self.config('model')
        with self.assertRaises(internal_task.IndependentTaskUnsupported) as caught:
            await internal_task.run_text_task(config, '摘要', 5, model='gemini-4-unknown')
        self.assertEqual(caught.exception.code, 'extract_model_unavailable')

    async def test_extract_uses_advertised_model_and_closes(self):
        config = self.config('json')
        reply = await internal_task.run_text_task(config, '摘要', 5, model='gemini-4-carbon')
        self.assertIn('facts', reply)
        self.assertEqual(self.frames('session/set_model')[0]['params']['modelId'], 'gemini-4-carbon')
        self.assertTrue(self.frames('session/close'))

    async def test_extract_requires_close_capability(self):
        config = self.config('no-close')
        with self.assertRaises(internal_task.IndependentTaskUnsupported) as caught:
            await internal_task.run_text_task(config, '摘要', 5)
        self.assertEqual(caught.exception.code, 'extract_close_unsupported')

    async def test_extract_factory_does_not_carry_chat_agent(self):
        """AGENT_ACP_ARGV 里带了聊天人格 --agent 也绝不进独立抽取的进程 argv。"""
        config = self.config('json', extra_argv=['--agent', 'normi'])
        candidate = internal_task.standard_candidate(config, 5)
        self.addAsyncCleanup(candidate.close)
        await candidate._connection()
        client = candidate._client
        self.assertEqual(getattr(client, '_agent', 'normi'), '')
        # 与 `_ensure_started` 完全同一条 argv 构造：--agent 缺席即真的不传给 agy。
        launched = sandbox.build_acp_args(client._effective_cli_args, client._agent)
        self.assertNotIn('--agent', launched)
        # 同一构造在聊天链路上保留人格（正对照，证明断言不是永远为真）。
        self.assertIn('--agent', sandbox.build_acp_args(('acp', '--agent', 'normi'), 'normi'))


def _reply(value):
    async def run(_prompt):
        return value
    return run


class ConfigGateTests(unittest.TestCase):
    def test_backend_and_templates(self):
        keys = {entry[0]: entry for entry in config_templates.ENV_SPEC}
        self.assertIn('AGENT_ACP_MODEL', keys)
        self.assertIn('AGENT_AUX_MODEL', keys)
        self.assertNotIn('AGENT_ACP_AGENT', keys)
        self.assertNotIn('AGENT_MEMORY_EXTRACT_MODEL', keys)
        self.assertIn('agy_stdio', ' '.join(keys['AGENT_ACP_BACKEND'][3]))
        self.assertIn('agy_stdio', ' '.join(keys['AGENT_ACP_ARGV'][3]))

    def test_config_validation_for_agy(self):
        base = dict(agent_acp_backend='agy_stdio', agent_acp_argv=['/bin/true', 'acp', '--agent', 'persona'],
                    agent_acp_cwd='/tmp')
        config = Config(**base, agent_acp_model='gemini-4-neon')
        self.assertEqual(config.agent_acp_model, 'gemini-4-neon')
        with self.assertRaisesRegex(ValueError, 'AGENT_ACP_ARGV'):
            Config(agent_acp_backend='agy_stdio', agent_acp_cwd='/tmp')
        with self.assertRaisesRegex(ValueError, 'does not use AGENT_ACP_URL'):
            Config(**base, agent_acp_url='ws://127.0.0.1:1/acp')
        # AGENT_ACP_MODEL 对全部 ACP 后端开放。
        self.assertEqual(
            Config(agent_acp_backend='standard_stdio', agent_acp_argv=['/bin/true'],
                   agent_acp_cwd='/tmp', agent_acp_model='prov/model-a').agent_acp_model,
            'prov/model-a',
        )
        self.assertEqual(
            Config(agent_acp_backend='standard', agent_acp_url='ws://127.0.0.1:1/acp',
                   agent_acp_model='model-b').agent_acp_model,
            'model-b',
        )
        self.assertEqual(Config(agent_acp_backend='standard',
                                agent_acp_url='ws://127.0.0.1:1/acp').agent_acp_cwd, '/')
        with self.assertRaisesRegex(ValueError, 'AGENT_ACP_BACKEND'):
            Config(agent_acp_argv=['/bin/true'])

    def test_config_rejects_model_without_backend(self):
        with self.assertRaisesRegex(ValueError, 'AGENT_ACP_BACKEND'):
            Config(agent_acp_model='gemini-4-neon')

    def test_config_rejects_elicitation_form_for_agy(self):
        with self.assertRaisesRegex(ValueError, 'AGENT_ACP_ELICITATION_FORM'):
            Config(agent_acp_backend='agy_stdio', agent_acp_argv=['/bin/true', 'acp'],
                   agent_acp_cwd='/tmp', agent_acp_elicitation_form=True)

    def test_config_rejects_nul_in_model(self):
        base = dict(agent_acp_backend='agy_stdio', agent_acp_argv=['/bin/true', 'acp'],
                    agent_acp_cwd='/tmp')
        with self.assertRaisesRegex(ValueError, 'NUL'):
            Config(**base, agent_acp_model='gemini\x00x')

    def test_nbmcp_tool_whitelist_matches_server_definitions(self):
        """工具白名单与 ``mcp/server.py`` 里真实 ``@mcp.tool()`` 函数名一致。"""
        from nonebot_plugin_harness_acp.core.mcp_tools import NBMCP_TOOL_NAMES
        source = Path(host_module.__file__).parents[2] / 'mcp' / 'server.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        decorated = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute) \
                            and decorator.func.attr == 'tool':
                        decorated.add(node.name)
            # 动态登记形态：``mcp.tool()(some_tool)``
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Call)
                    and isinstance(node.func.func, ast.Attribute)
                    and node.func.func.attr == 'tool'
                    and node.args and isinstance(node.args[0], ast.Name)):
                decorated.add(node.args[0].id)
        self.assertEqual(decorated, set(NBMCP_TOOL_NAMES))


class _Ns:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
