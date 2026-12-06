"""NB public summary ingestion and its real ACP client, with an isolated peer."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from tests.test_acp_v2_wire import answer, handshake, peer, receive, update
from nonebot_plugin_harness_acp import config
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.memory.extract import build_extract_runner, ExtractTimeout, ExtractUnavailable
from nonebot_plugin_harness_acp.memory.service import MemoryService, MemoryServiceConfig
from nonebot_plugin_harness_acp.memory.ingest import SummaryPage, SummaryPageItem
from tests.test_memory_extract_runner import _Embedding, _Index

SCOPE = 'qqtpc:group:7'
MARKER = 'Blue beacon FISH-682-PORT'


class SummarySource:
    async def fetch(self, *, session_key, after_id, limit):
        if after_id < 1:
            return SummaryPage((SummaryPageItem(1, session_key, f'm:17 {MARKER}'),), next_after_id=1)
        return SummaryPage(next_after_id=after_id)


class MemoryExtractEntryTests(unittest.IsolatedAsyncioTestCase):
    async def test_v1_preflight_skips_before_new_but_chat_still_works(self):
        from tests.test_acp_v1_stdio import PEER
        from nonebot_plugin_harness_acp.core.acp.internal_task import standard_candidate

        for scenario, model, reason in (('minimal', '', 'extract_close_unsupported'),
                                        ('normal', 'fixture-model', 'extract_model_selection_unsupported')):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / 'wire.ndjson'
                cfg = Config(agent_acp_backend='standard_stdio', agent_acp_cwd=tmp,
                             agent_acp_argv=[sys.executable, '-B', str(PEER), scenario, str(trace)])
                with patch.object(config, 'plugin_config', cfg):
                    with self.assertRaises(ExtractUnavailable) as caught:
                        await build_extract_runner(model=model, timeout=2)('summary')
                methods = [frame.get('method') for lane, frame in map(json.loads, trace.read_text().splitlines())
                           if lane == 'client']
                self.assertEqual(methods, ['initialize', 'initialize'])
                self.assertEqual(caught.exception.code, reason)
                candidate = standard_candidate(cfg, 2)
                try:
                    self.assertEqual(await candidate.chat(session_key='chat', content='hi', system_prompt='',
                                                         idempotency_key='human-fixture'), ('你好', []))
                finally:
                    await candidate.close()

    async def test_timeout_cancels_active_prompt_and_confirms_remote_close(self):
        methods = []

        async def agent(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 'task'})
            prompt = await ws.receive_json(timeout=2)
            self.assertEqual(prompt['method'], 'session/prompt')
            await answer(ws, prompt, {'messageId': 'machine'})
            await update(ws, 'task', 'state_update', state='running')
            for method in ('session/cancel', 'session/close'):
                request = await receive(ws, method, {'sessionId': 'task'})
                methods.append(method)
                if 'id' in request:
                    await answer(ws, request, {})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(agent) as url:
            cfg = Config(agent_acp_backend='standard', agent_acp_url=url, agent_acp_cwd='/workspace')
            # Python 3.10 does not provide asyncio.timeout.
            from nonebot_plugin_harness_acp.memory import extract
            with patch.object(config, 'plugin_config', cfg), \
                    patch.object(extract, 'asyncio', SimpleNamespace(wait_for=asyncio.wait_for, TimeoutError=asyncio.TimeoutError)):
                with self.assertRaises(ExtractTimeout):
                    await build_extract_runner(timeout=0.20)('summary')
        self.assertEqual(methods, ['session/cancel', 'session/close'])

    async def test_public_ingest_commits_fact_via_a_separate_acp_session(self):
        calls = []
        async def agent(ws):
            await handshake(ws)
            new = await receive(ws, 'session/new', {'cwd': '/workspace'})
            option = {'category': 'model', 'type': 'select', 'configId': 'model', 'currentValue': 'default',
                      'options': [{'value': 'default'}, {'value': 'fixture-model'}]}
            await answer(ws, new, {'sessionId': 'internal-task', 'configOptions': [option]})
            select = await receive(ws, 'session/set_config_option', {'sessionId': 'internal-task',
                                   'configId': 'model', 'type': 'id', 'value': 'fixture-model'})
            await answer(ws, select, {'configOptions': [dict(option, currentValue='fixture-model')]})
            request = await ws.receive_json(timeout=2)
            self.assertEqual(request['method'], 'session/prompt')
            self.assertEqual(request['params']['sessionId'], 'internal-task')
            self.assertNotIn('_meta', request['params'])
            self.assertIn(MARKER, request['params']['prompt'][-1]['text'])
            self.assertIn('m:17', request['params']['prompt'][-1]['text'])
            calls.append(request)
            await answer(ws, request, {'messageId': 'machine-input'})
            await update(ws, 'internal-task', 'state_update', state='running')
            draft = json.dumps({'facts': [{'text': MARKER, 'kind': 'decision', 'subject_id': None,
                                          'confidence': 0.95, 'sources': ['m:17']}]})
            await update(ws, 'internal-task', 'agent_message', messageId='answer', content=[{'type':'text','text':draft}])
            await update(ws, 'internal-task', 'state_update', state='idle', stopReason='end_turn')
            await answer(ws, await receive(ws, 'session/close', {'sessionId': 'internal-task'}), {})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        with tempfile.TemporaryDirectory() as tmp:
            svc = MemoryService(index=_Index(), embedding=_Embedding())
            async with peer(agent) as url:
                cfg = Config(agent_acp_backend='standard', agent_acp_url=url, agent_acp_cwd='/workspace',
                             agent_api_timeout=2, agent_memory_enabled=True)
                with patch.object(config, 'plugin_config', cfg):
                    try:
                        await svc.start(MemoryServiceConfig(enabled=True, data_dir=Path(tmp), admin_enabled=False,
                                                           extract_model='fixture-model'),
                                        extract_runner_factory=build_extract_runner)
                        await svc.ingest_session('im-chat', logical_scope=SCOPE, source=SummarySource())
                        status = await svc.status()
                        self.assertEqual(status['facts']['active'], 1, status)
                        await svc.ingest_session('im-chat', logical_scope=SCOPE, source=SummarySource())
                        self.assertEqual(len(calls), 1)
                    finally:
                        await svc.stop()
