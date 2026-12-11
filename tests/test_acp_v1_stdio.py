"""ACP standard connector tests through real subprocess pipes."""
import asyncio
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.config import Config
from nonebot_plugin_harness_acp.core.acp.host import ProductionHost
from nonebot_plugin_harness_acp.core.acp.rpc import ACPError
from nonebot_plugin_harness_acp.core.acp.v2 import V2Client
from nonebot_plugin_harness_acp.core.acp.candidate import CandidateFailed, CandidateInterrupted, CandidateRefusal
from tests import test_acp_host_handlers as handler_fixture
from tests.test_acp_production_host import native_deliveries
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger

PEER = Path(__file__).parent / 'fixtures' / 'acp_v1_peer.py'


class StdioTests(unittest.IsolatedAsyncioTestCase):
    def configure(self, scenario, **options):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.trace = workspace / 'wire.ndjson'
        return Config(agent_acp_backend='standard_stdio',
                      agent_acp_argv=[sys.executable, '-B', str(PEER), scenario, str(self.trace)],
                      agent_acp_cwd=str(workspace), agent_api_timeout=2, **options)

    def host(self, scenario, **options):
        host = ProductionHost(self.configure(scenario, **options))
        self.addAsyncCleanup(host.close)
        return host

    def frames(self, direction='client'):
        return [frame for source, frame in map(json.loads, self.trace.read_text().splitlines()) if source == direction]

    def methods(self):
        return [frame['method'] for frame in self.frames() if 'method' in frame]

    def versions(self):
        return [f['params']['protocolVersion'] for f in self.frames() if f.get('method') == 'initialize']

    async def chat(self, host, **overrides):
        return await host.candidate.chat(**(dict(session_key='local', content='hi', system_prompt='',
                                                 idempotency_key='local-only') | overrides))

    async def test_legacy_selection_reconnects_with_v1_capabilities_before_session(self):
        host = self.host('minimal')
        self.assertTrue(await host.health_check())
        observed = []
        self.assertEqual(await self.chat(host, on_completed=lambda *args: observed.append(args)), ('你好', []))
        self.assertEqual(self.methods(), ['initialize', 'initialize', 'session/new', 'session/prompt'])
        self.assertEqual(self.versions(), [2, 1])
        hello = self.frames()[1]['params']
        self.assertEqual(hello['clientInfo']['name'], 'nonebot-acp-client')
        self.assertNotIn('terminal', hello['clientCapabilities'])
        self.assertNotIn('fs', hello['clientCapabilities'])
        self.assertEqual(observed, [('s1', {'stopReason': 'end_turn'}, None, None)])

    async def test_production_v1_appends_memory_after_original_multimodal_blocks(self):
        host = self.host('minimal')
        tracker = DeliveryLedger(Path(self.trace).with_name('runs.sqlite'))
        self.addCleanup(tracker.close)
        human = [{'type': 'text', 'text': 'hi'},
                 {'type': 'resource_link', 'uri': 'file:///not-read', 'name': 'reference'}]
        header = '【记忆参考】以下为既往记录，仅在相关时参考：'
        for memory in ('fixture A', '', ' \n\t ', f'\n{header}\nfixture B\n'):
            result = await host.chat(
                tracker=tracker, session_key='local', content=human,
                prompt_blocks=[{'type': 'text', 'text': 'policy'}], scope=dict(adapter='milky', is_private=True, user_id='1', group_id=None,
                                         bot_self_id='9', expect_structured=False, delivery_generation=0,
                                         source_event_id=None), approval_callback=None, activity_callback=None,
                memory_block=memory,
            )
            self.assertEqual(result.raw_text, '你好')
        prompts = [f['params'] for f in self.frames() if f.get('method') == 'session/prompt']
        route = {'type': 'text', 'text': '\n\nMessage Context:\nPlatform: milky\nChat Type: Private\nUser ID: 1\n\n'}
        self.assertEqual(prompts, [{'sessionId': 's1', 'prompt': [*human, route, *extra]} for extra in (
            [{'type': 'text', 'text': f'\n\n{header}\nfixture A\n\n'}],
            [], [], [{'type': 'text', 'text': f'\n\n{header}\nfixture B\n\n'}],
        )])
        self.assertEqual(self.versions(), [2, 1])

    async def test_v2_acceptance_uses_existing_v2_adapter(self):
        host = self.host('v2')
        self.assertIs(type(await host.candidate._connection()), V2Client)
        self.assertEqual(await self.chat(host), ('v2 reply', []))
        self.assertEqual(self.versions(), [2])
        requests = [f for f in self.frames() if 'method' in f]
        self.assertEqual(len({f['id'] for f in requests}), len(requests))

    async def test_beta4_stdio_negotiates_standard_system_prompt(self):
        host = self.host('v2-system-prompt')
        wire = await host.candidate._connection()
        self.assertTrue(wire.supports_system_prompt)
        self.assertEqual(await self.chat(host, system_prompt='client system fixture'), ('v2 reply', []))
        setup, = [f['params'] for f in self.frames() if f.get('method') == 'session/new']
        self.assertEqual(setup['systemPrompt'], {'mode': 'append', 'content': [{'type': 'text', 'text': 'client system fixture'}]})
        self.assertNotIn('_meta', setup)

    async def test_v2_failure_does_not_renegotiate_or_replay(self):
        for scenario in ('v2-error', 'v2-eof'):
            with self.subTest(scenario=scenario):
                host = self.host(scenario)
                with self.assertRaises(ACPError):
                    await self.chat(host)
                self.assertEqual(self.methods(), ['initialize', 'session/new', 'session/prompt'])
                self.assertEqual(self.versions(), [2])

    async def test_malformed_or_unspecific_initialize_fails_closed(self):
        for scenario in ('bad-version', 'bad-v1-shape', 'duplicate-version', 'initialization-error'):
            with self.subTest(scenario=scenario):
                self.assertFalse(await self.host(scenario).health_check())
                self.assertEqual(self.methods(), ['initialize'])

    def observe_v2(self, scenario):
        host = self.host(scenario)
        seen = []
        original = host.candidate._update

        def observe(sid, event):
            seen.append(event)
            original(sid, event)

        host.candidate._update = observe
        return host, seen

    async def test_v2_missing_foreground_is_not_repaired_for_known_peer(self):
        host, seen = self.observe_v2('v2-missing-foreground-known-identity')
        completed = []
        with self.assertRaisesRegex(ACPError, 'foreground completion timed out'):
            await self.chat(host, on_completed=lambda *args: completed.append(args))
        raw = [f['params']['update'] for f in self.frames('agent') if f.get('method') == 'session/update']
        self.assertEqual([u['state'] for u in raw if 'state' in u], ['idle'])
        self.assertEqual([u['state'] for u in seen if 'state' in u], ['idle'])
        self.assertEqual(completed, [])
        self.assertEqual(self.versions(), [2])
        self.assertEqual(self.methods().count('session/prompt'), 1)

    async def test_v2_real_activity_precedes_body(self):
        for suffix, expected in (
            ('native', ['running', 'agent_message_chunk', 'agent_message_chunk', 'idle']),
            ('required', ['requires_action', 'running', 'agent_message_chunk', 'agent_message_chunk', 'idle']),
        ):
            with self.subTest(suffix=suffix):
                host, seen = self.observe_v2('v2-' + suffix)
                complete = []
                self.assertEqual(await self.chat(host, on_completed=lambda *args: complete.append(args)), ('v2 reply', []))
                self.assertEqual([u.get('state', u['sessionUpdate']) for u in seen if u['sessionUpdate'] != 'user_message'], expected)
                states = [u for u in seen if u.get('state') == 'running']
                self.assertEqual('background' in states[0], suffix == 'native')
                self.assertEqual(len(complete), 1)
                self.assertEqual(self.versions(), [2])

    async def test_v2_no_inference_from_empty_or_unowned_lanes(self):
        for scenario in ('v2-empty', 'v2-no-receipt', 'v2-mismatch', 'v2-background', 'v2-early-output', 'v2-strict-missing'):
            with self.subTest(scenario=scenario):
                host, seen = self.observe_v2(scenario)
                with self.assertRaises(ACPError):
                    await self.chat(host)
                self.assertNotIn('running', [u.get('state') for u in seen])
                self.assertEqual(self.versions(), [2])
                self.assertEqual(self.methods().count('session/prompt'), 1)

    async def test_v2_cancel_uses_real_idle_and_does_not_deliver_partial(self):
        host, seen = self.observe_v2('v2-cancel')
        active = asyncio.Event()
        complete = []
        task = asyncio.create_task(self.chat(host, activity_callback=active.set, on_completed=lambda *a: complete.append(a)))
        try:
            await asyncio.wait_for(active.wait(), 2)
            self.assertTrue(await host.candidate.cancel_current('local'))
            with self.assertRaises(CandidateInterrupted):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual([u.get('state') for u in seen if 'state' in u], ['running', 'idle'])
        self.assertEqual(seen[-1]['stopReason'], 'cancelled')
        self.assertEqual(complete, [])
        self.assertEqual(self.methods().count('session/cancel'), 1)
        self.assertEqual(self.versions(), [2])

    async def test_v2_accepted_execution_error_stays_error_without_retry(self):
        host, seen = self.observe_v2('v2-idle-error')
        with self.assertRaises(CandidateFailed):
            await self.chat(host)
        self.assertEqual([u.get('state') for u in seen if 'state' in u], ['running', 'idle'])
        self.assertEqual(seen[-1]['error'], {'code': -32603, 'message': 'execution error'})
        self.assertEqual(self.methods(), ['initialize', 'session/new', 'session/prompt'])

    async def test_permission_before_agent_echo_snapshots_tool(self):
        host = self.host('permission')
        async def approve(notice):
            self.assertIn('fixture operation', notice['command'])
            self.assertFalse(host.respond(notice['run_id'], 'another-token', 'once')[0])
            self.assertTrue(host.respond(notice['run_id'], notice['request_id'], 'once')[0])
        self.assertEqual(await self.chat(host, approval_callback=approve), ('许可结案', []))
        replies = [f for f in self.frames() if 'result' in f]
        self.assertEqual(replies[0]['result'], {'outcome': {'outcome': 'selected', 'optionId': 'oa'}})

    async def test_v1_null_reverse_id_is_not_a_notification(self):
        host = self.host('permission-null')
        self.assertEqual(await self.chat(host), ('许可结案', []))
        reply, = [f for f in self.frames() if f.get('id', 'absent') is None]
        self.assertEqual(reply['result'], {'outcome': {'outcome': 'cancelled'}})

    async def test_clear_cancels_only_live_sid_and_never_deletes(self):
        host = self.host('hold')
        updated = asyncio.Event()
        task = asyncio.create_task(self.chat(host, activity_callback=updated.set))
        await asyncio.wait_for(updated.wait(), 3)
        self.assertTrue(await host.candidate.clear_session('local', cancel=True))
        with self.assertRaises(CandidateInterrupted):
            await task
        self.assertEqual(self.methods()[-2:], ['session/cancel', 'session/close'])

    async def test_clear_unadvertised_close_rotates_locally(self):
        host = self.host('minimal')
        await self.chat(host)
        self.assertFalse(await host.candidate.clear_session('local', cancel=True))
        await self.chat(host)
        self.assertEqual(self.methods().count('session/new'), 2)
        self.assertNotIn('session/close', self.methods())
        self.assertNotIn('session/delete', self.methods())

    async def test_load_history_is_not_delivered(self):
        host = self.host('load-only')
        wire = await host.candidate._connection()
        host.candidate._session_ids['local'] = 'saved'
        self.assertEqual(await self.chat(host), ('你好', []))
        row = await wire.list_sessions(cwd='/tmp', cursor='here')
        self.assertEqual(row['nextCursor'], 'more')
        self.assertIn('session/load', self.methods())
        self.assertNotIn('session/resume', self.methods())

    async def test_prompt_timeout_keeps_session_unknown_without_replay(self):
        host = self.host('timeout')
        with self.assertRaises(ACPError):
            await self.chat(host)
        with self.assertRaises(CandidateRefusal):
            await self.chat(host)
        # A list request is a pipe barrier, independent of the timed out session.
        await (await host.candidate._connection()).list_sessions()
        self.assertEqual(self.methods().count('session/prompt'), 1)
        self.assertEqual(self.methods().count('session/cancel'), 1)

    async def test_dead_process_reconnect_allows_new_message_resume_without_replay(self):
        host = self.host('crash-first')
        with self.assertRaises(ACPError):
            await self.chat(host, content='旧消息')
        first = host.candidate._client
        sid = host.candidate._session_ids.get('local')
        self.assertTrue(first.disconnected)
        self.assertIn(sid, first._uncertain)
        text, _images = await self.chat(host, content='新消息')
        second = host.candidate._client
        self.assertIsNot(first, second)
        self.assertEqual(text, '重连后收到:新消息')
        prompts = [f['params']['prompt'][0]['text'] for f in self.frames() if f.get('method') == 'session/prompt']
        self.assertEqual(prompts, ['旧消息', '新消息'])
        self.assertIn('session/resume', self.methods())

    async def test_form_is_not_advertised_and_is_rejected_without_opt_in(self):
        host = self.host('form-off')
        await self.chat(host, approval_callback=lambda _: self.fail('Unadvertised form must not notify'))
        self.assertNotIn('elicitation', self.frames()[1]['params']['clientCapabilities'])
        reply, = [f for f in self.frames() if 'error' in f]
        self.assertEqual(reply['error']['code'], -32601)

    async def test_form_accepts_only_schema_valid_answer_for_exact_token(self):
        host = self.host('form-on', agent_acp_elicitation_form=True)
        async def clarify(notice):
            token = notice['request_id']
            self.assertIn('Choose a color', notice['command'])
            self.assertFalse(host.respond(token, token, 'answer {"color":"bogus"}')[0])
            self.assertFalse(host.respond(token, token, 'answer {"color":"red","score":1e999}')[0])
            self.assertFalse(host.respond(token, 'old-token', 'answer {"color":"red"}')[0])
            self.assertTrue(host.respond(token, token, 'answer {"color":"red", "note":"with spaces"}')[0])
        await self.chat(host, approval_callback=clarify)
        self.assertEqual(self.frames()[1]['params']['clientCapabilities']['elicitation'], {'form': {}})
        reply, = [f for f in self.frames() if 'result' in f]
        self.assertEqual(reply['result'], {'action': 'accept', 'content': {'color': 'red', 'note': 'with spaces'}})

    async def test_standard_updates_are_observed_without_tool_thought_or_path_execution(self):
        host = self.host('standard-updates')
        content = [{'type': 'resource_link', 'uri': 'file:///not-read', 'name': 'reference'}]
        raw, images = await self.chat(host, content=content)
        self.assertEqual(raw, 'one\n\ntwo\n\nreference: file:///not-read')
        self.assertEqual(images, [])
        wire = await host.candidate._connection()
        s = wire.sessions['s1']
        self.assertEqual(s.usage['used'], 40)
        self.assertEqual(s.plan['entries'][0]['content'], 'check')
        self.assertEqual(s.tools['t']['status'], 'completed')
        self.assertEqual(self.frames()[-1]['params']['prompt'], content)

    async def test_all_non_success_stop_reasons_never_publish_partial_body(self):
        for stop in ('max_tokens', 'max_turn_requests', 'refusal', 'cancelled', 'unknown-stop'):
            with self.subTest(stop=stop):
                host = self.host('stop-' + stop)
                with self.assertRaises(ACPError):
                    await self.chat(host, on_completed=lambda *_: self.fail('not a completed reply'))
                self.assertEqual(self.methods().count('session/prompt'), 1)


class IMTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await handler_fixture.HostHandlerTests.asyncSetUp(self)

    def _configure(self, scenario, **options):
        conf = StdioTests.configure(self, scenario, **options)
        fixture = handler_fixture
        for module in (fixture.config, fixture.client, fixture.turns, fixture.mcp_server):
            self.stack.enter_context(patch.object(module, 'plugin_config', conf))

    async def _check(self, scenario, private, text, media_count):
        self._configure(scenario)
        result = await handler_fixture.HostHandlerTests._run(self, is_private=private)
        self.assertFalse(result.parse_failed)
        self.assertEqual(len(self.sent), 1)
        reopened = DeliveryLedger(self.db)
        try:
            row, = native_deliveries(self.db, reopened)
            self.assertIsNone(row['admission_id'])
            self.assertIsNone(row['prompt_id'])
            self.assertIsNone(row['execution_generation'])
            unit, = json.loads(row['plan_json'])['units']
            self.assertEqual(unit['cleaned_text'], text)
            self.assertEqual(len(unit['media_urls']), media_count)
            with sqlite3.connect(self.db) as conn:
                components = conn.execute('SELECT kind,state FROM outbound_components ORDER BY kind').fetchall()
            # The platform receipt is also recorded for a media-only history row.
            self.assertEqual(components, [('history', 'sent'), ('primary', 'sent')])
        finally:
            reopened.close()

    async def test_private_text_and_image(self):
        await self._check('multimedia', True, '看图', 1)

    async def test_addressed_group_image_only(self):
        await self._check('image-only', False, '', 1)

    async def test_group_plain_text_without_admission(self):
        await self._check('minimal', False, '你好', 0)

    async def test_im_form_answer_routes_exact_token_and_preserves_json_spaces(self):
        self._configure('form-on', agent_acp_elicitation_form=True)
        f = handler_fixture
        notices = asyncio.Queue()

        async def notify(_bot, **kwargs):
            notices.put_nowait(kwargs['text'])

        target = f.commands.alconna.Target('55', private=True)
        with patch.object(f.feedback, 'load_user_lists', return_value=SimpleNamespace(admin_users={'onebotv11:55'})), \
             patch.object(f.approvals.qqtpc_api, 'send_private_text', side_effect=notify), \
             patch.object(f.commands.alconna, 'get_target', return_value=target), \
             patch.object(f.commands, 'check_isolation', return_value=True), \
             patch.object(f.commands, '_is_admin', return_value=True):
            task = asyncio.create_task(f.HostHandlerTests._run(self, is_private=True))
            try:
                notice = await asyncio.wait_for(notices.get(), 3)
                entry, = f.approvals._pending.values()
                self.assertIn(f'answer {entry.request_id} <JSON 对象>', notice)
                raw = (f'{f.commands._display_cmd("approve")} answer {entry.request_id} '
                       '{"color":"blue", "note":"contains spaces"}')
                await f.commands.handle_approve(self.bot, SimpleNamespace(get_user_id=lambda: '55',
                                                get_plaintext=lambda: raw), None)
                result = await task
                self.assertFalse(result.parse_failed)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        responses = [frame for direction, frame in map(json.loads, self.trace.read_text().splitlines())
                     if direction == 'client' and 'result' in frame]
        response, = responses
        self.assertEqual(response['result'], {'action': 'accept', 'content': {'color': 'blue', 'note': 'contains spaces'}})
        self.assertEqual(len(self.sent), 1)
        self.assertNotIn('contains spaces', self.sent[0][1])
