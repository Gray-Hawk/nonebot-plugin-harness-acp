"""Private wire → durable native admission → real agent/provider request."""
import asyncio
from pathlib import Path
import sys
import unittest

from hermes_constants import get_hermes_home
from hermes_state_runtime import get_session_admission, list_session_admissions
from tools.mcp_tool_discovery import discover_mcp_tools
from tools.mcp_tool_lifecycle import shutdown_mcp_servers

from test_dialect import INITIALIZE, Peer, extension, model_gateway, prompt, socket
from test_system_prompt import append


def sidecar(sid, key, text, context=None):
    wire = prompt(sid, key, text)
    if context is not None:
        wire['_meta']['nousresearch.com/turn']['hermes_context'] = context
    return wire


class ContextAdapterTest(unittest.TestCase):
    def test_native_transports_keep_stable_system_and_context_out_of_user_content(self):
        from agent.admitted_turn_extension import PROVIDER_CONTEXT
        from agent.anthropic_message_convert import convert_messages_to_anthropic
        from agent.bedrock_adapter import convert_messages_to_converse
        from agent.transports.codex import ResponsesApiTransport

        stable, context, human = 'stable session prompt', 'gateway context', 'human body'
        messages = [
            {'role': 'system', 'content': stable},
            {'role': 'system', 'content': context, PROVIDER_CONTEXT: True},
            {'role': 'user', 'content': human},
        ]
        system, turns = convert_messages_to_anthropic(messages)
        self.assertEqual(system, [{'type': 'text', 'text': stable}, {'type': 'text', 'text': context}])
        self.assertEqual(turns, [{'role': 'user', 'content': human}])
        system, turns = convert_messages_to_converse(messages)
        self.assertEqual(system, [{'text': stable}, {'text': context}])
        self.assertEqual([t for t in turns if t['role'] == 'user'], [{'role': 'user', 'content': [{'text': human}]}])
        kwargs = ResponsesApiTransport().build_kwargs('fixture', messages)
        self.assertEqual(kwargs['instructions'], stable)
        self.assertEqual(kwargs['input'], [
            {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': context}]},
            {'type': 'message', 'role': 'user', 'content': human},
        ])


class AdmittedTurnTest(unittest.IsolatedAsyncioTestCase):
    async def test_submit_control_receipt_is_emitted_after_the_matching_real_mcp_tool(self):
        tool = 'mcp__nonebot_bridge__submit_control'
        command = str(Path(__file__).with_name('mcp_control_fixture.py'))
        args = {'adapter': 'onebotv11', 'group_id': 'g1', 'reply_to': 'm:12', 'not_final': True}
        async with model_gateway(first_tool=(tool, args), runtime_config={
            'mcp_servers': {'nonebot-bridge': {'command': sys.executable, 'args': [command]}},
            'platform_toolsets': {'api_server': ['file', 'mcp-nonebot-bridge']},
            'tools': {'tool_search': {'enabled': 'off'}},
        }) as (client, authority, _, requests, _):
            try:
                self.assertIn(tool, await asyncio.to_thread(discover_mcp_tools))
                async with socket(client) as ws:
                    peer = Peer(ws)
                    init = (await peer.call('initialize', INITIALIZE))['result']
                    sid = (await peer.call('session/new', {}))['result']['sessionId']
                    wire = sidecar(sid, 'control', 'fixture human body')
                    ack = (await peer.call('_hermes/submit', wire))['result']
                    terminal = await peer.event('message.complete', 'control')
                    self.assertEqual(terminal['durableOutcome'], 'completed', terminal)
                    self.assertEqual(len(requests), 2)
                    frames = [frame['params'] for frame in peer.frames if frame.get('method') == '_hermes/event']
                    self.assertIn('tool.start', [f['type'] for f in frames],
                                  ([r['messages'][1:] for r in requests], terminal, frames))
                    start = next(f for f in frames if f['type'] == 'tool.start')
                    complete = next(f for f in frames if f['type'] == 'tool.complete')
                    controls = [frame['params'] for frame in peer.frames
                                if frame.get('params', {}).get('type') == 'submit_control']
                    self.assertEqual(len(controls), 1, peer.frames)
                    self.assertIs(extension(init)['submitControl'], True)
                    control = controls[0]
                    self.assertEqual(control['payload'], {'tool_call_id': 'fixture-tool', 'result': {
                        'ok': True, 'registered': True, 'scope': 'group', 'target_id': 'g1',
                        'domain': 'qqtpc', 'fields': ['not_final', 'reply_to'], 'ignored_fields': [],
                        'pending': 1, 'error': None, 'control': {'reply_to': 'm:12', 'not_final': True},
                    }})
                    for frame in (start, complete, control, terminal):
                        self.assertEqual((frame['sessionId'], frame['requestId'], frame['admissionId']),
                                         (sid, 'control', ack['admissionId']))
                        self.assertEqual(frame['executionGeneration'], terminal['executionGeneration'])
                    self.assertLess(start['sequence'], complete['sequence'])
                    self.assertLess(complete['sequence'], control['sequence'])
                    output = next(frame for frame in frames if frame['type'] == 'message.delta'
                                  and 'fixture reply' in frame['payload'].get('text', ''))
                    self.assertLess(control['sequence'], output['sequence'])
                    self.assertLess(output['sequence'], terminal['sequence'])
                    stream = authority.sessions[sid].event_stream
                    self.assertFalse(any(frame['type'] == 'submit_control'
                                         for frame in stream.since(stream.epoch, 0)['events']))
            finally:
                await asyncio.to_thread(shutdown_mcp_servers)

    async def test_exact_admission_projects_context_without_replaying_transient_data(self):
        human = 'fixture human body'
        facts = '（当前时间：2026-11-27 08:07）\n第1条消息 → m:42\n媒体索引 → m:42/1'
        hourly = '2026-11-27 08:00'
        notices = '<系统通知区域起始>\nfixture notice\n<系统通知区域结束>'
        closing = '\n\n请直接输出正文。'
        stable = '<decision_protocol>Fixture stable reply envelope.</decision_protocol>'
        context = {'schema': 'hermes.turn.context/1', 'request_context': facts,
                   'persisted_notices': hourly, 'notices': notices, 'closing_reminder': closing}
        nonexistent = str(get_hermes_home() / 'fixture-context-no-such-file')
        async with model_gateway(first_tool=('read_file', {'path': nonexistent})) as (
            client, authority, _, requests, _
        ):
            async with socket(client) as ws:
                peer = Peer(ws)
                init = (await peer.call('initialize', INITIALIZE))['result']
                sid = (await peer.call('session/new', append(stable)))['result']['sessionId']
                request = sidecar(sid, 'with-context', human, context)
                reply = await peer.call('_hermes/submit', request)
                self.assertIn('result', reply)
                aid = reply['result']['admissionId']
                capability = extension(init)
                self.assertIs(capability['hermesContext'], True)
                self.assertNotIn('submitControl', capability)  # no NB MCP connection in this profile
                event = await peer.event('message.complete', 'with-context')
                self.assertEqual((event['admissionId'], event['durableOutcome']), (aid, 'completed'))
                row = get_session_admission(authority.db, admission_id=aid)
                self.assertEqual((row['principal_id'], row['target_session_id'], row['generation']),
                                 ('hermes-acp-dialect', sid, event['executionGeneration']))
                self.assertEqual(row['payload']['text'], human)
                self.assertEqual(row['payload']['turn_extension_v1'], context)
                self.assertEqual((await peer.call('_hermes/submit', request))['result']['admissionId'], aid)
                conflict = await peer.call('_hermes/submit', sidecar(sid, 'with-context', human, {
                    **context, 'request_context': 'different context',
                }))
                self.assertEqual(conflict['error']['data']['reason'], 'admission_conflict')
                self.assertEqual(len(requests), 2, 'expected only the initial call and real tool follow-up')

                def users(req):
                    return [row['content'] for row in req['messages'] if row['role'] == 'user']

                def context_rows(req):
                    return '\n'.join(row['content'] for row in req['messages'][1:]
                                     if row['role'] in ('system', 'developer'))

                self.assertEqual(users(requests[0]), [human])
                self.assertEqual(users(requests[1]), [human])
                self.assertIn(stable, requests[0]['messages'][0]['content'])
                self.assertEqual(requests[0]['messages'][0], requests[1]['messages'][0])
                self.assertIn('第1条消息', context_rows(requests[0]))
                self.assertIn('fixture notice', context_rows(requests[0]))
                self.assertIn(closing.strip(), context_rows(requests[0]))
                self.assertIn('第1条消息', context_rows(requests[1]))
                self.assertIn(closing.strip(), context_rows(requests[1]))
                self.assertNotIn('fixture notice', str(requests[1]['messages']))
                malformed = sidecar(sid, 'bad', human, {**context, 'unknown': 'forged'})
                self.assertEqual((await peer.call('_hermes/submit', malformed))['error']['code'], -32602)
                self.assertEqual(len(list_session_admissions(authority.db, session_id=sid, pending_only=False)), 1)

            # Fresh socket and exact retry cannot replay any transient bytes.
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                self.assertIn('result', await peer.call('session/resume', {'sessionId': sid}))
                self.assertEqual((await peer.call('_hermes/submit', request))['result']['admissionId'], aid)
                # Re-sending the same hourly notice on a later turn must not duplicate it.
                second = await peer.call('_hermes/submit', sidecar(sid, 'next', human, {
                    'schema': context['schema'], 'persisted_notices': hourly,
                }))
                self.assertIn('result', second)
                self.assertEqual((await peer.event('message.complete', 'next'))['durableOutcome'], 'completed')
                self.assertEqual(len(requests), 3)
                self.assertEqual(users(requests[2]), [human, human])
                self.assertEqual(requests[0]['messages'][0], requests[2]['messages'][0])
                for req in requests:
                    self.assertIn('History notice', context_rows(req))
                    self.assertEqual(context_rows(req).count(hourly), 1)
                for transient in ('第1条消息', 'fixture notice', closing.strip()):
                    self.assertNotIn(transient, str(requests[2]['messages']))
                user_rows = [row for row in authority.db.get_messages(sid) if row['role'] == 'user']
                self.assertEqual([row['platform_message_id'] for row in user_rows], [aid, second['result']['admissionId']])
                self.assertEqual([row['content'] for row in user_rows], [human, human])
                self.assertEqual([row.get('api_content') for row in user_rows], [None, None])
                self.assertIn(hourly, str(user_rows[0]['display_metadata']))
                self.assertNotIn(hourly, str(user_rows[1].get('display_metadata')))
