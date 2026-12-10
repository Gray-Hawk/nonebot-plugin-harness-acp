"""Minimal standard-capability regressions on the real 1.0 runtime.

``systemPrompt`` (append through ``session/new``), ``clarify``/approval (the native control
plane, and the model's own tool calls, round-tripped through ``elicitation/create`` and
``session/request_permission``) and the session ``mcp`` capability (a real stdio server whose
tool reaches the model's request). The fixtures are configured the way the runtime really
routes it: an ``acp`` source session whose toolsets include ``clarify``/``file`` and a client
that declares form elicitation.
"""
import asyncio
import json
import os
import pathlib
import sys
import unittest

from ._harness import MODEL_KEY, Peer, admissions, is_update, runtime, socket, until, user_rows, wait_idle
from .test_standard_insertion import open_session

INIT = {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {}}
INIT_FORM = {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'},
             'capabilities': {'elicitation': {'form': {}}}}
# The editor session's own toolsets: the clarify tool and the file tools this test drives.
EDITOR_TOOLSETS = {'platform_toolsets': {'acp': ['clarify', 'file'], 'api_server': ['clarify', 'file']}}


def prompt(sid, key, text):
    return {'sessionId': sid, 'idempotencyKey': key, 'prompt': [{'type': 'text', 'text': text}]}


def completion(message, finish='stop'):
    return {'id': 'fixture', 'object': 'chat.completion', 'model': 'fixture',
            'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 40, 'completion_tokens': 5, 'total_tokens': 45}}


def tool_reply(call_id, name, arguments):
    return completion({'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': call_id, 'type': 'function',
         'function': {'name': name, 'arguments': json.dumps(arguments)}}]}, finish='tool_calls')


def text_reply(text='done'):
    return completion({'role': 'assistant', 'content': text})


def scripted(*replies):
    """A model whose successive calls answer from *replies* in order (the last one repeats)."""
    remaining = list(replies)

    def reply(_body):
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]
    return reply


class Capabilities(unittest.IsolatedAsyncioTestCase):
    async def test_system_prompt_append_from_session_new_reaches_the_model(self):
        async with runtime() as (client, authority, requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                init = await peer.call('initialize', INIT)
                self.assertIn('systemPrompt', init['result']['capabilities']['session'], init)
                reply = await peer.call('session/new', {
                    'cwd': '/tmp', 'mcpServers': [],
                    'systemPrompt': {'mode': 'append', 'content': [
                        {'type': 'text', 'text': 'SESSION APPEND MARKER'}]}})
                self.assertIn('result', reply, reply)
                sid = reply['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-sp', 'hello with a prompt'))
                self.assertIn('result', sent, sent)
                await wait_idle(peer)
                for _ in range(250):
                    if requests:
                        break
                    await asyncio.sleep(0.02)
                self.assertTrue(requests, 'the model was never called')
                body = json.dumps(requests[0].get('messages') or [], ensure_ascii=False)
                self.assertIn('SESSION APPEND MARKER', body)
                self.assertIn('hello with a prompt', body)
            self.assertEqual([row.content for row in user_rows(store, sid)], ['hello with a prompt'])

    async def test_clarify_control_surfaces_as_elicitation_and_answers_back(self):
        # The clarify control plane of a running 1.0 turn, projected to the /acp connection and
        # answered back through the transport: authority.register_clarify -> clarify.request ->
        # elicitation/create -> client accept -> native.respond -> the pending entry resolves.
        from approval import clarify_gateway

        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                # The client must declare form elicitation: that is the capability under test.
                init = await peer.call('initialize', INIT_FORM)
                self.assertIn('result', init, init)
                sid = (await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []}))['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-clarify', 'Ask me a question'))
                self.assertIn('result', sent, sent)
                aid = sent['result']['messageId']
                await until(lambda: bool(requests))
                row = [item for item in admissions(store, sid) if item['admission_id'] == aid][0]
                generation = store.sessions.get(sid).as_session_row()['runtime_generation']
                entry = clarify_gateway.register('clarify-r27', sid, 'Fixture color?', ['red', 'green'])
                authority.register_clarify(sid, generation, entry, timeout_s=30)
                elicitation = await peer.wait(lambda frame: frame.get('method') == 'elicitation/create',
                                              timeout=20)
                params = elicitation['params']
                self.assertEqual(params['sessionId'], sid)
                self.assertEqual(params['mode'], 'form')
                self.assertEqual(params['message'], 'Fixture color?')
                self.assertEqual(params['requestedSchema']['properties']['answer'],
                                 {'type': 'string', 'enum': ['red', 'green']})
                await ws.send_json({'jsonrpc': '2.0', 'id': elicitation['id'],
                                    'result': {'action': 'accept', 'content': {'answer': 'green'}}})
                await until(lambda: entry.event.is_set(), timeout=20)
                self.assertEqual(entry.response, 'green')
                release.set()
                await wait_idle(peer, timeout=30)
            self.assertEqual(len(requests), 1)

    async def test_approval_control_surfaces_as_request_permission(self):
        # The same control plane for an approval prompt: authority.register_approval ->
        # approval.request -> session/request_permission with standard options -> client
        # answer -> native.respond consumes the pending control. The gate queue itself is not
        # entered (no agent thread is blocked here), so the answer resolves as already-settled.
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-approval', 'approve something'))
                self.assertIn('result', sent, sent)
                await until(lambda: bool(requests))
                generation = store.sessions.get(sid).as_session_row()['runtime_generation']
                authority.register_approval(sid, generation, sid, {
                    'request_id': 'approval-r27', 'command': 'rm -rf /tmp/r27-target',
                    'description': 'delete the target directory', 'allow_session': False,
                    'allow_permanent': False})
                request = await peer.wait(lambda frame: frame.get('method') == 'session/request_permission',
                                          timeout=20)
                params = request['params']
                self.assertEqual(params['sessionId'], sid)
                self.assertEqual(params['title'], 'delete the target directory')
                self.assertEqual(params['description'], 'rm -rf /tmp/r27-target')
                self.assertEqual([option['optionId'] for option in params['options']], ['once', 'deny'])
                self.assertEqual([option['kind'] for option in params['options']],
                                 ['allow_once', 'reject_once'])
                await ws.send_json({'jsonrpc': '2.0', 'id': request['id'],
                                    'result': {'outcome': {'outcome': 'selected', 'optionId': 'once'}}})
                await asyncio.sleep(0.5)
                release.set()
                await wait_idle(peer, timeout=30)

    async def test_clarify_tool_call_round_trips_through_elicitation(self):
        # The same control plane driven by the model's own clarify tool: the tool call blocks
        # the turn, the request surfaces as an elicitation, the accepted answer reaches the
        # tool result, and the model's next request carries it.
        questions = {'questions': [{'question': 'Fixture color?', 'choices': ['red', 'green']}]}
        async with runtime(config=EDITOR_TOOLSETS,
                           model_reply=scripted(tool_reply('call-clarify', 'clarify', questions),
                                                text_reply())) as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INIT_FORM)
                sid = (await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []}))['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-clarify-tool', 'Ask me'))
                self.assertIn('result', sent, sent)
                elicitation = await peer.wait(lambda frame: frame.get('method') == 'elicitation/create',
                                              timeout=25)
                params = elicitation['params']
                self.assertEqual(params['sessionId'], sid)
                self.assertEqual(params['mode'], 'form')
                answer = params['requestedSchema']['properties']['answer']
                self.assertEqual(len(answer['enum']), 2, params)
                self.assertIn('red', answer['enum'][0])
                self.assertEqual(answer['enum'][1], 'green')
                await ws.send_json({'jsonrpc': '2.0', 'id': elicitation['id'],
                                    'result': {'action': 'accept', 'content': {'answer': 'green'}}})
                await wait_idle(peer, timeout=30)
            await until(lambda: len(requests) >= 2, timeout=20)
            # The tool result the model sees on its second call is the accepted answer.
            tool_messages = [m for m in requests[1].get('messages') or [] if m.get('role') == 'tool']
            self.assertTrue(tool_messages, requests[1].get('messages'))
            result = json.loads(tool_messages[-1]['content'])
            self.assertEqual(result['responses'][0]['user_response'], 'green')
            self.assertEqual(result['responses'][0]['status'], 'answered')

    async def test_approval_gate_blocks_a_real_edit_until_answered(self):
        # A real approval gate: the model's write_file needs one-use consent, the request
        # surfaces as session/request_permission, "once" lets the edit through, and a denied
        # second edit never touches the disk.
        approved = pathlib.Path(os.environ.get('TMPDIR', '/tmp')) / 'r27-approved.txt'
        denied = pathlib.Path(os.environ.get('TMPDIR', '/tmp')) / 'r27-denied.txt'
        for stale in (approved, denied):
            stale.unlink(missing_ok=True)
        writes = [tool_reply('call-approve', 'write_file', {'path': str(approved), 'content': 'approved'}),
                  text_reply(),
                  tool_reply('call-deny', 'write_file', {'path': str(denied), 'content': 'denied'}),
                  text_reply()]
        async with runtime(config=EDITOR_TOOLSETS, model_reply=scripted(*writes)) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INIT)
                sid = (await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []}))['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-approve', 'Edit the file'))
                self.assertIn('result', sent, sent)
                request = await peer.wait(lambda frame: frame.get('method') == 'session/request_permission',
                                          timeout=25)
                params = request['params']
                self.assertEqual(params['sessionId'], sid)
                self.assertEqual(params['title'], 'Approve proposed file change')
                self.assertEqual(params['description'], f'Edit {approved}')
                self.assertEqual([option['optionId'] for option in params['options']], ['once', 'deny'])
                await ws.send_json({'jsonrpc': '2.0', 'id': request['id'],
                                    'result': {'outcome': {'outcome': 'selected', 'optionId': 'once'}}})
                await wait_idle(peer, timeout=40)
                self.assertTrue(approved.exists(), 'the approved edit never ran')
                # The same gate again, answered with a denial: the file must not be written.
                sent = await peer.call('session/prompt', prompt(sid, 'key-deny', 'Edit the denied file'))
                self.assertIn('result', sent, sent)
                request = await peer.wait(lambda frame: frame.get('method') == 'session/request_permission',
                                          timeout=25)
                self.assertEqual(request['params']['description'], f'Edit {denied}')
                await ws.send_json({'jsonrpc': '2.0', 'id': request['id'],
                                    'result': {'outcome': {'outcome': 'selected', 'optionId': 'deny'}}})
                await wait_idle(peer, timeout=40)
                self.assertFalse(denied.exists(), 'a denied edit still wrote the file')
            await until(lambda: len(requests) >= 4, timeout=20)
            denied_results = [m for m in requests[3].get('messages') or []
                              if m.get('role') == 'tool' and m.get('tool_call_id') == 'call-deny']
            self.assertTrue(denied_results, requests[3].get('messages'))
            self.assertNotIn('bytes_written', denied_results[-1]['content'])

    async def test_session_mcp_stdio_server_tools_reach_the_model(self):
        # A real stdio MCP server: session/new carries its spec, Hermes starts it for the
        # session, and the model request then offers the server's tool. MCP tools are
        # progressively disclosed by default (the tool_search bridge), so this disposable
        # profile turns the bridge off: the assertion is then on the session's own tool list,
        # and a second session without the spec is the negative control.
        fixture = pathlib.Path(__file__).resolve().parent / 'fixtures' / 'r27_mcp_server.py'
        servers = [{'type': 'stdio', 'name': 'r27', 'command': sys.executable,
                    'args': [str(fixture)],
                    'env': [{'name': 'PYTHONPATH', 'value': os.environ.get('PYTHONPATH', '')},
                            {'name': 'PATH', 'value': os.environ.get('PATH', '/usr/bin:/bin')}]}]
        async with runtime(config={'tools': {'tool_search': {'enabled': 'off'}}}) as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INIT)
                reply = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': servers})
                self.assertIn('result', reply, reply)
                sid = reply['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-mcp', 'use the mcp tool'))
                self.assertIn('result', sent, sent)
                await wait_idle(peer, timeout=30)
                # Negative control in the same process: a session created without the spec.
                plain = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', plain, plain)
                plain_sid = plain['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(plain_sid, 'key-mcp-plain', 'no mcp here'))
                self.assertIn('result', sent, sent)
                await wait_idle(peer, timeout=30)
            await until(lambda: len(requests) >= 2, timeout=20)
            with_mcp = [tool['function']['name'] for tool in (requests[0].get('tools') or [])]
            self.assertTrue([name for name in with_mcp
                             if name.startswith('mcp__editor_r27') and name.endswith('__r27_echo')],
                            f'the MCP server tool was not offered: {with_mcp}')
            without_mcp = [tool['function']['name'] for tool in (requests[1].get('tools') or [])]
            self.assertFalse([name for name in without_mcp if 'r27_echo' in name],
                             f'a session without the spec still saw the tool: {without_mcp}')

    async def test_session_resume_keeps_the_declared_mcp_server(self):
        # The same real server through session/resume: the transport spec is re-supplied on
        # resume, the session keeps its manifest, and the resumed turn still offers the tool.
        fixture = pathlib.Path(__file__).resolve().parent / 'fixtures' / 'r27_mcp_server.py'
        servers = [{'type': 'stdio', 'name': 'r27', 'command': sys.executable,
                    'args': [str(fixture)],
                    'env': [{'name': 'PYTHONPATH', 'value': os.environ.get('PYTHONPATH', '')},
                            {'name': 'PATH', 'value': os.environ.get('PATH', '/usr/bin:/bin')}]}]
        async with runtime(config={'tools': {'tool_search': {'enabled': 'off'}}}) as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INIT)
                reply = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': servers})
                self.assertIn('result', reply, reply)
                sid = reply['result']['sessionId']
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp',
                                                             'mcpServers': servers})
                self.assertIn('result', resumed, resumed)
                sent = await peer.call('session/prompt', prompt(sid, 'key-mcp-resume', 'after resume'))
                self.assertIn('result', sent, sent)
                await wait_idle(peer, timeout=30)
            await until(lambda: bool(requests), timeout=20)
            names = [tool['function']['name'] for tool in (requests[0].get('tools') or [])]
            self.assertTrue([name for name in names
                             if name.startswith('mcp__editor_r27') and name.endswith('__r27_echo')],
                            f'the MCP server tool was not offered after resume: {names}')

    async def test_the_model_calls_the_mcp_tool_and_reads_its_result(self):
        # Discovery is not a round trip: the model has to actually call the server's tool and
        # receive its output. The fixture answers the first request with a tool call for the
        # very tool name Hermes offered, then reads the tool result back in the next request,
        # while the client watches the standard ``tool_call_update`` for the same call.
        fixture = pathlib.Path(__file__).resolve().parent / 'fixtures' / 'r27_mcp_server.py'
        servers = [{'type': 'stdio', 'name': 'r27', 'command': sys.executable,
                    'args': [str(fixture)],
                    'env': [{'name': 'PYTHONPATH', 'value': os.environ.get('PYTHONPATH', '')},
                            {'name': 'PATH', 'value': os.environ.get('PATH', '/usr/bin:/bin')}]}]

        def call_the_tool(body):
            offered = [tool['function']['name'] for tool in body.get('tools') or []]
            echo = next((name for name in offered
                         if name.startswith('mcp__editor_r27') and name.endswith('__r27_echo')), None)
            if echo is None:  # a session without the spec still answers in plain text
                return text_reply('no mcp tool here')
            if any(message.get('role') == 'tool' for message in body.get('messages') or []):
                return text_reply('the tool answered')
            return tool_reply('call-mcp-echo', echo, {'text': 'hello-mcp'})

        async with runtime(config={'tools': {'tool_search': {'enabled': 'off'}}},
                           model_reply=call_the_tool) as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INIT)
                reply = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': servers})
                self.assertIn('result', reply, reply)
                sid = reply['result']['sessionId']
                sent = await peer.call('session/prompt', prompt(sid, 'key-mcp-call', 'call the mcp tool'))
                self.assertIn('result', sent, sent)
                completed = await peer.wait(
                    lambda frame: is_update(frame, 'tool_call_update')
                    and frame['params']['update'].get('toolCallId') == 'call-mcp-echo'
                    and frame['params']['update'].get('status') == 'completed', timeout=60)
                self.assertIn('echo:hello-mcp', json.dumps(completed['params']['update'], ensure_ascii=False),
                              completed)
                await wait_idle(peer, timeout=40)
            await until(lambda: len(requests) >= 2, timeout=20)
            second = json.dumps(requests[1].get('messages') or [], ensure_ascii=False)
            self.assertIn('echo:hello-mcp', second, 'the tool result never reached the model')

    async def test_session_mcp_capability_is_advertised_and_validated(self):
        async with runtime() as (client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                init = await peer.call('initialize', INIT)
                mcp = init['result']['capabilities']['session']['mcp']
                self.assertEqual(set(mcp), {'http', 'stdio'}, init)
                bad = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': [
                    {'type': 'sse', 'name': 'legacy', 'url': 'http://127.0.0.1:1/mcp'}]})
                self.assertEqual(bad['error']['code'], -32602, bad)
                self.assertEqual(bad['error']['data']['reason'], 'unsupported_mcp_servers', bad)
                self.assertEqual(bad['error']['data']['field'], 'mcpServers', bad)


if __name__ == '__main__':
    unittest.main()
