"""Public ACP v2 route, real local owner, and loopback HTTP MCP."""
import json
import logging
from tempfile import TemporaryDirectory
import unittest

from fastmcp import FastMCP
from test_dialect import TEST_BEARER, model_gateway


class StandardEditorTest(unittest.IsolatedAsyncioTestCase):
    async def test_native_clarify_projects_a_standard_form_and_returns_the_answer(self):
        async with model_gateway(first_tool=('clarify', {'questions': [{'question': 'Fixture color?'}]}),
                                 runtime_config={'platform_toolsets': {'acp': ['clarify']}}) as (client, _, _, requests, _):
            async with client.ws_connect('/acp', headers={'Authorization': 'Bearer ' + TEST_BEARER}) as ws:
                async def send(rid, method, params):
                    await ws.send_json({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})

                await send(1, 'initialize', {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'},
                                             'capabilities': {'elicitation': {'form': {}}}})
                self.assertIn('result', await ws.receive_json(timeout=5))
                await send(2, 'session/new', {'cwd': '/tmp'})
                sid = (await ws.receive_json(timeout=5))['result']['sessionId']
                await send(3, 'session/prompt', {'sessionId': sid, 'prompt': [{'type': 'text', 'text': 'Ask a question'}]})
                asked = False
                while True:
                    event = await ws.receive_json(timeout=9)
                    params = event.get('params', {})
                    if event.get('method') == 'elicitation/create':
                        self.assertFalse(asked)
                        asked = True
                        self.assertEqual(params['sessionId'], sid)
                        self.assertIn('Fixture color?', params['message'])
                        await ws.send_json({'jsonrpc': '2.0', 'id': event['id'], 'result': {
                            'action': 'accept', 'content': {'answer': 'fixture-green'},
                        }})
                    if params.get('update', {}).get('state') == 'idle':
                        break
                self.assertTrue(asked)
                self.assertTrue(any(m['role'] == 'tool' and 'fixture-green' in m['content'] for m in requests[-1]['messages']))

    async def test_http_mcp_executes_only_in_the_session_that_declared_it(self):
        calls = []
        mcp = FastMCP('fixture')

        @mcp.tool()
        def fixture_read(value: str) -> str:
            calls.append(value)
            return 'editor-mcp-proof:' + value

        async def provider(body):
            messages = body['messages']
            user_index = max(i for i, m in enumerate(messages) if m['role'] == 'user')
            if any(m['role'] == 'tool' for m in messages[user_index + 1:]):
                result = next(m['content'] for m in messages[user_index + 1:] if m['role'] == 'tool')
                return {'role': 'assistant', 'content': 'saw editor-mcp-proof' if 'editor-mcp-proof' in result else result}, 'stop'
            name = next((t['function']['name'] for t in body.get('tools', [])
                         if t['function']['name'].endswith('__fixture_read')), None)
            if name is not None:
                tool_id = 'fixture-tool-id' if messages[user_index]['content'] == 'use the session MCP' else 'fixture-tool-next'
                return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': tool_id,
                    'type': 'function', 'function': {'name': name, 'arguments': json.dumps({'value': 'local'})}}]}, 'tool_calls'
            return {'role': 'assistant', 'content': 'no editor tool'}, 'stop'


        import uvicorn
        # Run the actual ASGI transport and its lifespan in the same network namespace.
        import asyncio
        import socket
        app = mcp.http_app(stateless_http=True)
        with socket.socket() as sock, TemporaryDirectory() as cwd:
            sock.bind(('127.0.0.1', 0))
            mcp_url = f'http://127.0.0.1:{sock.getsockname()[1]}/mcp'
            logging.getLogger('tools').setLevel(logging.DEBUG)
            logging.basicConfig(level=logging.INFO)
            server = uvicorn.Server(uvicorn.Config(app, log_level='info', access_log=True))
            serve = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started and not serve.done():
                        await asyncio.sleep(0.01)
                self.assertTrue(server.started)
                async with model_gateway(respond=provider, runtime_config={
                    'tools': {'tool_search': {'enabled': 'off'}},
                }) as (client, authority, _, requests, _):
                    async with client.ws_connect('/acp', headers={'Authorization': 'Bearer ' + TEST_BEARER}) as ws:
                        frames = []

                        async def request(rid, method, **params):
                            await ws.send_json({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})
                            while (frame := await ws.receive_json(timeout=12)).get('id') != rid:
                                frames.append(frame)
                            return frame

                        async def turn(rid, sid, text):
                            before = len(frames)
                            reply = await request(rid, 'session/prompt', sessionId=sid, idempotencyKey=text,
                                                  prompt=[{'type': 'text', 'text': text}])
                            self.assertIn('messageId', reply.get('result', {}), reply)
                            def settled(f):
                                return f.get('params', {}).get('sessionId') == sid and f['params']['update'].get('state') == 'idle'
                            while not any(settled(f) for f in frames[before:]):
                                frames.append(await ws.receive_json(timeout=12))
                            return [f['params']['update'] for f in frames[before:] if f.get('method') == 'session/update'
                                    and f['params']['sessionId'] == sid]

                        init = await request(1, 'initialize', protocolVersion=2, info={'name': 'fixture', 'version': '1'})
                        configured = await request(2, 'session/new', cwd=cwd, mcpServers=[{
                            'name': 'fixture', 'type': 'http', 'url': mcp_url, 'headers': []}])
                        self.assertIn('result', configured, configured)
                        self.assertIn('http', init['result']['capabilities']['session'].get('mcp', {}))
                        sid = configured['result']['sessionId']
                        unconfigured = (await request(3, 'session/new', cwd=cwd))['result']['sessionId']
                        result = await turn(4, sid, 'use the session MCP')
                        self.assertEqual(calls, ['local'])
                        self.assertIn('saw editor-mcp-proof', json.dumps(result))
                        self.assertEqual([u['status'] for u in result if u.get('toolCallId') == 'fixture-tool-id'],
                                         ['in_progress', 'completed'])
                        complete = next(u for u in result if u.get('status') == 'completed')
                        self.assertIn('editor-mcp-proof:local', json.dumps(complete))
                        result = await turn(5, unconfigured, 'check no leaking tool')
                        self.assertIn('no editor tool', json.dumps(result))
                        self.assertEqual(calls, ['local'])
                        from hermes_state_local import local_receipt
                        self.assertEqual(local_receipt(authority.db, sid)['policy']['source'], 'acp')
                        await request(6, 'session/close', sessionId=sid)
                        resumed = await request(7, 'session/resume', sessionId=sid, cwd=cwd,
                            replayFrom={'type': 'start'}, mcpServers=[{'name': 'fixture', 'type': 'http', 'url': mcp_url,
                            'headers': [{'name': 'X-Fixture-Generation', 'value': 'next'}]}])
                        self.assertIn('result', resumed, resumed)
                        self.assertEqual(calls, ['local'], 'history restoration must not execute the tool')
                        self.assertIn('saw editor-mcp-proof', json.dumps(await turn(8, sid, 'resume editor MCP')))
                        self.assertEqual(calls, ['local', 'local'])
            finally:
                server.should_exit = True
                await serve
