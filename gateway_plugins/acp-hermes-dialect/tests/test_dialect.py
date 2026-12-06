"""Real plugin loader and API-server WebSocket transport in a disposable profile."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import shutil
from typing import Any
import unittest
import uuid

from aiohttp import ClientSession, WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from hermes_cli.plugins import get_plugin_manager
from hermes_constants import get_hermes_home
from hermes_state_runtime import get_session_admission, list_session_admissions

PLUGIN = Path(__file__).resolve().parents[1]
PATH = '/acp/hermes-dialect'
PROTOCOL = 'hermes-acp-dialect-v1'
DIALECT = {'dialect': 'hermes-acp-dialect', 'dialectVersion': 1}
EXTENSION = 'nousresearch.com/hermesDialect'
INITIALIZE = {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {},
              '_meta': {EXTENSION: DIALECT}}
TEST_BEARER = 'disposable-dialect-test-credential-0001'


def load_plugin(home):
    folder = home / 'plugins' / PLUGIN.name
    if not folder.exists():
        # Copy the product, not its tests or state. Before implementation this is an empty plugin dir.
        shutil.copytree(PLUGIN, folder, ignore=shutil.ignore_patterns('tests', '__pycache__'))
    manager = get_plugin_manager()
    manager.discover_and_load()
    return manager


@asynccontextmanager
async def gateway(*, config=None, extra_plugins=(), owner=True, dialect_token: str | None = TEST_BEARER,
                  dialect_enabled=True, installed_plugins=()):
    home = get_hermes_home()
    assert home.name == 'hermes' and home.parent.name.startswith('isolated.'), home
    (home / 'config.yaml').write_text(json.dumps({
        'plugins': {'enabled': [*([PLUGIN.name] if dialect_enabled else []), *extra_plugins,
                                *(path.name for path in installed_plugins)],
                    'isolation': 'in_process'},
        **(config or {}),
    }), encoding='utf-8')
    if dialect_token is None:
        os.environ.pop('ACP_HERMES_DIALECT_TOKEN', None)
    else:
        os.environ['ACP_HERMES_DIALECT_TOKEN'] = dialect_token
    (home / 'plugins').mkdir(exist_ok=True)
    for path in installed_plugins:
        shutil.copytree(path, home / 'plugins' / path.name, ignore=shutil.ignore_patterns('tests', '__pycache__'),
                        dirs_exist_ok=True)
    for name in extra_plugins:
        directory = home / 'plugins' / name
        directory.mkdir(exist_ok=True)
        (directory / 'plugin.yaml').write_text(f'name: {name}\nversion: 0.0.1\n', encoding='utf-8')
        (directory / '__init__.py').write_text(
            'def register(ctx):\n'
            '    def block(**kwargs):\n'
            '        if kwargs.get("user_message") == "fixture veto":\n'
            '            return {"action": "block", "message": "fixture vetos this input"}\n'
            '    ctx.register_hook("pre_llm_call", block)\n', encoding='utf-8')
    manager = load_plugin(home)
    manager.discover_and_load(force=True)
    cfg = GatewayConfig(sessions_dir=home / 'sessions', multiplex_profiles=False)
    runner = GatewayRunner(cfg)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id=uuid.uuid4().hex)
    if not owner:
        vars(runner)['session_authority'] = None
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={
        'host': '127.0.0.1', 'port': 0, 'key': 'isolated-api-test-credential-0002',
    }))
    adapter.gateway_runner = runner
    runner.adapters[Platform.API_SERVER] = adapter
    runner._wire_adapter_handlers(adapter)
    try:
        assert await adapter.connect(), 'real APIServerAdapter did not start'
        assert adapter._site is not None and adapter._site._server is not None
        sock, = adapter._site._server.sockets
        async with ClientSession(base_url=f'http://127.0.0.1:{sock.getsockname()[1]}') as client:
            yield client, authority, manager, runner
    finally:
        await adapter.disconnect()
        tasks = [live.task for live in authority.sessions.values() if live.task is not None]
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks), 15)
        authority.db.close()


def socket(client, *, token: str | None = TEST_BEARER, protocols=(PROTOCOL,)):
    return client.ws_connect(PATH, protocols=protocols,
                             headers={'Authorization': f'Bearer {token}'} if token is not None else {})


async def call(ws, method, params, *, rpc_id: int | str = 1):
    await ws.send_json(request(method, params, rpc_id))
    return await ws.receive_json(timeout=10)


def request(method, params, rpc_id):
    if method in ('session/new', 'session/resume'):
        params = {'cwd': '/fixture-workspace', **params}
    return {'jsonrpc': '2.0', 'id': rpc_id, 'method': method, 'params': params}


def extension(result):
    return result['capabilities']['_meta'][EXTENSION]


def live_snapshot(reply):
    return reply['result']['_meta']['nousresearch.com/liveSnapshot']


class Peer:
    def __init__(self, ws):
        self.ws = ws
        self.counter = 0
        self.frames = []

    async def call(self, method, params):
        self.counter += 1
        await self.ws.send_json(request(method, params, self.counter))
        return await receive_matching(self.ws, lambda f: f.get('id') == self.counter, self.frames)

    async def event(self, kind, key):
        for i, frame in enumerate(self.frames):
            if event_is(frame, kind, key):
                return self.frames.pop(i)['params']
        return (await receive_matching(self.ws, lambda f: event_is(f, kind, key), self.frames))['params']


@asynccontextmanager
async def model_gateway(*, hold=False, first_tool=None, veto=False, provider_failure=False, agent_config=None,
                        compression_config=None, extra_plugins=(), runtime_config=None, respond=None,
                        installed_plugins=(), exchanges=None):
    """Real AIAgent and gateway runtime; only the model HTTP server is a fixture."""
    requests, release = [], asyncio.Event()
    if not hold:
        release.set()

    async def completion(request):
        body = await request.json()
        requests.append(body)
        observed = {'request': body, 'responses': []}
        if exchanges is not None:
            exchanges.append(observed)
        await asyncio.wait_for(release.wait(), 12)
        if provider_failure:
            error = {'error': {'message': 'fixture rejected generation', 'type': 'invalid_request_error'}}
            observed['responses'].append({'status': 400, 'json': error})
            return web.json_response(error, status=400)
        message: dict[str, Any]
        if respond is not None:
            message, reason = await respond(body)
        elif first_tool and len(requests) == 1:
            name, args = first_tool
            assert name in {tool['function']['name'] for tool in body.get('tools', [])}, body.get('tools')
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'fixture-tool', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
            reason = 'tool_calls'
        else:
            message, reason = {'role': 'assistant', 'content': 'fixture reply'}, 'stop'
        if body.get('stream'):
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await response.prepare(request)
            if 'tool_calls' in message:
                message['tool_calls'][0]['index'] = 0
            for delta, finish in ((message, None), ({}, reason)):
                chunk = {'id': 'fixture', 'object': 'chat.completion.chunk', 'model': 'fixture',
                         'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
                frame = f'data: {json.dumps(chunk)}\n\n'
                await response.write(frame.encode())
                observed['responses'].append({'status': 200, 'sse': frame})
            await response.write(b'data: [DONE]\n\n')
            observed['responses'].append({'status': 200, 'sse': 'data: [DONE]\n\n'})
            return response
        result = {'id': 'fixture', 'object': 'chat.completion', 'model': 'fixture',
                  'choices': [{'index': 0, 'message': message, 'finish_reason': reason}],
                  'usage': {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13}}
        observed['responses'].append({'status': 200, 'json': result})
        return web.json_response(result)

    model = web.Application()
    model.router.add_post('/v1/chat/completions', completion)
    async with TestServer(model) as server:
        os.environ['OPENAI_API_KEY'] = 'disposable-model-key'
        async with gateway(installed_plugins=installed_plugins,
                           extra_plugins=(*extra_plugins, 'dialect-veto-fixture') if veto else extra_plugins, config={
            'model': {'default': 'fixture', 'provider': 'custom', 'base_url': str(server.make_url('/v1')),
                      'context_length': 65_536},
            'auxiliary': {'title_generation': {'enabled': False},
                          **({'compression': {'provider': 'main'}} if compression_config else {})},
            'display': {'streaming': False}, 'compression': {'threshold': 0.95, **(compression_config or {})},
            'agent': {'clarify_timeout': 6, **(agent_config or {})},
            'platform_toolsets': {'api_server': ['clarify', 'file']},
            **(runtime_config or {}),
        }) as (client, authority, _, runner):
            try:
                yield client, authority, runner, requests, release
            finally:
                release.set()
                os.environ.pop('OPENAI_API_KEY', None)


async def open_session(ws):
    assert 'result' in await call(ws, 'initialize', INITIALIZE)
    return (await call(ws, 'session/new', {}))['result']['sessionId']


def prompt(sid, key, text='same text'):
    return {'sessionId': sid, 'prompt': [{'type': 'text', 'text': text}],
            '_meta': {'nousresearch.com/turn': {'requestId': key}}}


async def receive_matching(ws, predicate, collected):
    async with asyncio.timeout(12):
        while True:
            frame = await ws.receive_json()
            if predicate(frame):
                return frame
            collected.append(frame)


def event_is(frame, kind, key):
    return (frame.get('method') == '_hermes/event' and frame['params']['type'] == kind
            and frame['params']['requestId'] == key)


class DialectTest(unittest.IsolatedAsyncioTestCase):
    async def test_preview_initialize_negotiates_extension(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                reply = await call(ws, 'initialize', INITIALIZE)
                self.assertIn('result', reply, reply)
                result = reply['result']
                self.assertEqual(set(result), {'protocolVersion', 'info', 'capabilities'})
                self.assertEqual(result['protocolVersion'], 2)
                self.assertEqual(result['capabilities']['session']['systemPrompt'], {})
                caps = extension(result)
                self.assertEqual({key: caps[key] for key in DIALECT}, DIALECT)
                self.assertIs(caps['nativeEvents'], True)
                self.assertIs(caps['pushReceiptRefs'], True)
                self.assertNotIn('pushReceiptHandoff', caps)

    async def test_preview_push_receipt_handoff_requires_client_opt_in(self):
        offered = {**INITIALIZE, 'capabilities': {'_meta': {
            'nousresearch.com/hermesDialect': {'pushReceiptHandoff': True},
        }}}
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                result = (await call(ws, 'initialize', offered))['result']
                self.assertIs(extension(result)['pushReceiptHandoff'], True)

    async def test_legacy_handshake_stays_on_its_own_wire(self):
        async with gateway() as (client, _, manager, _):
            self.assertIn(PLUGIN.name, [name for _, name in manager.get_platform_handler_factories('api_server')])
            async with socket(client) as ws:
                self.assertEqual(ws.protocol, PROTOCOL)
                reply = await call(ws, 'initialize', DIALECT)
                self.assertEqual(reply['id'], 1)
                self.assertEqual(reply['jsonrpc'], '2.0')
                self.assertEqual({k: reply['result'][k] for k in DIALECT}, DIALECT)
                self.assertIs(reply['result']['standardAcpV2'], False)
                self.assertNotIn('pushReceiptRefs', reply['result']['agentCapabilities']['_meta']['hermesDialect'])
                self.assertNotIn('pushReceiptHandoff', reply['result']['agentCapabilities']['_meta']['hermesDialect'])
                self.assertEqual((await call(ws, 'initialize', INITIALIZE))['error']['code'], -32602)
                self.assertEqual((await call(ws, '_hermes/submit', {}))['error']['code'], -32601)

    async def test_preview_rejects_legacy_native_methods_and_sidecars_without_admission(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                legacy = {'sessionId': sid, 'requestId': 'legacy', 'prompt': [{'type': 'text', 'text': 'text'}]}
                for method in ('session/prompt', 'session/cancel', 'session/receipt', 'hermes/approval/respond'):
                    self.assertEqual((await call(ws, method, legacy))['error']['code'], -32601)
                for body in (legacy, {**prompt(sid, 'old'), '_meta': {'requestId': 'old'}}):
                    self.assertEqual((await call(ws, '_hermes/submit', body))['error']['code'], -32602)
                self.assertEqual((await call(ws, 'initialize', DIALECT))['error']['code'], -32602)
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])

    async def test_preview_session_setup_requires_absolute_cwd(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                before = len(authority.sessions)
                for method, params in (('session/new', {}), ('session/resume', {'sessionId': sid})):
                    # Bypass the fixture's workspace default so the missing field is tested on the wire.
                    for body in (params, {**params, 'cwd': 'relative'}):
                        await ws.send_json({'jsonrpc': '2.0', 'id': 'invalid', 'method': method, 'params': body})
                        reply = await ws.receive_json(timeout=2)
                        self.assertEqual(reply['error']['data'], {'reason': 'absolute_cwd_required', 'field': 'cwd'})
                self.assertEqual(len(authority.sessions), before)

    async def test_transport_requires_its_bearer_and_subprotocol(self):
        async with gateway() as (client, _, _, _):
            for token, protocols, status in ((None, (PROTOCOL,), 401), ('wrong', (PROTOCOL,), 401),
                                             (TEST_BEARER, ('acp-v2',), 400)):
                with self.subTest(status=status), self.assertRaises(WSServerHandshakeError) as raised:
                    async with socket(client, token=token, protocols=protocols):
                        self.fail('upgrade must be denied')
                self.assertEqual(raised.exception.status, status)

    async def test_installed_but_disabled_plugin_does_not_mount_dialect_route(self):
        async with gateway(dialect_enabled=False) as (client, _, manager, _):
            self.assertNotIn(PLUGIN.name, [name for _, name in manager.get_platform_handler_factories('api_server')])
            with self.assertRaises(WSServerHandshakeError) as denied:
                async with socket(client):
                    self.fail('disabled plugin must not mount a WebSocket')
            self.assertEqual(denied.exception.status, 404)

    async def test_session_system_prompt_is_explicitly_rejected(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                for method, params, reason in (
                    ('session/new', {'systemPrompt': 'fixture'}, 'unsupported_session_options'),
                    ('session/resume', {'sessionId': sid, 'systemPrompt': 'fixture'}, 'unsupported_resume_options'),
                ):
                    reply = await call(ws, method, params)
                    self.assertEqual(reply['error']['code'], -32602)
                    self.assertEqual(reply['error']['data']['reason'], reason)

    async def test_jsonrpc_errors_and_notifications_leave_the_listener_usable(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                await ws.send_str('{')
                bad_json = await ws.receive(timeout=5)
                self.assertEqual(bad_json.type, WSMsgType.TEXT, 'parse errors must leave the socket open')
                self.assertEqual(bad_json.json()['error']['code'], -32700)
                await ws.send_json([])
                self.assertEqual((await ws.receive_json(timeout=5))['error']['code'], -32600)
                await ws.send_json([{'jsonrpc': '2.0', 'id': True, 'method': 'initialize'},
                                    {'jsonrpc': '2.0', 'method': 'unknown/notification'},
                                    {'jsonrpc': '2.0', 'id': None, 'method': 'initialize',
                                     'params': {'protocolVersion': 2}}])
                bad, standard = await ws.receive_json(timeout=5)
                self.assertEqual((bad['id'], bad['error']['code']), (None, -32600))
                self.assertEqual((standard['id'], standard['error']['code']), (None, -32602))
                self.assertEqual(standard['error']['data']['reason'], 'dialect_required')
                reply = await call(ws, 'session/new', {})
                self.assertEqual(reply['error']['data']['reason'], 'not_initialized')
            async with socket(client) as ws:
                reply = await call(ws, 'initialize', INITIALIZE, rpc_id='again')
                self.assertEqual(reply['id'], 'again')
                self.assertIn('result', reply)
                reply = await call(ws, 'session/unknown', {})
                self.assertEqual(reply['error']['code'], -32601)

    async def test_new_reserves_a_real_native_session_without_a_prompt(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                await call(ws, 'initialize', INITIALIZE)
                response = await call(ws, 'session/new', {})
                self.assertIn('result', response)
                session_id = response['result']['sessionId']
                self.assertRegex(session_id, r'^acpd-[a-f0-9]{32}$')
                self.assertEqual(authority.db.get_session(session_id)['source'], 'api_server')
                self.assertEqual(authority.db.get_messages(session_id), [])

    async def test_prompt_reports_admission_then_native_events_and_sqlite(self):
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                frames = []
                await ws.send_json({'jsonrpc': '2.0', 'id': 4, 'method': '_hermes/submit',
                                    'params': prompt(sid, 'demo-request')})
                reply = await receive_matching(ws, lambda frame: frame.get('id') == 4, frames)
                self.assertIn('result', reply)
                receipt = reply['result']
                self.assertEqual(receipt['metadata'], {'receiptKind': 'nativeAdmission',
                                                       'standardInsertionReceipt': False})
                self.assertEqual(receipt['status'], 'queued')
                self.assertNotIn('messageId', receipt)
                aid = receipt['admissionId']
                row = get_session_admission(authority.db, admission_id=aid)
                self.assertIsNotNone(row)
                assert row is not None
                self.assertEqual(row['request_id'], 'demo-request')
                release.set()
                done = await receive_matching(ws, lambda f: event_is(f, 'message.complete', 'demo-request'), frames)
                start, = [frame for frame in frames if event_is(frame, 'message.start', 'demo-request')]
                for event in (start, done):
                    self.assertEqual((event['params']['sessionId'], event['params']['admissionId']), (sid, aid))
                    self.assertGreater(event['params']['executionGeneration'], 0)
                self.assertEqual(done['params']['payload']['outcome'], 'completed', done)
                self.assertIn('fixture reply', done['params']['payload']['text'])
                self.assertTrue(requests)
                users = [(row['platform_message_id'], row['content']) for row in authority.db.get_messages(sid)
                         if row['role'] == 'user']
                self.assertEqual(users, [(aid, 'same text')])

    async def test_exact_retry_and_same_text_other_key_are_distinct_native_cases(self):
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                first = (await peer.call('_hermes/submit', prompt(sid, 'first')))['result']
                early = (await peer.call('_hermes/submit', prompt(sid, 'first')))['result']
                self.assertEqual(early['admissionId'], first['admissionId'])
                diff = await peer.call('_hermes/submit', prompt(sid, 'first', 'different'))
                self.assertEqual(diff['error']['data'], {'reason': 'admission_conflict', 'field': 'request_id',
                                                        'detail': 'this request id was already admitted with another payload'})
                second = (await peer.call('_hermes/submit', prompt(sid, 'second')))['result']
                self.assertNotEqual(first['admissionId'], second['admissionId'])
                release.set()
                for key, receipt in (('first', first), ('second', second)):
                    done = await peer.event('message.complete', key)
                    self.assertEqual(done['admissionId'], receipt['admissionId'])
                late = (await peer.call('_hermes/submit', prompt(sid, 'first')))['result']
                self.assertEqual((late['admissionId'], late['status'], late['outcome']),
                                 (first['admissionId'], 'terminal', 'completed'))
                self.assertEqual(len(requests), 2)
                users = {row['platform_message_id']: row['content'] for row in authority.db.get_messages(sid)
                         if row['role'] == 'user'}
                self.assertEqual(users, {receipt['admissionId']: 'same text' for receipt in (first, second)})

    async def test_prompt_rejects_empty_content_slash_and_unattached_session(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                for params, reason, field in (
                    (prompt(sid, 'key', '   '), 'invalid_text', 'prompt[0].text'),
                    ({**prompt(sid, 'key'), 'prompt': []}, 'unsupported_prompt_content', 'prompt'),
                    ({**prompt(sid, 'key'), 'prompt': [{'type': 'resource', 'uri': 'invalid'}]},
                     'unsupported_prompt_content', 'prompt'),
                    (prompt(sid, 'key', ' /reset'), 'slash_not_supported', 'prompt[0].text'),
                    (prompt(sid, ''), 'invalid_request_id', 'requestId'),
                    (prompt('wrong-session', 'key'), 'not_attached', 'sessionId'),
                ):
                    with self.subTest(reason=reason):
                        reply = await call(ws, '_hermes/submit', params)
                        code = -32000 if reason == 'not_attached' else -32602
                        self.assertEqual(reply['error']['code'], code)
                        self.assertEqual(reply['error']['data'], {'reason': reason, 'field': field})
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])
                self.assertEqual(authority.db.get_messages(sid), [])

    async def test_resume_reattaches_real_work_after_disconnect(self):
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                got = (await peer.call('_hermes/submit', prompt(sid, 'running')))['result']
                await peer.event('message.start', 'running')
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                resumed = await peer.call('session/resume', {'sessionId': sid})
                self.assertIn('result', resumed)
                snapshot = live_snapshot(resumed)
                self.assertIs(snapshot['eventsReplayed'], False)
                self.assertEqual(snapshot['executionState'], 'running')
                self.assertEqual([(item['admissionId'], item['requestId']) for item in snapshot['pending']],
                                 [(got['admissionId'], 'running')])
                release.set()
                done = await peer.event('message.complete', 'running')
                self.assertEqual(done['admissionId'], got['admissionId'])
                self.assertEqual(len(requests), 1)
                self.assertEqual(authority.db.get_session(sid)['source'], 'api_server')

    async def test_resume_refuses_unknown_foreign_and_cursor_targets(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                foreign = 'acpd-' + uuid.uuid4().hex
                authority.db.create_session(foreign, source='api_server')
                for params, reason in (({'sessionId': foreign}, 'not_found'),
                                       ({'sessionId': 'acpd-' + uuid.uuid4().hex}, 'not_found'),
                                       ({'sessionId': sid, 'replayFrom': {'type': 'start'}}, 'unsupported_resume_options')):
                    answer = await call(ws, 'session/resume', params)
                    self.assertEqual(answer['error'].get('data'), {'reason': reason}, answer)

    async def test_close_detaches_the_viewer_without_finalizing_the_api_row(self):
        async with model_gateway() as (client, authority, _, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                await peer.call('_hermes/submit', prompt(sid, 'keep-old-transcript'))
                done = await peer.event('message.complete', 'keep-old-transcript')
                self.assertEqual(done['payload']['outcome'], 'completed')
                transcript = authority.db.get_messages(sid)
                self.assertTrue(any(row['role'] == 'user' for row in transcript))
                self.assertTrue(any(row['role'] == 'assistant' for row in transcript))
                closed = await peer.call('session/close', {'sessionId': sid})
                self.assertEqual(closed.get('result'), {'_meta': {'nousresearch.com/detached': True}}, closed)
                actor = authority.sessions.get(sid)
                self.assertFalse(actor and actor.subscribers)
                self.assertIsNone(authority.db.get_session(sid)['end_reason'])
                denied = await peer.call('_hermes/submit', prompt(sid, 'closed'))
                self.assertEqual(denied['error']['data']['reason'], 'not_attached')
                fresh = (await peer.call('session/new', {}))['result']['sessionId']
                self.assertNotEqual(fresh, sid)
                self.assertEqual(authority.db.get_messages(fresh), [])
                resumed = await peer.call('session/resume', {'sessionId': sid})
                self.assertEqual(live_snapshot(resumed)['sessionId'], sid)
                self.assertIsNone(authority.db.get_session(sid)['end_reason'])
                self.assertEqual(authority.db.get_messages(sid), transcript)

    async def test_cancel_queued_settles_without_a_user_row(self):
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                await peer.call('_hermes/submit', prompt(sid, 'blocking'))
                await peer.event('message.start', 'blocking')
                receipt = (await peer.call('_hermes/submit', prompt(sid, 'pending')))['result']
                aid = receipt['admissionId']
                response = await peer.call('_hermes/cancel', {'sessionId': sid, 'admissionId': aid})
                self.assertIn('result', response)
                canceled = response['result']
                self.assertEqual((canceled['action'], canceled['status'], canceled['outcome']),
                                 ('cancelQueued', 'terminal', 'cancelled'))
                done = await peer.event('message.complete', 'pending')
                self.assertEqual((done['admissionId'], done['executionGeneration'], done['durableOutcome']),
                                 (aid, None, 'cancelled'))
                retry = (await peer.call('_hermes/submit', prompt(sid, 'pending')))['result']
                self.assertEqual((retry['admissionId'], retry['status'], retry['outcome']),
                                 (aid, 'terminal', 'cancelled'))
                again = (await peer.call('_hermes/cancel', {'sessionId': sid, 'admissionId': aid}))['result']
                self.assertEqual(again['action'], 'none')
                release.set()
                await peer.event('message.complete', 'blocking')
                self.assertEqual(len(requests), 1)
                self.assertFalse(authority.db.has_platform_message_id(sid, aid))

    async def test_cancel_started_interrupts_exact_generation_without_erasing_user(self):
        async with model_gateway(hold=True) as (client, authority, _, requests, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                got = (await peer.call('_hermes/submit', prompt(sid, 'running')))['result']
                start = await peer.event('message.start', 'running')
                async with asyncio.timeout(8):
                    while not requests:
                        await asyncio.sleep(.01)
                aid = got['admissionId']
                self.assertTrue(authority.db.has_platform_message_id(sid, aid))
                reply = await peer.call('_hermes/cancel', {'sessionId': sid, 'admissionId': aid})
                self.assertIn('result', reply)
                result = reply['result']
                self.assertEqual(result['action'], 'interruptRequested')
                self.assertEqual(result['executionGeneration'], start['executionGeneration'])
                release.set()
                finished = await peer.event('message.complete', 'running')
                self.assertEqual(finished['admissionId'], aid)
                durable = get_session_admission(authority.db, admission_id=aid)
                assert durable is not None
                self.assertEqual(finished['durableOutcome'], durable['outcome'])
                self.assertEqual(finished['durableOutcome'], 'interrupted', finished)
                self.assertEqual(finished['payload']['outcome'], 'cancelled')
                self.assertTrue(authority.db.has_platform_message_id(sid, aid))
                current = (await peer.call('_hermes/receipt', {'sessionId': sid, 'admissionId': aid}))['result']
                self.assertEqual((current['status'], current['outcome']), ('terminal', 'interrupted'))

    async def test_native_draining_refuses_prompt_before_admission(self):
        async with gateway() as (client, authority, _, runner):
            async with socket(client) as ws:
                sid = await open_session(ws)
                from gateway.run_runtime import drain_gateway_runtime
                vars(runner)['session_runtime_descriptor'] = {'state': 'ready', 'capabilities': []}
                await drain_gateway_runtime(runner)
                refused = await call(ws, '_hermes/submit', prompt(sid, 'refused'))
                self.assertIn('error', refused)
                self.assertEqual(refused['error']['code'], -32000)
                self.assertEqual(refused['error']['data'], {'reason': 'runtime_draining'})
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])
                self.assertEqual(authority.db.get_messages(sid), [])

    async def test_cancel_or_receipt_cannot_use_another_sessions_admission(self):
        async with model_gateway(hold=True) as (client, authority, _, _, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                other = (await peer.call('session/new', {}))['result']['sessionId']
                first = (await peer.call('_hermes/submit', prompt(sid, 'first')))['result']
                await peer.event('message.start', 'first')
                aid = first['admissionId']
                for method in ('_hermes/cancel', '_hermes/receipt'):
                    reply = await peer.call(method, {'sessionId': other, 'admissionId': aid})
                    self.assertEqual(reply['error']['data'], {'reason': 'not_found'})
                release.set()
                self.assertEqual((await peer.event('message.complete', 'first'))['durableOutcome'], 'completed')

    async def test_standard_and_secret_permission_methods_are_not_synthesized(self):
        async with gateway() as (client, _, _, _):
            async with socket(client) as ws:
                init = (await call(ws, 'initialize', INITIALIZE))['result']
                self.assertNotIn('permissions', init['capabilities'])
                for method in ('session/request_permission', 'session/respond_permission', '_hermes/secret/respond'):
                    result = await call(ws, method, {})
                    self.assertEqual(result['error']['code'], -32601)

    async def test_owner_event_projection_does_not_guess_legacy_flags_or_settle_on_tool_failure(self):
        # Fixture frames enter the real authority publisher while its real claim is running.
        # In particular this does not claim the API lane emits legacy TUI-only fields on its own.
        async with model_gateway(hold=True) as (client, authority, _, _, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                receipt = (await peer.call('_hermes/submit', prompt(sid, 'projection')))['result']
                claim = await peer.event('message.start', 'projection')
                generation = claim['executionGeneration']
                for kind, payload in (
                    ('message.interim', {'text': 'native interim', 'already_streamed': True}),
                    ('message.interim', {'text': 'new interim', 'already_streamed': False}),
                    ('tool.start', {'tool_id': 'fixture-tool', 'name': 'fixture'}),
                    ('tool.complete', {'tool_id': 'fixture-tool', 'name': 'fixture', 'is_error': True}),
                    ('error', {'message': 'advisory only', 'recoverable': True}),
                ):
                    self.assertTrue(authority.publish_execution(sid, generation, kind, payload))
                frames = [await peer.event(kind, 'projection') for kind in
                          ('message.interim', 'message.interim', 'tool.start', 'tool.complete', 'error')]
                self.assertEqual([f['payload'].get('already_streamed') for f in frames[:2]], [True, False])
                self.assertEqual([f['payload']['tool_id'] for f in frames[2:4]], ['fixture-tool'] * 2)
                self.assertIs(frames[3]['payload']['is_error'], True)
                self.assertEqual(frames[4]['payload'], {'message': 'advisory only', 'recoverable': True})
                for frame in frames:
                    self.assertEqual(frame['replayEpoch'], claim['replayEpoch'])
                    self.assertEqual(frame['admissionId'], receipt['admissionId'])
                status = (await peer.call('_hermes/receipt', {'sessionId': sid,
                                                             'admissionId': receipt['admissionId']}))['result']
                self.assertEqual(status['status'], 'started')
                release.set()
                done = await peer.event('message.complete', 'projection')
                self.assertEqual(done['durableOutcome'], 'completed')
                self.assertIs(done['payload'].get('partial'), False)
                self.assertTrue({'recoverable', 'error_retained'}.isdisjoint(done['payload']))

    async def test_approval_resolves_the_real_waiter_only_for_the_exact_generation(self):
        from tools.approval_gateway_wait import _await_gateway_decision

        async with model_gateway(hold=True) as (client, authority, _, _, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                receipt = (await peer.call('_hermes/submit', prompt(sid, 'approval')))['result']
                claim = await peer.event('message.start', 'approval')
                generation = claim['executionGeneration']
                route = authority.sessions[sid].route
                decision = asyncio.create_task(asyncio.to_thread(_await_gateway_decision, route,
                    lambda data: authority.register_approval(sid, generation, route, data),
                    {'command': 'fixture-only, not executed', 'description': 'fixture approval',
                     'pattern_key': 'test', 'allow_session': False, 'allow_permanent': False}))
                try:
                    request = await peer.event('approval.request', 'approval')
                    self.assertEqual(request['admissionId'], receipt['admissionId'])
                    pid = request['payload']['prompt_id']
                    self.assertEqual(request['payload']['execution_generation'], generation)
                    self.assertEqual(request['payload']['choices'], ['once', 'deny'])
                    params = {'sessionId': sid, 'admissionId': receipt['admissionId'], 'promptId': pid,
                              'choice': 'deny', 'executionGeneration': generation}
                    async with socket(client) as other:
                        resumed = Peer(other)
                        init = (await resumed.call('initialize', INITIALIZE))['result']
                        self.assertIs(extension(init).get('nativeApproval'), True)
                        snapshot = live_snapshot(await resumed.call('session/resume', {'sessionId': sid}))
                        control, = snapshot['pendingControls']
                        self.assertEqual((control['admissionId'], control['payload']['prompt_id']),
                                         (receipt['admissionId'], pid))
                        bad = await resumed.call('_hermes/approval/respond', {**params, 'executionGeneration': generation + 1})
                        self.assertEqual(bad['error']['data']['reason'], 'stale_generation')
                        self.assertFalse(decision.done())
                        ok = (await resumed.call('_hermes/approval/respond', params))['result']
                        self.assertEqual(ok, {'status': 'resolved', 'prompt_id': pid})
                    self.assertEqual((await asyncio.wait_for(decision, 5))['choice'], 'deny')
                    settled = await peer.event('approval.settled', 'approval')
                    self.assertEqual(settled['payload']['prompt_id'], pid)
                finally:
                    # Clean up the deliberately parked test waiter on a RED path, too.
                    from tools.approval import list_gateway_approvals, resolve_gateway_approval
                    for pending in list_gateway_approvals(route):
                        resolve_gateway_approval(route, 'deny', request_id=pending['request_id'])
                    release.set()
                    await asyncio.wait_for(decision, 5)

    async def test_real_clarify_tool_waits_for_correlated_native_response(self):
        fixture_tool = ('clarify', {'questions': [{'question': 'Fixture question?'}]})
        async with model_gateway(first_tool=fixture_tool) as (client, _, _, requests, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                submitted = await peer.call('_hermes/submit', prompt(sid, 'clarify-turn'))
                self.assertIn('result', submitted)
                request = await peer.event('clarify.request', 'clarify-turn')
                self.assertIn('Fixture question?', request['payload']['question'])
                params = {'sessionId': sid, 'admissionId': submitted['result']['admissionId'],
                          'executionGeneration': request['executionGeneration'],
                          'promptId': request['payload']['prompt_id'], 'answer': 'fixture answer'}
                bad = await peer.call('_hermes/clarify/respond', {**params, 'executionGeneration': -1})
                self.assertEqual(bad['error']['data']['reason'], 'stale_generation')
                answer = await peer.call('_hermes/clarify/respond', params)
                self.assertEqual(answer.get('result'), {'status': 'resolved', 'prompt_id': params['promptId']})
                settled = await peer.event('clarify.settled', 'clarify-turn')
                self.assertEqual(settled['payload']['prompt_id'], params['promptId'])
                self.assertEqual((await peer.event('message.complete', 'clarify-turn'))['durableOutcome'], 'completed')
                self.assertTrue(any(m.get('role') == 'tool' and 'fixture answer' in m.get('content', '')
                                    for m in requests[-1]['messages']))

    async def test_real_plugin_veto_reports_native_terminal_reason_without_model_call(self):
        from agent.turn_context import PRE_LLM_BLOCK_EXIT_REASON, PRE_LLM_BLOCK_WITHHELD_PROMPT

        async with model_gateway(veto=True) as (client, authority, _, requests, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                receipt = (await peer.call('_hermes/submit', prompt(sid, 'veto', 'fixture veto')))['result']
                done = await peer.event('message.complete', 'veto')
                self.assertEqual(done['payload'].get('turn_exit_reason'), PRE_LLM_BLOCK_EXIT_REASON, done)
                self.assertEqual(done['admissionId'], receipt['admissionId'])
                self.assertEqual(requests, [])
                users = [row for row in authority.db.get_messages(sid) if row['role'] == 'user']
                self.assertEqual([(row['platform_message_id'], row['content']) for row in users],
                                 [(receipt['admissionId'], PRE_LLM_BLOCK_WITHHELD_PROMPT)])

    async def test_provider_refusal_is_a_native_failure_not_a_rejected_submission(self):
        async with model_gateway(provider_failure=True) as (client, authority, _, requests, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                admitted = (await peer.call('_hermes/submit', prompt(sid, 'provider-failed')))['result']
                self.assertEqual(admitted['status'], 'queued')
                event = await peer.event('message.complete', 'provider-failed')
                self.assertEqual(event['durableOutcome'], 'failed', event)
                self.assertEqual(event['payload']['status'], 'error')
                self.assertIs(event['payload']['partial'], False)
                self.assertTrue(event['payload']['error_surface']['code'])
                self.assertTrue(requests)
                self.assertTrue(authority.db.has_platform_message_id(sid, admitted['admissionId']))

    async def test_native_replay_gap_closes_socket_instead_of_silently_dropping_events(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                live = authority.sessions[sid]
                # Force the real fanout overflow path without holding a writer or sending large data.
                self.assertTrue(live.event_stream.fanout.transports())
                live.event_stream.publish(sid, {'fixture': 'x' * (4 * 1024 * 1024)})
                try:
                    result = await ws.receive(timeout=2)
                except asyncio.TimeoutError:
                    self.fail('native overflow did not close the dialect peer')
                self.assertEqual((result.type, result.data), (WSMsgType.CLOSE, 1011))
            async with socket(client) as ws:
                self.assertIn('result', await call(ws, 'initialize', INITIALIZE))
                resumed = live_snapshot(await call(ws, 'session/resume', {'sessionId': sid}))
                self.assertIs(resumed['eventsReplayed'], False)

    async def test_native_tool_error_does_not_settle_follow_up_model_turn(self):
        not_present = str(get_hermes_home() / 'fixture-no-such-file')
        async with model_gateway(first_tool=('read_file', {'path': not_present})) as (client, _, _, requests, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                receipt = (await peer.call('_hermes/submit', prompt(sid, 'tool-error')))['result']
                started = await peer.event('tool.start', 'tool-error')
                failed = await peer.event('tool.complete', 'tool-error')
                self.assertEqual(started['payload']['tool_id'], failed['payload']['tool_id'])
                self.assertIs(failed['payload']['is_error'], True)
                done = await peer.event('message.complete', 'tool-error')
                self.assertEqual(done['admissionId'], receipt['admissionId'])
                self.assertGreater(done['sequence'], failed['sequence'])
                self.assertEqual(done['durableOutcome'], 'completed')
                self.assertEqual(len(requests), 2)

    async def test_external_drain_does_not_create_new_sessions_or_admissions(self):
        async with model_gateway(hold=True) as (client, authority, runner, _, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                runner._enter_external_drain()
                for method, params in (('session/new', {}), ('_hermes/submit', prompt(sid, 'drain'))):
                    reply = await call(ws, method, params)
                    self.assertIn('error', reply)
                    self.assertEqual(reply['error']['data'], {'reason': 'runtime_draining'})
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])
                release.set()

    async def test_application_shutdown_closes_open_dialect_socket(self):
        async with gateway() as (client, authority, _, runner):
            async with socket(client) as ws:
                sid = await open_session(ws)
                adapter = runner.adapters[Platform.API_SERVER]
                assert isinstance(adapter, APIServerAdapter)
                app = adapter._app
                self.assertIsNotNone(app)
                assert app is not None
                await app.shutdown()
                try:
                    closed = await ws.receive(timeout=2)
                except asyncio.TimeoutError:
                    self.fail('application shutdown did not close the dialect socket')
                self.assertEqual((closed.type, closed.data), (WSMsgType.CLOSE, 1001))
                async with asyncio.timeout(2):
                    while authority.sessions[sid].subscribers:
                        await asyncio.sleep(.01)

    async def test_invalid_unicode_prompt_cannot_reach_native_storage(self):
        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                for params, expected_field in ((prompt(sid, 'bad-text', '\ud800'), 'prompt[0].text'),
                                               (prompt(sid, '\ud800'), 'requestId')):
                    reply = await call(ws, '_hermes/submit', params)
                    self.assertEqual(reply.get('error', {}).get('data', {}).get('field'), expected_field, reply)
                    self.assertEqual(reply['error']['code'], -32602)
                self.assertEqual(list_session_admissions(authority.db, session_id=sid, pending_only=False), [])
                self.assertIn('result', await call(ws, 'session/new', {}))

    async def test_resume_after_owner_replacement_reads_native_terminal_receipt(self):
        async with model_gateway() as (client, _, _, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                admitted = (await peer.call('_hermes/submit', prompt(sid, 'before-restart')))['result']
                done = await peer.event('message.complete', 'before-restart')
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                snap = live_snapshot(await peer.call('session/resume', {'sessionId': sid}))
                self.assertEqual(snap['pending'], [])
                self.assertGreater(snap['authorityEpoch'], done['authorityEpoch'])
                self.assertNotEqual(snap['replayEpoch'], done['replayEpoch'])
                self.assertIs(snap['eventsReplayed'], False)
                receipt = (await peer.call('_hermes/receipt', {'sessionId': sid,
                                                               'admissionId': admitted['admissionId']}))['result']
                self.assertEqual((receipt['requestId'], receipt['status'], receipt['outcome']),
                                 ('before-restart', 'terminal', 'completed'))
                self.assertTrue(authority.db.has_platform_message_id(sid, admitted['admissionId']))
                self.assertEqual(requests, [])

    async def test_lost_native_claim_resumes_as_unknown_not_as_success_or_reexecution(self):
        from hermes_state_runtime import admit_session_input, claim_session_input

        async with gateway() as (client, authority, _, _):
            async with socket(client) as ws:
                sid = await open_session(ws)
                # Create a lost-claim fixture through the real store primitives, not a plugin patch
                # or direct SQL. The test leaves the committed claim unexecuted on owner teardown.
                row = await asyncio.to_thread(admit_session_input, authority.db, epoch=authority.epoch,
                    principal_id='hermes-acp-dialect', session_id=sid, request_id='lost',
                    payload={'text': 'fixture lost claim'})
                claimed = await asyncio.to_thread(claim_session_input, authority.db, epoch=authority.epoch,
                                                  session_id=sid)
                assert isinstance(claimed, dict) and claimed['admission_id'] == row['admission_id']
        async with model_gateway() as (client, authority, _, requests, _):
            async with socket(client) as ws:
                await call(ws, 'initialize', INITIALIZE)
                snapshot = live_snapshot(await call(ws, 'session/resume', {'sessionId': sid}))
                self.assertEqual((snapshot['executionState'], snapshot['eventsReplayed']), ('unknown', False))
                lost, = snapshot['pending']
                self.assertEqual((lost['admissionId'], lost['requestId'], lost['status']),
                                 (row['admission_id'], 'lost', 'unknown'))
                denied = await call(ws, '_hermes/cancel', {'sessionId': sid, 'admissionId': lost['admissionId']})
                self.assertEqual(denied['error']['data']['reason'], 'unknown_execution')
                self.assertFalse(authority.db.has_platform_message_id(sid, lost['admissionId']))
                self.assertEqual(requests, [])

    async def test_initialize_without_authority_does_not_advertise_work(self):
        async with gateway(owner=False) as (client, _, _, _):
            async with socket(client) as ws:
                reply = await call(ws, 'initialize', INITIALIZE)
                self.assertEqual(reply.get('error', {}).get('data'), {'reason': 'profile_mismatch'}, reply)
                reply = await call(ws, 'session/new', {})
                self.assertEqual(reply['error']['data']['reason'], 'not_initialized')

    async def test_dialect_credential_fails_closed_when_missing_or_placeholder(self):
        for token in (None, 'x' * 64):
            async with gateway(dialect_token=token) as (client, _, _, _):
                with self.assertRaises(WSServerHandshakeError) as denied:
                    async with socket(client, token=token):
                        self.fail('missing or placeholder secret must not authenticate')
                self.assertEqual(denied.exception.status, 503)

    async def test_error_completion_preserves_native_partial_flags_when_supplied(self):
        # This is a wire fixture using the real publisher, not a claim that this
        # Gateway version emits the legacy failed-turn replay flags on its API lane.
        async with model_gateway(hold=True) as (client, authority, _, _, release):
            async with socket(client) as ws:
                sid = await open_session(ws)
                peer = Peer(ws)
                admission = (await peer.call('_hermes/submit', prompt(sid, 'partial')))['result']
                claim = await peer.event('message.start', 'partial')
                payload = {'text': 'already delivered fragment', 'status': 'error',
                           'partial': True, 'recoverable': True, 'error_retained': False}
                self.assertTrue(authority.publish_execution(sid, claim['executionGeneration'], 'message.complete', payload))
                projected = await peer.event('message.complete', 'partial')
                self.assertEqual(projected['payload'], payload)
                self.assertEqual((projected['admissionId'], projected['replayEpoch']),
                                 (admission['admissionId'], claim['replayEpoch']))
                self.assertIsNone(projected['durableOutcome'])  # fixture is not settled at this point
                release.set()
                done = await peer.event('message.complete', 'partial')
                self.assertEqual(done['durableOutcome'], 'completed')
