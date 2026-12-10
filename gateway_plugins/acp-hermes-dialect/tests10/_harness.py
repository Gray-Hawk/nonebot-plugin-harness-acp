"""Real Hermes 1.0 runtime in a disposable profile: loader, GatewayRunner, API WebSocket.

Only the model HTTP server is a fixture. The plugin is loaded by Hermes's own plugin
manager from the isolated profile's ``plugins/`` directory; sessions, admissions and the
transcript live in that profile's real SQLite store.
"""
import asyncio
import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

PLUGIN = Path(__file__).resolve().parents[1]
STANDARD_PATH = '/acp'
API_KEY = 'disposable-api-test-credential-0002'
DIALECT_TOKEN = 'disposable-dialect-test-credential-0001'
MODEL_KEY = 'disposable-model-key'


def prompt_tokens(body):
    """A usage figure that matches the estimate, so preflight is anchored on real usage."""
    text = json.dumps(body.get('messages') or [], ensure_ascii=False)
    return max(1, len(text) // 4)


def isolated_home():
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    assert home.name == 'hermes' and home.parent.name.startswith('isolated.'), home
    return home


def load_plugin(home):
    folder = home / 'plugins' / PLUGIN.name
    if not folder.exists():
        shutil.copytree(PLUGIN, folder, ignore=shutil.ignore_patterns('tests', 'tests10', '__pycache__'))
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    # Production loads a plugin once per process: a re-entrant force reload would evict the
    # plugin's modules while its hook callbacks stay registered, which no real gateway does.
    if PLUGIN.name not in manager._plugins:
        manager.discover_and_load()
    record = manager._plugins[PLUGIN.name]
    assert not record.error, record.error
    return manager


@asynccontextmanager
async def runtime(*, config=None, hold=False, context_length=65_536, compression=None, on_request=None,
                  model_reply=None):
    """Real AIAgent + gateway owner; the model HTTP server is the only fixture.

    ``hold=True`` keeps each completion open until teardown releases it, so a test can
    observe a turn that is genuinely in flight (a later prompt then queues behind it).
    ``on_request`` observes each completion *before* it is answered (used to prove what was
    already durable when the summary or the model call started).
    ``model_reply`` replaces the completion body entirely (a tool-call turn, for example); it
    gets the decoded request and returns a JSON-serializable chat completion.
    """
    home = isolated_home()
    requests, release = [], asyncio.Event()

    async def completion(request):
        body = await request.json()
        if on_request is not None:
            on_request(body)
        requests.append(body)
        if model_reply is not None:
            reply = model_reply(body)
            choice = (reply.get('choices') or [{}])[0]
            if body.get('stream'):
                # The client always asks for SSE: a tool-call turn is streamed as one delta
                # plus the finish chunk, or the provider client would reject the JSON body.
                response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await response.prepare(request)
                for delta, finish_reason in ((choice.get('message') or {}, None),
                                             ({}, choice.get('finish_reason') or 'stop')):
                    if isinstance(delta.get('tool_calls'), list):
                        delta = {**delta, 'tool_calls': [
                            {'index': index, **call} for index, call in enumerate(delta['tool_calls'])]}
                    chunk = {'id': reply.get('id', 'fixture'), 'object': 'chat.completion.chunk',
                             'model': reply.get('model', 'fixture'), 'choices': [
                                 {'index': 0, 'delta': delta, 'finish_reason': finish_reason}]}
                    await response.write(f'data: {json.dumps(chunk)}\n\n'.encode())
                await response.write(b'data: [DONE]\n\n')
                return response
            return web.json_response(reply)
        if hold:
            await release.wait()
        message = {'role': 'assistant', 'content': 'fixture reply'}
        if body.get('stream'):
            response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await response.prepare(request)
            for delta, finish_reason in ((message, None), ({}, 'stop')):
                chunk = {'id': 'fixture', 'object': 'chat.completion.chunk', 'model': 'fixture',
                         'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}]}
                await response.write(f'data: {json.dumps(chunk)}\n\n'.encode())
            await response.write(b'data: [DONE]\n\n')
            return response
        return web.json_response({'id': 'fixture', 'object': 'chat.completion', 'model': 'fixture',
                                  'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
                                  'usage': {'prompt_tokens': prompt_tokens(body), 'completion_tokens': 3,
                                            'total_tokens': prompt_tokens(body) + 3}})

    model = web.Application()
    model.router.add_post('/v1/chat/completions', completion)

    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority

    async with TestServer(model) as server:
        (home / 'config.yaml').write_text(json.dumps({
            'plugins': {'enabled': [PLUGIN.name], 'isolation': 'in_process'},
            'model': {'default': 'fixture', 'provider': 'custom', 'base_url': str(server.make_url('/v1')),
                      'context_length': context_length},
            'auxiliary': {'title_generation': {'enabled': False}},
            'display': {'streaming': False},
            'compression': {'threshold': 0.95, **(compression or {})},
            'platform_toolsets': {'api_server': ['clarify', 'file']},
            **(config or {}),
        }), encoding='utf-8')
        os.environ['ACP_HERMES_DIALECT_TOKEN'] = DIALECT_TOKEN
        os.environ['API_SERVER_KEY'] = API_KEY
        os.environ['OPENAI_API_KEY'] = MODEL_KEY
        load_plugin(home)
        runner = GatewayRunner()
        authority = await initialize_session_authority(runner, profile_id=str(home), instance_id=uuid.uuid4().hex)
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={
            'host': '127.0.0.1', 'port': 0, 'key': API_KEY}))
        adapter.gateway_runner = runner
        runner.adapters[Platform.API_SERVER] = adapter
        runner._wire_adapter_handlers(adapter)
        try:
            assert await adapter.connect(), 'real APIServerAdapter did not start'
            sock, = adapter._site._server.sockets
            async with ClientSession(base_url=f'http://127.0.0.1:{sock.getsockname()[1]}') as client:
                yield client, authority, requests, release
        finally:
            release.set()
            await adapter.disconnect()
            tasks = [live.task for live in authority.sessions.values() if live.task is not None]
            if tasks:
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 15)
            os.environ.pop('OPENAI_API_KEY', None)


def socket(client):
    return client.ws_connect(STANDARD_PATH, headers={'Authorization': f'Bearer {DIALECT_TOKEN}'})


class Peer:
    """One reader over the socket: frames that are not the awaited reply stay buffered."""

    def __init__(self, ws):
        self.ws = ws
        self.frames = []
        self.counter = 0

    async def wait(self, predicate, timeout=20):
        async with asyncio.timeout(timeout):
            while True:
                for index, frame in enumerate(self.frames):
                    if predicate(frame):
                        return self.frames.pop(index)
                self.frames.append(await self.ws.receive_json())

    async def call(self, method, params, timeout=20):
        self.counter += 1
        rpc_id = self.counter
        await self.ws.send_json({'jsonrpc': '2.0', 'id': rpc_id, 'method': method, 'params': params})
        return await self.wait(lambda frame: frame.get('id') == rpc_id, timeout)

    async def event(self, kind, key, timeout=20):
        """One private-dialect ``_hermes/event`` notification, as its ``params``."""
        frame = await self.wait(
            lambda frame: (frame.get('method') == '_hermes/event'
                           and frame['params']['type'] == kind
                           and frame['params']['requestId'] == key), timeout)
        return frame['params']


async def call(ws, method, params, rpc_id=1, timeout=20):
    await ws.send_json({'jsonrpc': '2.0', 'id': rpc_id, 'method': method, 'params': params})
    async with asyncio.timeout(timeout):
        while True:
            frame = await ws.receive_json()
            if frame.get('id') == rpc_id:
                return frame


async def collect(ws, predicate, timeout=20):
    async with asyncio.timeout(timeout):
        while True:
            frame = await ws.receive_json()
            if predicate(frame):
                return frame


def user_rows(store, session_id):
    return [row for row in store.messages.read_transcript(session_id) if row.role == 'user']


def all_user_rows(store, session_id):
    """Every user row of the logical session, archived and rotated rows included."""
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    tip = store.lineage.tip(session_id) or session_id
    rows = store.messages.read_transcript(tip, TranscriptRead(view=TranscriptView.ALL, include_lineage=True))
    seen, unique = set(), []
    for row in rows:
        if row.id in seen:
            continue
        seen.add(row.id)
        unique.append(row)
    return [row for row in unique if row.role == 'user']


def is_idle(frame):
    update = frame.get('params', {}).get('update') or {}
    return frame.get('method') == 'session/update' and update.get('sessionUpdate') == 'state_update' \
        and update.get('state') == 'idle'


def is_update(frame, kind):
    update = frame.get('params', {}).get('update') or {}
    return frame.get('method') == 'session/update' and update.get('sessionUpdate') == kind


async def wait_idle(peer, timeout=30):
    return await peer.wait(is_idle, timeout=timeout)


async def until(predicate, *, timeout=20, step=0.02):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(step)


def adopted_agent(authority, session_id):
    """The live agent the gateway has for *session_id*: its adopted table, else its cache."""
    for entry in getattr(authority, 'adopted', {}).values():
        if not (isinstance(entry, tuple) and len(entry) == 2) or entry[1] is None:
            continue
        agent = entry[1]
        if getattr(agent, 'session_id', None) == session_id:
            return agent
    try:
        from gateway.session_contract import SessionRef
        agent = authority.agent(SessionRef(authority.profile_id, session_id))
    except Exception:
        return None
    return agent if getattr(agent, 'session_id', None) == session_id else None


async def live_agent(authority, session_id, timeout=20):
    await until(lambda: adopted_agent(authority, session_id) is not None, timeout=timeout)
    return adopted_agent(authority, session_id)


def admissions(store, session_id):
    from gateway.session_authority import admission_row
    return [admission_row(row) for row in store.admissions.list(session_id=session_id, pending_only=False)]


def live_preview(authority):
    """The standard ``Preview`` of the connection the authority currently has attached."""
    for transport in reversed(list(authority.events.values())):
        preview = getattr(transport, 'standard', None)
        if preview is not None:
            return preview
    raise AssertionError('no standard connection is attached to the authority')
