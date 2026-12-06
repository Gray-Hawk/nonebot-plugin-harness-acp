"""Pinned public ACP v2 Preview verification; see tests/README.md."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import unittest

from aiohttp import web

from tests.acp_wire_validation import StandardWire, WireError, upstream

INFO = {'name': 'schema-test', 'version': '1'}
TEXT = [{'type': 'text', 'text': 'canonical user text'}]
SYSTEM = [{'type': 'text', 'text': text} for text in ('first system block', 'second system block')]


def request(method, params, id_=1):
    return {'jsonrpc': '2.0', 'id': id_, 'method': method, 'params': params}


def result(value, id_=1):
    return {'jsonrpc': '2.0', 'id': id_, 'result': value}


class StandardValidation(unittest.TestCase):
    def test_response_uses_originating_method_and_direction(self):
        v = StandardWire()
        v.frame('client', request('session/prompt', {'sessionId': 's', 'prompt': TEXT}))
        v.frame('agent', request('session/request_permission', {
            'sessionId': 's', 'title': 'fixture',
            'options': [{'optionId': 'no', 'name': 'Deny', 'kind': 'reject_once'}],
        }))
        with self.assertRaisesRegex(WireError, 'PromptResponse'):
            v.frame('agent', result({'stopReason': 'end_turn'}))
        with self.assertRaisesRegex(WireError, 'RequestPermissionResponse'):
            v.frame('client', result({'messageId': 'm1'}))
        v.frame('agent', result({'messageId': 'm1'}))
        v.frame('client', result({'outcome': {'outcome': 'cancelled'}}))
        v.finish()

    def test_unknown_reserved_method_and_cross_lane_metadata_are_rejected(self):
        for frame in (
            request('unknown/receipt', {}),
            request('_unnamespaced/receipt', {}),
            request('session/prompt', {'sessionId': 's', 'prompt': TEXT, '_meta': {'notNamespaced': 'fixture'}}),
            request('session/prompt', {'sessionId': 's', 'prompt': TEXT, 'requestId': 'n'}),
            request('session/new', {'cwd': '/fixture', 'systemPrompt': {
                'mode': 'append', 'content': SYSTEM, '_meta': {'invalidLayout': 'fixture'},
            }}),
            request('session/prompt', {'sessionId': 's', 'prompt': TEXT, '_meta': {'turn': {'requestId': 'n'}}}),
        ):
            with self.subTest(frame=frame), self.assertRaises(WireError):
                StandardWire().frame('client', frame)

    def test_agent_private_capability_and_client_private_reply_are_not_standard(self):
        v = StandardWire()
        v.frame('client', request('initialize', {'protocolVersion': 2, 'info': INFO}))
        with self.assertRaisesRegex(WireError, 'private'):
            v.frame('agent', result({'protocolVersion': 2, 'info': INFO, 'capabilities': {
                '_meta': {'privateCapability': True},
            }}))
        v.frame('agent', result({'protocolVersion': 2, 'info': INFO}))
        v.frame('agent', request('session/request_permission', {
            'sessionId': 's', 'title': 'fixture', 'options': [{'optionId': 'no', 'name': 'Deny', 'kind': 'reject_once'}],
        }))
        with self.assertRaisesRegex(WireError, 'private'):
            v.frame('client', result({'outcome': {'outcome': 'cancelled'}, '_meta': {'turn': {'requestId': 'n'}}}))
        v.frame('client', result({'outcome': {'outcome': 'cancelled'}}))
        v.finish()

    def test_schema_wrong_type_cannot_pass_as_an_open_variant(self):
        v = StandardWire()
        with self.assertRaises(WireError):
            v.frame('agent', {'jsonrpc': '2.0', 'method': 'session/update', 'params': {
                'sessionId': 's', 'update': {'sessionUpdate': 'agent_message_chunk',
                                            'content': TEXT[0]},  # required messageId missing
            }})

    def test_malformed_envelopes_and_orphan_response_fail(self):
        for frame in ([], request('initialize', {}, None), request('initialize', {}, True),
                      result({}), {**result({}), 'error': {'code': -1, 'message': 'mixed'}}):
            with self.subTest(frame=frame), self.assertRaises(WireError):
                StandardWire().frame('client', frame)

    def test_documented_custom_method_and_metadata_do_not_change_core_shape(self):
        v = StandardWire()
        v.frame('client', request('_com.example/probe', {'demo': 1}))
        v.frame('agent', result({'demo': 2}))
        v.frame('client', request('session/prompt', {
            'sessionId': 's', 'prompt': TEXT, '_meta': {'com.example/requestId': 'm'},
        }))
        v.frame('agent', result({'messageId': 'm1'}))
        v.finish()


@asynccontextmanager
async def peer(handler, *, path='/acp', protocols=()):
    done = asyncio.get_running_loop().create_future()

    async def handle(req):
        ws = web.WebSocketResponse(protocols=protocols)
        if path == '/acp':
            ws.headers['Acp-Connection-Id'] = 'fixture'
        await ws.prepare(req)
        try:
            await handler(ws)
            done.set_result(None)
        except Exception as exc:
            done.set_result(exc)
        finally:
            await ws.close()
        return ws

    app = web.Application()
    app.router.add_get(path, handle)
    runner = web.AppRunner(app, shutdown_timeout=1)
    await runner.setup()
    try:
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        try:
            yield f'ws://127.0.0.1:{runner.addresses[0][1]}{path}'
        except Exception as exc:
            if done.done() and (peer_error := done.result()) is not None:
                raise peer_error from exc
            raise
        if (peer_error := await asyncio.wait_for(done, 3)) is not None:
            raise peer_error
    finally:
        await runner.cleanup()


class Exchange:
    """Validate both directions and optionally retain their original JSON text."""
    def __init__(self, wire):
        self.wire = wire
        self.lines = []

    def observe(self, side, raw):
        frame = self.wire.text(side, raw)
        self.lines.append(f'{side}\t{raw}\n')
        return frame

    async def recv(self, ws, method=None):
        frame = self.observe('client', await ws.receive_str(timeout=2))
        if frame.get('method') != method:
            raise AssertionError(f'expected client method {method!r} (None for response)')
        return frame

    async def send(self, ws, frame):
        raw = json.dumps(frame, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        self.observe('agent', raw)
        await ws.send_str(raw)

    async def answer(self, ws, method, payload):
        frame = await self.recv(ws, method)
        await self.send(ws, result(payload, frame['id']))
        return frame['params']

    def finish(self, filename):
        self.wire.finish()
        if directory := os.getenv('ACP_WIRE_CAPTURE_DIR'):
            (Path(directory) / filename).write_text(''.join(self.lines), encoding='utf-8')


class StandardLoopback(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        upstream()  # Don't compile the meta-schema inside the WebSocket handler.

    async def test_actual_client_frames_against_pinned_upstream_payload_schema(self):
        from nonebot_plugin_harness_acp.core.acp.v2 import V2Client

        exchange = Exchange(StandardWire())
        observations = []
        permissions = []
        permission_params = {'sessionId': 's', 'title': 'Fixture permission', 'options': [
            {'optionId': 'allow', 'name': 'Allow once', 'kind': 'allow_once'},
            {'optionId': 'deny', 'name': 'Deny', 'kind': 'reject_once'},
        ]}

        async def script(ws):
            self.assertIsNone(ws.ws_protocol)
            init = await exchange.answer(ws, 'initialize', {
                'protocolVersion': 2, 'info': INFO, 'capabilities': {'session': {'systemPrompt': {}}},
            })
            self.assertEqual(init['protocolVersion'], 2)
            new = await exchange.answer(ws, 'session/new', {'sessionId': 's'})
            self.assertEqual(new, {'cwd': '/fixture', 'systemPrompt': {'mode': 'append', 'content': SYSTEM}})
            submitted = await exchange.recv(ws, 'session/prompt')
            self.assertEqual(submitted['params'], {'sessionId': 's', 'prompt': TEXT, 'idempotencyKey': 'test'})
            # Hold the insertion reply as a barrier; neither side can confuse
            # the reverse permission request/reply with the outstanding prompt.
            await exchange.send(ws, request('session/request_permission', permission_params, submitted['id']))
            self.assertEqual(await exchange.recv(ws), result({
                'outcome': {'outcome': 'selected', 'optionId': 'deny'},
            }, submitted['id']))
            await exchange.send(ws, result({'messageId': 'm1'}, submitted['id']))
            await exchange.send(ws, {'jsonrpc': '2.0', 'method': 'session/update', 'params': {
                'sessionId': 's', 'update': {'sessionUpdate': 'user_message', 'messageId': 'm1', 'content': TEXT},
            }})
            await exchange.recv(ws, 'session/cancel')
            await exchange.answer(ws, 'session/close', {})

        async def choose(sid, params):
            permissions.append((sid, params))
            return 'deny'

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_update=lambda sid, u: observations.append((sid, u)),
                                             on_permission=choose) as client:
                sid = await client.new_session('/fixture', system_prompt=SYSTEM)
                self.assertEqual(await client.prompt(sid, TEXT, idempotency_key='test'), 'm1')
                await client.cancel(sid)
                await client.close_session(sid)
        self.assertEqual(permissions, [('s', permission_params)])
        self.assertEqual(observations, [('s', {'sessionUpdate': 'user_message', 'messageId': 'm1', 'content': TEXT})])
        exchange.finish('standard-duplex.tsv')
