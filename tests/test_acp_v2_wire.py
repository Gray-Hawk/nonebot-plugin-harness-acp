"""Real loopback WebSocket; the peer is a scripted ACP v2 Agent."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import unittest

from aiohttp import web

from tests import _bootstrap  # noqa: F401

FIXTURE_PROMPT = [{'type': 'text', 'text': 'fixture'}]

@asynccontextmanager
async def peer(script, *, redirect=False, connections=1):
    done = asyncio.get_running_loop().create_future()
    remaining = connections

    async def handle(request):
        nonlocal remaining
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        try:
            await script(ws)
        except Exception as exc:
            if not done.done():
                done.set_exception(exc)
        else:
            remaining -= 1
            if not remaining and not done.done():
                done.set_result(None)
        finally:
            await ws.close()
        return ws

    app = web.Application()
    if redirect:
        async def redirect_request(_request):
            return web.Response(status=302, headers={'Location': '/not-acp'})
        app.router.add_get('/acp', redirect_request)
        app.router.add_get('/not-acp', handle)
    else:
        app.router.add_get('/acp', handle)
    runner = web.AppRunner(app, shutdown_timeout=1)
    await runner.setup()
    try:
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = runner.addresses[0][1]
        yield f'ws://127.0.0.1:{port}/acp'
        if not redirect or done.done():
            await asyncio.wait_for(done, 3)
    finally:
        await runner.cleanup()
        if done.done() and not done.cancelled():
            done.exception()


async def answer(ws, request, result):
    await ws.send_json({'jsonrpc': '2.0', 'id': request['id'], 'result': result})


async def fail(ws, request, code, message, data=None):
    await ws.send_json({'jsonrpc': '2.0', 'id': request['id'],
                        'error': {'code': code, 'message': message, 'data': data}})


async def receive(ws, method, params):
    req = await ws.receive_json(timeout=2)
    assert (req['method'], req['params']) == (method, params), req
    return req


async def update(ws, session, kind, **fields):
    await ws.send_json({'jsonrpc': '2.0', 'method': 'session/update', 'params': {
        'sessionId': session, 'update': {'sessionUpdate': kind, **fields},
    }})


async def handshake(ws, *, version=2, capabilities=None):
    req = await ws.receive_json(timeout=2)
    assert req == {
        'jsonrpc': '2.0', 'id': req['id'], 'method': 'initialize',
        'params': {'protocolVersion': 2, 'capabilities': {},
                   'info': {'name': 'nonebot-acp-client', 'version': '0.1.0'}},
    }
    await answer(ws, req, {'protocolVersion': version,
                          'capabilities': {'session': {}} if capabilities is None else capabilities,
                          'info': {'name': 'fake', 'version': '1'}})


class InitializeTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_websocket_endpoint_is_not_redirected(self):
        from nonebot_plugin_harness_acp.core.acp import ACPDisconnected, V2Client

        async def script(ws):
            await handshake(ws)
            await ws.receive(timeout=2)

        async with peer(script, redirect=True) as url:
            with self.assertRaises(ACPDisconnected):
                async with await V2Client.connect(url, timeout=2):
                    self.fail('redirected away from the configured /acp endpoint')

    async def test_optional_omitted_capabilities_default_to_no_capabilities(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        async def script(ws):
            req = await ws.receive_json(timeout=2)
            await answer(ws, req, {'protocolVersion': 2, 'info': {'name': 'fake', 'version': '1'}})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                self.assertFalse(acp.supports_resume)

    async def test_v2_handshake_does_not_advertise_unimplemented_client_features(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        async def script(ws):
            await handshake(ws, capabilities={'session': {'prompt': {'image': {}}}})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                self.assertEqual(acp.capabilities, {'session': {'prompt': {'image': {}}}})
                self.assertTrue(acp.supports_resume)

    async def test_v2_rejects_invalid_or_unsupported_version_and_closes(self):
        from nonebot_plugin_harness_acp.core.acp import ACPError, V2Client

        for version in (1, 3, 2.0, True, None):
            with self.subTest(version=version):
                async def script(ws):
                    await handshake(ws, version=version)
                    self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

                async with peer(script) as url:
                    with self.assertRaisesRegex(ACPError, 'version'):
                        await V2Client.connect(url, timeout=2)

    async def test_batches_and_invalid_request_ids_never_resolve_pending_calls(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        async def script(ws):
            initialize = await ws.receive_json(timeout=2)
            await ws.send_bytes(b'[{}]')  # The WebSocket profile ignores binary frames.
            for invalid in ([{'method': 'x'}], {'id': False}, {'id': 0.0},
                            {'id': None}, {'id': {}}, {'id': []}):
                if isinstance(invalid, dict):
                    invalid.update(jsonrpc='2.0', method='unknown')
                await ws.send_json(invalid)
                error = await ws.receive_json(timeout=2)
                self.assertIsNone(error['id'])
                self.assertEqual(error['error']['code'], -32600)
            # Malformed responses themselves are never answered or used to resolve the call.
            await ws.send_json({'jsonrpc': '2.0', 'id': False, 'result': {'protocolVersion': 1}})
            await answer(ws, initialize, {'protocolVersion': 2, 'capabilities': {'session': {}},
                                          'info': {'name': 'fake', 'version': '1'}})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2):
                pass


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_active_state_sent_after_response_is_not_lost(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            await update(ws, 's', 'state_update', state='running')
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        observed = asyncio.Event()
        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_update=lambda _sid, _event: observed.set()) as acp:
                sid = await acp.new_session('/workspace')
                await asyncio.wait_for(observed.wait(), 0.5)
                self.assertEqual(acp.sessions[sid].state, 'running')

    async def test_config_option_dispatches_only_advertised_options(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        disabled = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        enabled = {**disabled, 'currentValue': True}

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}),
                         {'sessionId': 's', 'configOptions': [disabled]})
            req = await receive(ws, 'session/set_config_option', {
                'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True,
            })
            await answer(ws, req, {'configOptions': [enabled]})
            await update(ws, 's', 'config_option_update', configOptions=[disabled])
            await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                sid = await acp.new_session('/workspace')
                with self.assertRaises(ACPRequestError):
                    await acp.set_config_option(sid, 'not-advertised', True)
                self.assertEqual(await acp.set_config_option(sid, 'flag', True), [enabled])
                await acp.list_sessions()
                self.assertEqual(acp.sessions[sid].config_options, [disabled])

    async def test_first_resume_syncs_options_without_sending_config_changes(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        disabled = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        enabled = {**disabled, 'currentValue': True}
        change = {'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True}
        synced = asyncio.Event()
        premature_changes = []

        def on_update(sid, event):
            if sid == 's' and event.get('configOptions') == [disabled]:
                synced.set()

        async def script(ws):
            await handshake(ws)
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'config_option_update', configOptions=[disabled])
            frame = await ws.receive_json(timeout=2)
            while frame['method'] == 'session/set_config_option':
                premature_changes.append(frame['params'])
                await fail(ws, frame, -32002, 'Session not active', {'sessionId': 's'})
                frame = await ws.receive_json(timeout=2)
            self.assertEqual(frame['method'], 'session/list')
            await answer(ws, frame, {'sessions': []})
            await update(ws, 's', 'state_update', state='idle')
            await answer(ws, resume, {'configOptions': [disabled]})
            await answer(ws, await receive(ws, 'session/set_config_option', change), {'configOptions': [enabled]})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_update=on_update) as client:
                resuming = asyncio.create_task(client.resume_session('s', '/workspace'))
                try:
                    await asyncio.wait_for(synced.wait(), 1)
                    self.assertFalse(resuming.done())
                    with self.assertRaises(ACPRequestError) as blocked:
                        await client.set_config_option('s', 'flag', True)
                    self.assertEqual(blocked.exception.code, -32002)
                    await client.list_sessions()
                    await resuming
                finally:
                    if not resuming.done():
                        resuming.cancel()
                        await asyncio.gather(resuming, return_exceptions=True)
                self.assertEqual(await client.set_config_option('s', 'flag', True), [enabled])
        self.assertEqual(premature_changes, [])

    async def test_session_lifecycle_uses_current_resume_snapshot_without_replay(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        async def script(ws):
            await handshake(ws)
            req = await receive(ws, 'session/new', {'cwd': '/workspace'})
            await answer(ws, req, {'sessionId': 's', 'availableCommands': [
                {'type': 'command', 'name': 'test', 'description': 'Run tests'},
            ]})
            req = await receive(ws, 'session/list', {'cwd': '/workspace', 'cursor': 'page-2'})
            await answer(ws, req, {'sessions': [{'sessionId': 's', 'cwd': '/workspace'}]})
            req = await receive(ws, 'session/close', {'sessionId': 's'})
            await answer(ws, req, {})
            req = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'state_update', state='running')
            await answer(ws, req, {'configOptions': []})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                self.assertEqual(await acp.new_session('/workspace'), 's')
                self.assertEqual(acp.sessions['s'].available_commands[0]['name'], 'test')
                self.assertEqual((await acp.list_sessions(cwd='/workspace', cursor='page-2'))['sessions'][0]['sessionId'], 's')
                await acp.close_session('s')
                self.assertNotIn('s', acp.sessions)
                await acp.resume_session('s', '/workspace')
                self.assertEqual(acp.sessions['s'].state, 'running')
                self.assertEqual(acp.sessions['s'].config_options, [])

    async def test_first_resume_syncs_state_before_prompt_is_allowed(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        synced = asyncio.Event()
        premature_prompts = []

        def on_update(sid, event):
            if sid == 's' and event.get('state') == 'running':
                synced.set()

        async def script(ws):
            await handshake(ws)
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'state_update', state='running')
            # A list request releases resume and proves exactly which frames
            # went out before activation, without racing a timer.
            frame = await ws.receive_json(timeout=2)
            while frame.get('method') == 'session/prompt':
                premature_prompts.append(frame['params']['sessionId'])
                await fail(ws, frame, -32002, 'Session not active', {'sessionId': 's'})
                frame = await ws.receive_json(timeout=2)
            self.assertEqual(frame.get('method'), 'session/list')
            await answer(ws, frame, {'sessions': []})
            await answer(ws, resume, {})
            prompt = await receive(ws, 'session/prompt', {
                'sessionId': 's', 'prompt': FIXTURE_PROMPT, 'idempotencyKey': 'setup-key',
            })
            await answer(ws, prompt, {'messageId': 'inserted'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_update=on_update) as client:
                resuming = asyncio.create_task(client.resume_session('s', '/workspace'))
                try:
                    await asyncio.wait_for(synced.wait(), 1)
                    self.assertFalse(resuming.done())
                    with self.assertRaises(ACPRequestError) as blocked:
                        await client.prompt('s', [{'type': 'text', 'text': 'too early'}],
                                            idempotency_key='setup-key')
                    self.assertEqual(blocked.exception.code, -32002)
                    await client.list_sessions()
                    await resuming
                finally:
                    if not resuming.done():
                        resuming.cancel()
                        await asyncio.gather(resuming, return_exceptions=True)
                self.assertEqual(client.sessions['s'].state, 'running')
                self.assertEqual(await client.prompt('s', FIXTURE_PROMPT, idempotency_key='setup-key'), 'inserted')
        self.assertEqual(premature_prompts, [])

    async def test_concurrent_first_resumes_keep_attachment_until_last_reply(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        for second_succeeds in (True, False):
            with self.subTest(second_succeeds=second_succeeds):
                first_seen = asyncio.Event()
                states = []

                async def script(ws):
                    await handshake(ws)
                    first = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/first'})
                    first_seen.set()
                    second = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/second'})
                    await fail(ws, first, -32602, 'First workspace rejected')
                    await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})
                    await update(ws, 's', 'state_update', state='idle')
                    if second_succeeds:
                        await answer(ws, second, {})
                        frame = await ws.receive(timeout=2)
                        if frame.type.name == 'TEXT':
                            self.assertEqual((frame.json()['method'], frame.json()['params']), (
                                'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT},
                            ))
                            await answer(ws, frame.json(), {'messageId': 'inserted'})
                            frame = await ws.receive(timeout=2)
                        self.assertEqual(frame.type.name, 'CLOSE')
                    else:
                        await fail(ws, second, -32602, 'Second workspace rejected')
                        await update(ws, 's', 'state_update', state='running')
                        await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})
                        self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

                def on_update(sid, event):
                    if sid == 's' and event['sessionUpdate'] == 'state_update':
                        states.append(event['state'])

                async with peer(script) as url:
                    async with await V2Client.connect(url, timeout=2, on_update=on_update) as client:
                        first = asyncio.create_task(client.resume_session('s', '/first'))
                        await asyncio.wait_for(first_seen.wait(), 1)
                        second = asyncio.create_task(client.resume_session('s', '/second'))
                        with self.assertRaises(ACPRequestError) as first_error:
                            await first
                        self.assertEqual(first_error.exception.code, -32602)
                        await client.list_sessions()  # send the second snapshot only after first has failed
                        if second_succeeds:
                            await second
                            try:
                                inserted = await client.prompt('s', FIXTURE_PROMPT)
                            except ACPRequestError as exc:
                                inserted = exc.code
                            self.assertEqual(inserted, 'inserted')
                        else:
                            with self.assertRaises(ACPRequestError) as second_error:
                                await second
                            self.assertEqual(second_error.exception.code, -32602)
                            self.assertNotIn('s', client.sessions)
                            await client.list_sessions()
                self.assertEqual(states, ['idle'])

    async def test_late_resume_success_does_not_change_a_replaced_attachment(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        old_resume_seen = asyncio.Event()
        fresh = {'configId': 'fresh', 'type': 'boolean', 'currentValue': False, 'name': 'Fresh'}
        stale = {**fresh, 'configId': 'stale'}

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            old_resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/old'})
            old_resume_seen.set()
            await answer(ws, await receive(ws, 'session/close', {'sessionId': 's'}), {})
            replacement = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'state_update', state='idle')
            await answer(ws, replacement, {'configOptions': [fresh]})
            await answer(ws, old_resume, {'configOptions': [stale]})
            prompt = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
            await answer(ws, prompt, {'messageId': 'replacement'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                await client.new_session('/workspace')
                old_resume = asyncio.create_task(client.resume_session('s', '/old'))
                await asyncio.wait_for(old_resume_seen.wait(), 1)
                await client.close_session('s')
                await client.resume_session('s', '/workspace')
                try:
                    await old_resume
                except ACPRequestError as exc:
                    old_outcome = exc.code
                else:
                    old_outcome = None
                self.assertEqual(client.sessions['s'].config_options, [fresh])
                self.assertEqual(await client.prompt('s', FIXTURE_PROMPT), 'replacement')
        self.assertEqual(old_outcome, -32002)

    async def test_active_session_can_prompt_while_resume_is_pending(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        resume_seen = asyncio.Event()
        release_resume = asyncio.Event()

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            resume_seen.set()
            prompt = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
            await answer(ws, prompt, {'messageId': 'still-active'})
            await asyncio.wait_for(release_resume.wait(), 2)
            await update(ws, 's', 'state_update', state='running')
            await answer(ws, resume, {})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                await client.new_session('/workspace')
                resuming = asyncio.create_task(client.resume_session('s', '/workspace'))
                try:
                    await asyncio.wait_for(resume_seen.wait(), 1)
                    self.assertEqual(await client.prompt('s', FIXTURE_PROMPT), 'still-active')
                    self.assertFalse(resuming.done())
                finally:
                    release_resume.set()
                    await resuming

    async def test_active_resume_keeps_tool_preview_until_ordered_clear(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        previews = []
        previews_checked = asyncio.Event()

        async def permission(sid, params):
            tool = params['subject']['toolCall']
            previews.append((sid, tool.get('title'), tool.get('rawInput')))
            return None

        async def request_preview(ws, sid, key):
            await ws.send_json({'jsonrpc': '2.0', 'id': key, 'method': 'session/request_permission',
                                'params': {'sessionId': sid, 'title': 'Read fixture?',
                                           'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 'same'}},
                                           'options': [{'name': 'Allow once', 'optionId': 'a', 'kind': 'allow_once'}]}})
            reply = await ws.receive_json(timeout=2)
            self.assertEqual(reply, {'jsonrpc': '2.0', 'id': key,
                                     'result': {'outcome': {'outcome': 'cancelled'}}})

        async def script(ws):
            await handshake(ws)
            for sid in ('s', 'other'):
                await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': sid})
                await update(ws, sid, 'state_update', state='running')
            await update(ws, 's', 'tool_call_update', toolCallId='same', title='original',
                         rawInput={'path': '/workspace/readme'})
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'tool_call_update', toolCallId='same', title='renamed')
            await update(ws, 's', 'state_update', state='running')
            await answer(ws, resume, {})
            await request_preview(ws, 's', 'after-resume')
            await request_preview(ws, 'other', 'other-session')
            await update(ws, 's', 'tool_call_update', toolCallId='same', rawInput=None)
            await request_preview(ws, 's', 'after-clear')
            previews_checked.set()
            await answer(ws, await receive(ws, 'session/close', {'sessionId': 's'}), {})
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'state_update', state='idle')
            await answer(ws, resume, {})
            await request_preview(ws, 's', 'after-reattach')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=1, on_permission=permission) as client:
                await client.new_session('/workspace')
                await client.new_session('/workspace')
                await client.resume_session('s', '/workspace')
                await asyncio.wait_for(previews_checked.wait(), 1)
                await client.close_session('s')
                await client.resume_session('s', '/workspace')
                await client.wait_disconnected()
        self.assertEqual(previews, [('s', 'renamed', {'path': '/workspace/readme'}),
                                    ('other', None, None), ('s', 'renamed', None), ('s', None, None)])

    async def test_resume_reports_unknown_session_and_leaves_no_local_entry(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        async def script(ws):
            await handshake(ws)
            req = await receive(ws, 'session/resume', {'sessionId': 'absent', 'cwd': '/workspace'})
            await fail(ws, req, -32002, 'Session not found', {'sessionId': 'absent'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                with self.assertRaises(ACPRequestError) as error:
                    await acp.resume_session('absent', '/workspace')
                self.assertEqual(error.exception.code, -32002)
                self.assertNotIn('absent', acp.sessions)

    async def test_missing_active_resume_detaches_before_following_updates_and_permissions(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        allow_other, replies_received = asyncio.Event(), asyncio.Event()
        entered = asyncio.Queue()
        updates, replies, sent_prompts = [], {}, []

        async def permission(sid, params):
            entered.put_nowait((sid, params['title']))
            if params['title'] == 'pending' and sid == 'gone':
                await asyncio.Future()
            if sid == 'other':
                await allow_other.wait()
            return 'allow'

        async def request_permission(ws, sid, key, title):
            await ws.send_json({'jsonrpc': '2.0', 'id': key, 'method': 'session/request_permission', 'params': {
                'sessionId': sid, 'title': title,
                'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 'fixture'}},
                'options': [{'name': 'Allow once', 'kind': 'allow_once', 'optionId': 'allow'}],
            }})

        async def script(ws):
            await handshake(ws)
            for sid in ('gone', 'other'):
                await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': sid})
                await request_permission(ws, sid, f'pending-{sid}', 'pending')
            params = {'sessionId': 'gone', 'cwd': '/workspace'}
            for code, data in ((-32602, {'sessionId': 'gone'}), (-32002, {'sessionId': 'other'})):
                req = await receive(ws, 'session/resume', params)
                await fail(ws, req, code, 'fixture refusal', data)
            req = await receive(ws, 'session/resume', params)
            await fail(ws, req, -32002, 'Session not found', {'sessionId': 'gone'})
            await update(ws, 'gone', 'tool_call_update', toolCallId='fixture', title='must not leak')
            await request_permission(ws, 'gone', 'late-gone', 'late')
            await update(ws, 'other', 'state_update', state='running')
            async for frame in ws:
                msg = frame.json()
                if msg.get('method') == 'session/prompt':
                    sid = msg['params']['sessionId']
                    sent_prompts.append(sid)
                    if sid == 'gone':
                        await fail(ws, msg, -32002, 'Session not found', {'sessionId': sid})
                    else:
                        await answer(ws, msg, {'messageId': 'inserted-other'})
                else:
                    replies[msg['id']] = msg['result']['outcome']
                    if len(replies) == 3:
                        replies_received.set()

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=1, on_permission=permission,
                                             on_update=lambda sid, _event: updates.append(sid)) as client:
                for sid in ('gone', 'other'):
                    self.assertEqual(await client.new_session('/workspace'), sid)
                self.assertEqual({await asyncio.wait_for(entered.get(), 1) for _ in range(2)},
                                 {('gone', 'pending'), ('other', 'pending')})
                for code in (-32602, -32002):
                    with self.assertRaises(ACPRequestError) as refusal:
                        await client.resume_session('gone', '/workspace')
                    self.assertEqual(refusal.exception.code, code)
                    self.assertEqual(set(client.sessions), {'gone', 'other'})
                with self.assertRaises(ACPRequestError) as missing:
                    await client.resume_session('gone', '/workspace')
                self.assertEqual((missing.exception.code, missing.exception.data), (-32002, {'sessionId': 'gone'}))
                with self.assertRaises(ACPRequestError) as orphan:
                    await client.prompt('gone', FIXTURE_PROMPT)
                self.assertEqual(orphan.exception.code, -32002)
                allow_other.set()
                self.assertEqual(await client.prompt('other', FIXTURE_PROMPT), 'inserted-other')
                self.assertEqual(sent_prompts, ['other'])
                self.assertEqual(set(client.sessions), {'other'})
                await asyncio.wait_for(replies_received.wait(), 1)
                self.assertTrue(entered.empty(), 'the late permission must not reach the callback')
        self.assertEqual(updates, ['other'])
        self.assertEqual(replies, {'pending-gone': {'outcome': 'cancelled'},
                                   'late-gone': {'outcome': 'cancelled'},
                                   'pending-other': {'outcome': 'selected', 'optionId': 'allow'}})

    async def _exercise_active_request_attachment_loss(self, method):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        option = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        change = {'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True}
        first = {'sessionId': 's', 'prompt': FIXTURE_PROMPT, 'idempotencyKey': 'retry'}
        corrected = [{'type': 'text', 'text': 'corrected'}]
        refusals = ((-32602, {'sessionId': 's'}), (-32002, None),
                    (-32002, {'sessionId': 'other'}), (-32002, {'sessionId': 's'}))
        release, replied = asyncio.Event(), asyncio.Event()
        entered = asyncio.Queue()
        received, updates, stale = {}, [], []

        async def permission(sid, params):
            entered.put_nowait((sid, params['title']))
            await release.wait()
            return 'allow'

        async def ask(ws, sid, title):
            await ws.send_json({'jsonrpc': '2.0', 'id': f'{sid}-{title}',
                                'method': 'session/request_permission', 'params': {
                'sessionId': sid, 'title': title,
                'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 'fixture'}},
                'options': [{'name': 'Allow once', 'kind': 'allow_once', 'optionId': 'allow'}],
            }})

        async def script(ws):
            await handshake(ws)
            for sid in ('s', 'other'):
                await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}),
                             {'sessionId': sid, 'configOptions': [option]})
                await ask(ws, sid, 'pending')
            params = first if method == 'session/prompt' else change
            for code, data in refusals:
                await fail(ws, await receive(ws, method, params), code, 'fixture refusal', data)
            await update(ws, 's', 'state_update', state='running')
            await ask(ws, 's', 'late')
            await update(ws, 'other', 'state_update', state='running')

            while True:
                frame = await ws.receive_json(timeout=2)
                operation = frame.get('method')
                if operation == 'session/list':
                    await answer(ws, frame, {'sessions': []})
                elif operation in ('session/prompt', 'session/set_config_option'):
                    sid = frame['params']['sessionId']
                    if sid == 's':
                        stale.append(operation)
                        await fail(ws, frame, -32002, 'still not attached')
                    else:
                        self.assertEqual((operation, sid), ('session/prompt', 'other'))
                        await answer(ws, frame, {'messageId': 'other-input'})
                elif operation == 'session/resume':
                    self.assertEqual(frame['params'], {'sessionId': 's', 'cwd': '/workspace'})
                    await update(ws, 's', 'state_update', state='idle')
                    await answer(ws, frame, {'configOptions': [option]})
                    break
                else:
                    received[frame['id']] = frame['result']['outcome']
                    if len(received) == 3:
                        replied.set()
            req = await receive(ws, 'session/prompt', {**first, 'prompt': corrected})
            await answer(ws, req, {'messageId': 'corrected-input'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=1, on_permission=permission,
                                             on_update=lambda sid, event: updates.append((sid, event['state']))) as client:
                for sid in ('s', 'other'):
                    self.assertEqual(await client.new_session('/workspace'), sid)
                self.assertEqual({await asyncio.wait_for(entered.get(), 1) for _ in range(2)},
                                 {('s', 'pending'), ('other', 'pending')})
                for code, data in refusals:
                    with self.assertRaises(ACPRequestError) as failure:
                        if method == 'session/prompt':
                            await client.prompt('s', FIXTURE_PROMPT, idempotency_key='retry')
                        else:
                            await client.set_config_option('s', 'flag', True)
                    self.assertEqual((failure.exception.code, str(failure.exception), failure.exception.data),
                                     (code, 'fixture refusal', data))
                with self.assertRaises(ACPRequestError) as prompt_missing:
                    await client.prompt('s', FIXTURE_PROMPT, idempotency_key='retry')
                self.assertEqual(prompt_missing.exception.code, -32002)
                with self.assertRaises(ACPRequestError) as config_missing:
                    await client.set_config_option('s', 'flag', True)
                self.assertEqual(config_missing.exception.code, -32002)
                self.assertEqual(await client.prompt('other', FIXTURE_PROMPT), 'other-input')
                await client.list_sessions()  # Fence the frames following the error.
                release.set()
                await asyncio.wait_for(replied.wait(), 1)
                await client.resume_session('s', '/workspace')
                self.assertEqual(await client.prompt('s', corrected, idempotency_key='retry'), 'corrected-input')

        self.assertEqual(stale, [], 'operations on an invalidated attachment must not reach the wire')
        self.assertEqual(updates, [('other', 'running'), ('s', 'idle')])
        self.assertTrue(entered.empty(), 'late permission must not enter the approval callback')
        self.assertEqual(received, {'s-pending': {'outcome': 'cancelled'}, 's-late': {'outcome': 'cancelled'},
                                    'other-pending': {'outcome': 'selected', 'optionId': 'allow'}})

    async def test_missing_on_prompt_detaches_in_reader_order(self):
        await self._exercise_active_request_attachment_loss('session/prompt')

    async def test_missing_on_config_change_detaches_in_reader_order(self):
        await self._exercise_active_request_attachment_loss('session/set_config_option')

    async def test_active_request_loss_preserves_pending_explicit_resume(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        option = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        change = {'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True}
        original = {'sessionId': 's', 'prompt': FIXTURE_PROMPT, 'idempotencyKey': 'retry'}
        corrected = [{'type': 'text', 'text': 'corrected'}]
        for method, params in (('session/prompt', original), ('session/set_config_option', change)):
            with self.subTest(method=method):
                pending_approval = asyncio.Event()
                release_resume = asyncio.Event()
                seen, states, approvals = [], [], []

                async def permission(_sid, event):
                    approvals.append((event['title'], event['subject']['toolCall'].get('title')))
                    if event['title'] == 'old':
                        pending_approval.set()
                        await asyncio.Future()
                    return 'allow'

                async def ask(ws, title):
                    await ws.send_json({'jsonrpc': '2.0', 'id': title, 'method': 'session/request_permission',
                                        'params': {'sessionId': 's', 'title': title,
                                                   'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 't'}},
                                                   'options': [{'name': 'Allow once', 'kind': 'allow_once',
                                                                'optionId': 'allow'}]}})

                async def script(ws):
                    await handshake(ws)
                    await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}),
                                 {'sessionId': 's', 'configOptions': [option]})
                    await update(ws, 's', 'tool_call_update', toolCallId='t', title='old attachment')
                    await ask(ws, 'old')
                    refused = await receive(ws, method, params)
                    stale = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
                    resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
                    await fail(ws, refused, -32002, 'Old attachment unavailable', {'sessionId': 's'})
                    await ask(ws, 'late')
                    await update(ws, 's', 'config_option_update', configOptions=[option])
                    await update(ws, 's', 'state_update', state='idle')
                    replies = {}
                    while len(replies) < 3:
                        frame = await ws.receive_json(timeout=2)
                        if frame.get('method') == 'session/list':
                            await answer(ws, frame, {'sessions': []})
                            replies['barrier'] = True
                        elif frame.get('method'):
                            seen.append(frame['method'])
                            await fail(ws, frame, -32002, 'Not yet active', {'sessionId': 's'})
                        else:
                            replies[frame['id']] = frame['result']['outcome']
                    self.assertEqual(replies, {'old': {'outcome': 'cancelled'},
                                               'late': {'outcome': 'cancelled'}, 'barrier': True})
                    await asyncio.wait_for(release_resume.wait(), 2)
                    await answer(ws, resume, {'configOptions': [option]})
                    await fail(ws, stale, -32002, 'Late old attachment error', {'sessionId': 's'})
                    frame = await ws.receive(timeout=2)
                    if frame.type.name == 'CLOSE':
                        return  # The RED path closes without a replacement attachment.
                    req = frame.json()
                    self.assertEqual((req['method'], req['params']), ('session/set_config_option', change))
                    await ask(ws, 'fresh')
                    self.assertEqual(await ws.receive_json(timeout=2), {
                        'jsonrpc': '2.0', 'id': 'fresh', 'result': {'outcome': {'outcome': 'selected', 'optionId': 'allow'}},
                    })
                    await answer(ws, req, {'configOptions': [{**option, 'currentValue': True}]})
                    req = await receive(ws, 'session/prompt', {**original, 'prompt': corrected})
                    await answer(ws, req, {'messageId': 'fresh-input'})
                    self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

                def on_update(sid, event):
                    if event['sessionUpdate'] == 'state_update':
                        states.append((sid, event['state']))

                async with peer(script) as url:
                    async with await V2Client.connect(url, timeout=2, on_permission=permission,
                                                     on_update=on_update) as client:
                        await client.new_session('/workspace')
                        await asyncio.wait_for(pending_approval.wait(), 1)
                        refusal = (client.prompt('s', FIXTURE_PROMPT, idempotency_key='retry')
                                   if method == 'session/prompt' else client.set_config_option('s', 'flag', True))
                        refused = asyncio.create_task(refusal)
                        stale = asyncio.create_task(client.prompt('s', FIXTURE_PROMPT))
                        resume = asyncio.create_task(client.resume_session('s', '/workspace'))
                        try:
                            with self.assertRaisesRegex(ACPRequestError, 'Old attachment unavailable') as error:
                                await refused
                            self.assertEqual((error.exception.code, error.exception.data),
                                             (-32002, {'sessionId': 's'}))
                            await client.list_sessions()  # Wait for the pre-response synchronization frames.
                            with self.assertRaises(ACPRequestError) as inactive:
                                await client.prompt('s', FIXTURE_PROMPT, idempotency_key='retry')
                            self.assertEqual(inactive.exception.code, -32002)
                            with self.assertRaises(ACPRequestError) as inactive:
                                await client.set_config_option('s', 'flag', True)
                            self.assertEqual(inactive.exception.code, -32002)
                            snapshot = list(states)
                        finally:
                            release_resume.set()
                            _, resumed = await asyncio.gather(refused, resume, return_exceptions=True)
                            with self.assertRaisesRegex(ACPRequestError, 'Late old attachment error') as late:
                                await stale
                        self.assertEqual((resumed, snapshot), (None, [('s', 'idle')]))
                        self.assertEqual(late.exception.code, -32002)
                        self.assertEqual(await client.set_config_option('s', 'flag', True),
                                         [{**option, 'currentValue': True}])
                        self.assertEqual(await client.prompt('s', corrected, idempotency_key='retry'), 'fresh-input')
                self.assertEqual(seen, [], 'unattached operations must not reach the wire')
                self.assertEqual(approvals, [('old', 'old attachment'), ('fresh', None)])

    async def test_close_acknowledgement_retires_resume_preserved_after_attachment_loss(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        prompt = {'sessionId': 's', 'prompt': FIXTURE_PROMPT}
        begins_close = asyncio.Event()
        states = []

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            refused = await receive(ws, 'session/prompt', prompt)
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            begins_close.set()
            close = await receive(ws, 'session/close', {'sessionId': 's'})
            await fail(ws, refused, -32002, 'Old attachment unavailable', {'sessionId': 's'})
            await update(ws, 's', 'state_update', state='running')
            await answer(ws, close, {})
            await update(ws, 's', 'state_update', state='idle')
            await answer(ws, resume, {})
            await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2,
                                             on_update=lambda _sid, event: states.append(event['state'])) as client:
                await client.new_session('/workspace')
                refused = asyncio.create_task(client.prompt('s', FIXTURE_PROMPT))
                resume = asyncio.create_task(client.resume_session('s', '/workspace'))
                await asyncio.wait_for(begins_close.wait(), 1)
                await client.close_session('s')
                old, resumed = await asyncio.gather(refused, resume, return_exceptions=True)
                await client.list_sessions()
                self.assertIsInstance(old, ACPRequestError)
                self.assertEqual(str(old), 'Old attachment unavailable')
                self.assertIsInstance(resumed, ACPRequestError)
                self.assertNotIn('s', client.sessions)
        self.assertEqual(states, ['running'])

    async def test_missing_response_for_old_request_keeps_replacement_attached(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        option = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        change = {'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True}
        prompt = {'sessionId': 's', 'prompt': FIXTURE_PROMPT}
        for method, params in (('session/prompt', prompt), ('session/set_config_option', change)):
            with self.subTest(method=method):
                old_request_seen, new_permission_seen = asyncio.Event(), asyncio.Event()
                approval_replied = asyncio.Event()
                release_permission = asyncio.Event()

                async def approve(_sid, _params):
                    new_permission_seen.set()
                    await release_permission.wait()
                    return 'allow'

                async def script(ws):
                    await handshake(ws)
                    await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}),
                                 {'sessionId': 's', 'configOptions': [option]})
                    old = await receive(ws, method, params)
                    old_request_seen.set()
                    await answer(ws, await receive(ws, 'session/close', {'sessionId': 's'}), {})
                    resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
                    await answer(ws, resume, {'configOptions': [option]})
                    await ws.send_json({'jsonrpc': '2.0', 'id': 'new-approval',
                                        'method': 'session/request_permission', 'params': {
                        'sessionId': 's', 'title': 'new attachment',
                        'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 'fixture'}},
                        'options': [{'name': 'Allow once', 'kind': 'allow_once', 'optionId': 'allow'}],
                    }})
                    await asyncio.wait_for(new_permission_seen.wait(), 1)
                    await fail(ws, old, -32002, 'old attachment unavailable', {'sessionId': 's'})
                    reply = await ws.receive_json(timeout=2)
                    self.assertEqual(reply, {'jsonrpc': '2.0', 'id': 'new-approval',
                                             'result': {'outcome': {'outcome': 'selected', 'optionId': 'allow'}}})
                    approval_replied.set()
                    await answer(ws, await receive(ws, 'session/prompt', prompt), {'messageId': 'fresh-input'})
                    self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

                async with peer(script) as url:
                    async with await V2Client.connect(url, timeout=1, on_permission=approve) as client:
                        await client.new_session('/workspace')
                        request = (client.prompt('s', FIXTURE_PROMPT) if method == 'session/prompt' else
                                   client.set_config_option('s', 'flag', True))
                        old = asyncio.create_task(request)
                        await asyncio.wait_for(old_request_seen.wait(), 1)
                        await client.close_session('s')
                        await client.resume_session('s', '/workspace')
                        with self.assertRaisesRegex(ACPRequestError, 'old attachment unavailable'):
                            await old
                        release_permission.set()
                        await asyncio.wait_for(approval_replied.wait(), 1)
                        self.assertEqual(await client.prompt('s', FIXTURE_PROMPT), 'fresh-input')

    async def _exercise_late_error_after_resume(self, method):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        option = {'configId': 'flag', 'type': 'boolean', 'currentValue': False, 'name': 'Flag'}
        prompt = {'sessionId': 's', 'prompt': FIXTURE_PROMPT}
        original = {**prompt, 'idempotencyKey': 'retry'}
        change = {'sessionId': 's', 'configId': 'flag', 'type': 'boolean', 'value': True}
        corrected = [{'type': 'text', 'text': 'corrected'}]
        retry = {**original, 'prompt': corrected}
        old_seen, approval_entered = asyncio.Event(), asyncio.Event()
        release, answered = asyncio.Event(), asyncio.Event()
        approvals, prompts = [], []

        async def permission(sid, event):
            self.assertEqual((sid, event['subject']['toolCall'].get('title')), ('s', 'Current operation'))
            approval_entered.set()
            await release.wait()
            return 'allow'

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}),
                         {'sessionId': 's', 'configOptions': [option]})
            # The old request was rejected while s was detached; its reply is delayed.
            old = await receive(ws, method, original if method == 'session/prompt' else change)
            old_seen.set()
            resume = await receive(ws, 'session/resume', {'sessionId': 's', 'cwd': '/workspace'})
            await update(ws, 's', 'state_update', state='idle')
            await answer(ws, resume, {'configOptions': [option]})
            await answer(ws, await receive(ws, 'session/prompt', prompt), {'messageId': 'reactivated'})
            await update(ws, 's', 'state_update', state='running')
            await update(ws, 's', 'tool_call_update', toolCallId='fresh', title='Current operation')
            await ws.send_json({'jsonrpc': '2.0', 'id': 'approval', 'method': 'session/request_permission',
                                'params': {'sessionId': 's', 'title': 'Approve current operation?',
                                           'subject': {'type': 'tool_call', 'toolCall': {'toolCallId': 'fresh'}},
                                           'options': [{'optionId': 'allow', 'kind': 'allow_once', 'name': 'Allow'}]}})
            await asyncio.wait_for(approval_entered.wait(), 2)
            await fail(ws, old, -32002, 'Old request saw no attachment', {'sessionId': 's'})
            reply = await ws.receive_json(timeout=2)
            self.assertEqual(reply['id'], 'approval')
            approvals.append(reply['result']['outcome'])
            answered.set()
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            while (frame := await ws.receive(timeout=2)).type.name == 'TEXT':
                req = frame.json()
                self.assertEqual((req['method'], req['params']), ('session/prompt', retry))
                prompts.append(req['params'])
                await answer(ws, req, {'messageId': 'corrected-after-resume'})
            self.assertEqual(frame.type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_permission=permission) as client:
                await client.new_session('/workspace')
                request = (client.prompt('s', FIXTURE_PROMPT, idempotency_key='retry')
                           if method == 'session/prompt' else client.set_config_option('s', 'flag', True))
                old = asyncio.create_task(request)
                await asyncio.wait_for(old_seen.wait(), 1)
                await client.resume_session('s', '/workspace')
                self.assertEqual(await client.prompt('s', FIXTURE_PROMPT), 'reactivated')
                with self.assertRaisesRegex(ACPRequestError, 'Old request saw no attachment') as missing:
                    await old
                self.assertEqual((missing.exception.code, missing.exception.data), (-32002, {'sessionId': 's'}))
                release.set()
                await asyncio.wait_for(answered.wait(), 1)
                try:
                    result = await client.prompt('s', corrected, idempotency_key='retry')
                except ACPRequestError as exc:
                    result = exc.code
        self.assertEqual((result, prompts, approvals), ('corrected-after-resume', [retry],
                         [{'outcome': 'selected', 'optionId': 'allow'}]))

    async def test_old_prompt_error_does_not_detach_successfully_resumed_session(self):
        await self._exercise_late_error_after_resume('session/prompt')

    async def test_old_config_error_does_not_detach_successfully_resumed_session(self):
        await self._exercise_late_error_after_resume('session/set_config_option')

    async def test_agent_without_sessions_does_not_receive_resume(self):
        from nonebot_plugin_harness_acp.core.acp import ACPError, V2Client

        async def script(ws):
            await handshake(ws, capabilities={'futureCapability': {}})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                self.assertFalse(acp.supports_resume)
                with self.assertRaisesRegex(ACPError, 'sessions'):
                    await acp.resume_session('s', '/workspace')


class PromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_on_close_dismisses_only_matching_session_permissions(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        allow_other, observed_other = asyncio.Event(), asyncio.Event()
        entered = asyncio.Queue()
        updates = []

        async def permission(sid, _params):
            entered.put_nowait(sid)
            if sid == 'closed':
                await asyncio.Future()
            await allow_other.wait()
            return 'allow'

        async def script(ws):
            await handshake(ws)
            for sid in ('closed', 'open'):
                await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': sid})
                await ws.send_json({'jsonrpc': '2.0', 'id': f'approval-{sid}', 'method': 'session/request_permission',
                                    'params': {'sessionId': sid, 'title': 'fixture',
                                               'options': [{'kind': 'allow_once', 'optionId': 'allow'}]}})
            req = await receive(ws, 'session/close', {'sessionId': 'closed'})
            await fail(ws, req, -32002, 'fixture: already gone')
            await update(ws, 'closed', 'state_update', state='running')
            await update(ws, 'open', 'state_update', state='requires_action')
            one = await ws.receive_json(timeout=2)
            self.assertEqual((one['id'], one['result']['outcome']), ('approval-closed', {'outcome': 'cancelled'}))
            two = await ws.receive_json(timeout=2)
            self.assertEqual((two['id'], two['result']['outcome']),
                             ('approval-open', {'outcome': 'selected', 'optionId': 'allow'}))
            observed_other.set()
            await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_permission=permission,
                                             on_update=lambda sid, _event: updates.append(sid)) as client:
                for sid in ('closed', 'open'):
                    self.assertEqual(await client.new_session('/workspace'), sid)
                self.assertEqual({await asyncio.wait_for(entered.get(), 1) for _ in range(2)}, {'closed', 'open'})
                await client.close_session('closed')
                self.assertNotIn('closed', client.sessions)
                allow_other.set()
                await asyncio.wait_for(observed_other.wait(), 1)
                await client.list_sessions()
        self.assertEqual(updates, ['open'])

    async def test_concurrent_same_key_retains_confirmed_attempt_after_other_error(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            first, second = [await ws.receive_json(timeout=2) for _ in range(2)]
            await answer(ws, first, {'messageId': 'inserted'})
            await fail(ws, second, -32602, 'fixture duplicate refused')
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                sid = await client.new_session('/workspace')
                original = [{'type': 'text', 'text': 'same'}]
                replies = await asyncio.gather(*(client.prompt(sid, original, idempotency_key='k') for _ in range(2)),
                                                return_exceptions=True)
                self.assertIn('inserted', replies)
                self.assertTrue(any(isinstance(reply, ACPRequestError) for reply in replies))
                with self.assertRaisesRegex(ACPRequestError, 'different prompt'):
                    await client.prompt(sid, [{'type': 'text', 'text': 'changed'}], idempotency_key='k')

    async def test_timeout_does_not_release_unknown_submission_fingerprint(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, ACPTimeout, V2Client

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            req = await ws.receive_json(timeout=2)
            self.assertEqual(req['method'], 'session/prompt')
            await receive(ws, '$/cancel_request', {'requestId': req['id']})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=.2) as client:
                sid = await client.new_session('/workspace')
                with self.assertRaises(ACPTimeout):
                    await client.prompt(sid, [{'type': 'text', 'text': 'unknown'}], idempotency_key='k')
                with self.assertRaisesRegex(ACPRequestError, 'different prompt'):
                    await client.prompt(sid, [{'type': 'text', 'text': 'changed'}], idempotency_key='k')

    async def test_malformed_blocks_send_no_frame_and_leave_key_available(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        valid = [{'type': 'text', 'text': 'fixture'},
                 {'type': 'resource_link', 'uri': 'https://example.invalid/home/a', 'name': 'fixture'},
                 {'type': 'resource', 'resource': {'uri': 'file:///fixture.txt', 'text': 'contents'}},
                 {'type': 'resource', 'resource': {'uri': 'urn:fixture:blob', 'blob': 'AQI='}},
                 {'type': 'image', 'data': 'AA==', 'mimeType': 'image/png'}]
        invalid = [
            {'type': 'text', 'text': ''}, {'type': 'text'},
            {'type': 'resource_link', 'uri': 'relative/path', 'name': 'fixture'},
            {'type': 'resource_link', 'uri': 'urn:fixture:link'},
            {'type': 'resource', 'resource': {'uri': 'file:///fixture.txt', 'text': ''}},
            {'type': 'resource', 'resource': {'uri': 'file:///fixture.txt', 'blob': '!!!'}},
            {'type': 'resource', 'resource': {'uri': 'urn:fixture:blob', 'text': 'both', 'blob': 'AQI='}},
            {'type': 'image', 'mimeType': 'image/png', 'data': ''},
            {'type': 'image', 'mimeType': 'image/png', 'data': '???'},
            {'type': 'image', 'data': 'AA=='},
        ]
        received = []

        async def script(ws):
            await handshake(ws, capabilities={'session': {'prompt': {'embeddedContext': {}, 'image': {}}}})
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            async for frame in ws:
                request = frame.json()
                self.assertEqual(request['method'], 'session/prompt')
                received.append(request['params']['prompt'])
                if request['params']['prompt'] == valid:
                    await answer(ws, request, {'messageId': 'u'})
                else:
                    await fail(ws, request, -32602, 'invalid fixture')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                sid = await client.new_session('/workspace')
                for block in invalid:
                    with self.subTest(block=block), self.assertRaises(ACPRequestError) as exc:
                        await client.prompt(sid, [valid[0], block], idempotency_key='retry')
                    self.assertEqual(exc.exception.code, -32602)
                self.assertEqual(received, [])
                self.assertEqual(await client.prompt(sid, valid, idempotency_key='retry'), 'u')
        self.assertEqual(received, [valid])

    async def test_empty_prompt_never_reaches_websocket_peer_or_claims_key(self):
        from nonebot_plugin_harness_acp.core.acp import ACPError, V2Client

        sent = []

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            async for frame in ws:
                req = frame.json()
                self.assertEqual(req['method'], 'session/prompt')
                sent.append(req['params'])
                await answer(ws, req, {'messageId': 'u'})

        blocks = [{'type': 'text', 'text': 'valid'}]
        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                sid = await client.new_session('/workspace')
                rejected = False
                try:
                    await client.prompt(sid, [], idempotency_key='retry')
                except ACPError:
                    rejected = True
                self.assertEqual(await client.prompt(sid, blocks, idempotency_key='retry'), 'u')
        self.assertEqual(sent, [{'sessionId': 's', 'prompt': blocks, 'idempotencyKey': 'retry'}])
        self.assertTrue(rejected)

    async def test_v2_conflicting_key_is_rejected_without_sending_a_prompt(self):
        from nonebot_plugin_harness_acp.core.acp import ACPRequestError, V2Client

        seen = []
        inserted = {}
        link = 'https://example.invalid/home/user/MEDIA:report.png'
        first = [{'type': 'text', 'text': link}]
        other = [{'type': 'text', 'text': 'other'}]

        async def script(ws):
            await handshake(ws)
            for sid in ('s1', 's2'):
                await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': sid})
            async for frame in ws:
                req = frame.json()
                self.assertEqual(req['method'], 'session/prompt')
                p = req['params']
                seen.append((p['sessionId'], p['idempotencyKey'], p['prompt']))
                key = (p['sessionId'], p['idempotencyKey'])
                message_id = inserted.setdefault(key, f'u{len(inserted)}')
                await answer(ws, req, {'messageId': message_id})

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as client:
                sid = await client.new_session('/workspace')
                another = await client.new_session('/workspace')
                mid = await client.prompt(sid, first, idempotency_key='k')
                rejected = False
                try:
                    await client.prompt(sid, other, idempotency_key='k')
                except ACPRequestError as exc:
                    self.assertEqual(exc.code, -32602)
                    rejected = True
                reordered = [{'text': link, 'type': 'text'}]
                self.assertEqual(await client.prompt(sid, reordered, idempotency_key='k'), mid)
                self.assertNotEqual(await client.prompt(sid, other, idempotency_key='new'), mid)
                self.assertNotEqual(await client.prompt(another, other, idempotency_key='k'), mid)
        self.assertEqual(seen, [('s1', 'k', first), ('s1', 'k', first), ('s1', 'new', other), ('s2', 'k', other)])
        self.assertTrue(rejected)

    async def test_prompt_insertion_is_separate_from_idle_and_key_retries_on_wire(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        received = []
        finish = asyncio.Event()
        idle = asyncio.Event()
        blocks = [{'type': 'text', 'text': '/test'}]
        params = {'sessionId': 's', 'prompt': blocks, 'idempotencyKey': 'client-key'}

        def observe(session_id, event):
            received.append((session_id, event))
            if event.get('state') == 'idle':
                idle.set()

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            first = await receive(ws, 'session/prompt', params)
            await update(ws, 's', 'user_message', messageId='m', content=blocks)
            await update(ws, 's', 'state_update', state='running')
            await answer(ws, first, {'messageId': 'm'})
            retry = await receive(ws, 'session/prompt', params)
            self.assertNotEqual(retry['id'], first['id'])
            await answer(ws, retry, {'messageId': 'm'})  # Fake Agent's single insertion.
            await asyncio.wait_for(finish.wait(), 2)
            await update(ws, 's', 'agent_message_chunk', messageId='a', content={'type': 'text', 'text': 'hel'})
            await update(ws, 's', 'agent_message_chunk', messageId='a', content={'type': 'text', 'text': 'lo'})
            await update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_update=observe) as acp:
                sid = await acp.new_session('/workspace')
                self.assertEqual(await acp.prompt(sid, blocks, idempotency_key='client-key'), 'm')
                self.assertEqual(acp.sessions[sid].state, 'running')
                self.assertEqual(await acp.prompt(sid, blocks, idempotency_key='client-key'), 'm')
                self.assertFalse(idle.is_set())
                finish.set()
                await asyncio.wait_for(idle.wait(), 2)
                self.assertEqual(acp.sessions[sid].state, 'idle')
                self.assertEqual([e['messageId'] for _, e in received if e['sessionUpdate'] == 'user_message'], ['m'])
                self.assertEqual(''.join(e['content']['text'] for _, e in received
                                         if e['sessionUpdate'] == 'agent_message_chunk'), 'hello')

    async def test_prompt_checks_content_capabilities_and_key_before_sending(self):
        from nonebot_plugin_harness_acp.core.acp import ACPError, V2Client

        async def script(ws):
            await handshake(ws, capabilities={'session': {'prompt': {'image': {}}}})
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            await answer(ws, await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': allowed}),
                         {'messageId': 'm'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        allowed = [{'type': 'image', 'data': 'AA==', 'mimeType': 'image/png'},
                   {'type': 'resource_link', 'uri': 'https://example.invalid/readme', 'name': 'readme'}]
        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                sid = await acp.new_session('/workspace')
                with self.assertRaisesRegex(ACPError, 'content'):
                    await acp.prompt(sid, [{'type': 'resource', 'resource': {'uri': 'file:///x', 'text': 'x'}}])
                with self.assertRaisesRegex(ACPError, 'idempotency'):
                    await acp.prompt(sid, allowed, idempotency_key='')
                self.assertEqual(await acp.prompt(sid, allowed), 'm')


class DuplexTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_permission_options_are_not_offered_to_the_callback(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        seen = []

        async def permit(_sid, params):
            seen.append(params)
            return 'same'

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            req = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
            await ws.send_json({'jsonrpc': '2.0', 'id': 'duplicate', 'method': 'session/request_permission',
                                'params': {'sessionId': 's', 'title': 'Check', 'options': [
                                    {'optionId': 'same', 'kind': 'allow_once', 'name': 'Allow'},
                                    {'optionId': 'same', 'kind': 'reject_once', 'name': 'Reject'},
                                ]}})
            self.assertEqual(await ws.receive_json(timeout=2), {'jsonrpc': '2.0', 'id': 'duplicate',
                             'result': {'outcome': {'outcome': 'cancelled'}}})
            await answer(ws, req, {'messageId': 'm'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_permission=permit) as acp:
                sid = await acp.new_session('/workspace')
                self.assertEqual(await acp.prompt(sid, FIXTURE_PROMPT), 'm')
        self.assertEqual(seen, [])

    async def test_inbound_permission_id_can_equal_pending_outbound_id(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        options = [{'optionId': 'permit', 'kind': 'allow_once', 'name': 'Allow once'}]
        seen = []

        async def permit(session_id, params):
            seen.append((session_id, params['title']))
            return 'permit'

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            req = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
            for request_id in (req['id'], str(req['id'])):
                await ws.send_json({'jsonrpc': '2.0', 'id': request_id, 'method': 'session/request_permission',
                                    'params': {'sessionId': 's', 'title': 'Inspect input', 'options': options}})
                self.assertEqual(await ws.receive_json(timeout=2), {'jsonrpc': '2.0', 'id': request_id,
                                 'result': {'outcome': {'outcome': 'selected', 'optionId': 'permit'}}})
            await answer(ws, req, {'messageId': 'outbound'})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_permission=permit) as acp:
                self.assertEqual(await acp.prompt(await acp.new_session('/workspace'), FIXTURE_PROMPT), 'outbound')
                self.assertEqual(seen, [('s', 'Inspect input'), ('s', 'Inspect input')])

    async def test_session_cancel_and_inbound_request_cancel_leave_socket_usable(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        entered = asyncio.Event()
        dismissed = asyncio.Event()
        replied = asyncio.Event()
        async def permit(_sid, _params):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                dismissed.set()

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            await ws.send_json({'jsonrpc': '2.0', 'id': 'tool:1', 'method': 'session/request_permission', 'params': {
                'sessionId': 's', 'title': 'Check', 'options': [
                    {'optionId': '1', 'kind': 'allow_once', 'name': 'Allow'},
                ],
            }})
            req = await receive(ws, 'session/cancel', {'sessionId': 's'})
            self.assertNotIn('id', req)
            await ws.send_json({'jsonrpc': '2.0', 'method': '$/cancel_request', 'params': {'requestId': 'tool:1'}})
            self.assertEqual(await ws.receive_json(timeout=2), {'jsonrpc': '2.0', 'id': 'tool:1',
                             'result': {'outcome': {'outcome': 'cancelled'}}})
            replied.set()
            await answer(ws, await receive(ws, 'session/list', {}), {'sessions': []})
            self.assertEqual((await ws.receive(timeout=2)).type.name, 'CLOSE')

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2, on_permission=permit) as acp:
                sid = await acp.new_session('/workspace')
                await asyncio.wait_for(entered.wait(), 2)
                await acp.cancel(sid)
                await asyncio.wait_for(dismissed.wait(), 2)
                await asyncio.wait_for(replied.wait(), 2)
                self.assertEqual(await acp.list_sessions(), {'sessions': []})

    async def test_disconnect_fails_inflight_prompt_without_replaying_it(self):
        from nonebot_plugin_harness_acp.core.acp import ACPDisconnected, V2Client

        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT, 'idempotencyKey': 'k'})
            # Deliberate loss before response; the client cannot know whether it was inserted.

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                sid = await acp.new_session('/workspace')
                with self.assertRaises(ACPDisconnected):
                    await acp.prompt(sid, FIXTURE_PROMPT, idempotency_key='k')
                self.assertEqual(acp.sessions[sid].state, 'unknown')

    async def test_local_request_cancellation_notifies_agent_with_original_id(self):
        from nonebot_plugin_harness_acp.core.acp import V2Client

        seen = asyncio.Event()
        async def script(ws):
            await handshake(ws)
            await answer(ws, await receive(ws, 'session/new', {'cwd': '/workspace'}), {'sessionId': 's'})
            req = await receive(ws, 'session/prompt', {'sessionId': 's', 'prompt': FIXTURE_PROMPT})
            seen.set()
            notification = await receive(ws, '$/cancel_request', {'requestId': req['id']})
            self.assertNotIn('id', notification)

        async with peer(script) as url:
            async with await V2Client.connect(url, timeout=2) as acp:
                task = asyncio.create_task(acp.prompt(await acp.new_session('/workspace'), FIXTURE_PROMPT))
                await asyncio.wait_for(seen.wait(), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
