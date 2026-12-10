"""Session-scoped ``allow always`` for ACP approvals: standard projection and a bounded grant.

The projection must offer the standard ``allow_always`` option only when the native gate
itself offers the ``session`` scope, answer it as the native ``session`` choice, and let the
official gate suppress the *same* rule while every other rule still asks. The grant is
bounded: ``SESSION_ALWAYS_TTL_SECONDS`` (24 h in production) revokes the exact native keys it
covered, a session close revokes them early, and a resume never moves the deadline.

Everything runs on the real 1.0 runtime; only the model HTTP endpoint is a fixture.
"""
import asyncio
import json
import os
import pathlib
import time
import unittest

from ._harness import Peer, runtime, socket, until, wait_idle
from .test_standard_insertion import open_session

INIT = {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {}}
TOOLSETS = {'platform_toolsets': {'acp': ['clarify', 'file', 'terminal'],
                                  'api_server': ['clarify', 'file', 'terminal']}}
# Manual mode keeps the human prompt deterministic: smart mode would consult the guardian first.
MANUAL = {'approvals': {'mode': 'manual'}}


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
    remaining = list(replies)

    def reply(_body):
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]
    return reply


def tmpdir():
    return pathlib.Path(os.environ.get('TMPDIR', '/tmp'))


def permission(peer, timeout=30):
    return peer.wait(lambda frame: frame.get('method') == 'session/request_permission', timeout)


def answer(ws, request, option_id):
    return ws.send_json({'jsonrpc': '2.0', 'id': request['id'],
                         'result': {'outcome': {'outcome': 'selected', 'optionId': option_id}}})


def option_ids(params):
    return [option['optionId'] for option in params['options']]


def options_by_id(params):
    return {option['optionId']: option for option in params['options']}


def official_grants(pattern_key):
    """The gate's own session store entries covering *pattern_key* (whichever key it uses)."""
    from approval import gate
    return [store for store in gate._session_approved.values() if pattern_key in store]


async def require_session_option(test, peer, ws, request):
    """The feature under test must be offered; if not, close the real prompt before failing.

    A baseline without the option would otherwise leave the fixture turn blocked on an
    unanswered approval and mask the assertion as a teardown timeout.
    """
    if 'session' in option_ids(request['params']):
        return
    await answer(ws, request, 'deny')
    try:
        await wait_idle(peer, timeout=30)
    except Exception:
        pass
    test.fail('session/request_permission did not offer the session scope: %r' % request['params'])


def assert_session_option(test, params, *, window='24'):
    test.assertEqual(option_ids(params), ['once', 'session', 'deny'], params)
    session = options_by_id(params)['session']
    test.assertEqual(session['kind'], 'allow_always', session)
    test.assertIn('session', session['name'].lower(), session)
    if window is not None:
        test.assertIn(window, session['name'], session)


def tool_result(requests, index, call_id):
    messages = requests[index].get('messages') or []
    rows = [message for message in messages
            if message.get('role') == 'tool' and message.get('tool_call_id') == call_id]
    return rows[-1]['content'] if rows else None


class SessionAlways(unittest.IsolatedAsyncioTestCase):
    async def test_session_option_is_a_standard_allow_always_with_scope_and_deadline(self):
        # The fixture model asks for a dangerous command; the gateway's own approval data offers
        # once/session/always/deny. The standard projection must expose exactly once/session/deny,
        # with the standard allow_always kind and a label naming the scope and the 24 h bound.
        replies = scripted(tool_reply('call-sa-opt', 'terminal',
                                      {'command': 'rm -rf r27-sa-option', 'workdir': str(tmpdir())}),
                           text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-opt', 'clean the target'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                params = request['params']
                try:
                    self.assertEqual(params['sessionId'], sid)
                    assert_session_option(self, params)
                    from hermes_plugins.acp_hermes_dialect import session_always
                    self.assertEqual(session_always.SESSION_ALWAYS_TTL_SECONDS, 24 * 60 * 60,
                                     'the session grant default must stay at 24 h')
                    # The standard SDK must accept the projected option shape verbatim.
                    from acp.schema import PermissionOption
                    for option in params['options']:
                        PermissionOption(optionId=option['optionId'], name=option['name'],
                                         kind=option['kind'])
                except Exception:
                    # Close the real prompt before failing, so a baseline without the option
                    # reports the assertion instead of a teardown timeout.
                    await answer(ws, request, 'deny')
                    try:
                        await wait_idle(peer, timeout=20)
                    except Exception:
                        pass
                    raise
                await answer(ws, request, 'deny')
                await wait_idle(peer)

    async def test_same_rule_is_not_asked_again_and_other_rules_still_ask(self):
        # Approving "session" for one native rule must persist through the official gate: the
        # same rule (another recursive delete) runs without a prompt; a different rule (chmod)
        # still asks with the same standard options.
        replies = scripted(
            tool_reply('call-sa-a', 'terminal', {'command': 'rm -rf r27-sa-a', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-b', 'terminal', {'command': 'rm -rf r27-sa-b', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-chmod', 'terminal', {'command': 'chmod -R 777 r27-sa-c', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-a', 'first delete'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await require_session_option(self, peer, ws, request)
                await answer(ws, request, 'session')
                await wait_idle(peer, timeout=40)
                self.assertTrue(official_grants('recursive delete'),
                                'the official session grant was not persisted')
                # Same rule, second command: no request_permission may be projected.
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-b', 'second delete'))
                self.assertIn('result', sent, sent)
                await wait_idle(peer, timeout=40)
                self.assertNotIn('session/request_permission',
                                 [frame.get('method') for frame in peer.frames],
                                 'the same rule asked again inside the session')
                await until(lambda: len(requests) >= 4, timeout=20)
                result = json.loads(tool_result(requests, 3, 'call-sa-b'))
                self.assertEqual(result['exit_code'], 0, result)
                # A different rule still needs its own approval.
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-chmod', 'change modes'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                assert_session_option(self, request['params'])
                await answer(ws, request, 'deny')
                await wait_idle(peer, timeout=40)

    async def test_a_session_grant_does_not_spread_to_the_file_edit_gate(self):
        # The official ACP edit gate is one-use consent and offers no session scope; a command
        # grant must not turn it into a silent write. once/deny stay the only edit options.
        target = tmpdir() / 'r27-sa-edit.txt'
        target.unlink(missing_ok=True)
        replies = scripted(
            tool_reply('call-sa-grant', 'terminal', {'command': 'rm -rf r27-sa-grant', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-edit', 'write_file', {'path': str(target), 'content': 'spread?'}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-grant', 'grant a command rule'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await require_session_option(self, peer, ws, request)
                await answer(ws, request, 'session')
                await wait_idle(peer, timeout=40)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-edit', 'edit the file'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                self.assertEqual(option_ids(request['params']), ['once', 'deny'], request['params'])
                self.assertEqual(request['params']['title'], 'Approve proposed file change')
                await answer(ws, request, 'deny')
                await wait_idle(peer, timeout=40)
                self.assertFalse(target.exists(), 'a denied edit still wrote the file')

    async def test_the_grant_expires_at_the_deadline_and_the_rule_asks_again(self):
        # A short TTL stands in for 24 h. After the deadline the official session grant is gone:
        # the same rule must produce a fresh prompt.
        replies = scripted(
            tool_reply('call-sa-exp-a', 'terminal', {'command': 'rm -rf r27-sa-exp-a', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-exp-b', 'terminal', {'command': 'rm -rf r27-sa-exp-b', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                from hermes_plugins.acp_hermes_dialect import session_always
                original = session_always.SESSION_ALWAYS_TTL_SECONDS
                session_always.SESSION_ALWAYS_TTL_SECONDS = 1
                try:
                    sent = await peer.call('session/prompt', prompt(sid, 'key-sa-exp-a', 'delete before expiry'))
                    self.assertIn('result', sent, sent)
                    request = await permission(peer)
                    await require_session_option(self, peer, ws, request)
                    await answer(ws, request, 'session')
                    await wait_idle(peer, timeout=40)
                    self.assertTrue(official_grants('recursive delete'))
                    await asyncio.sleep(1.4)
                    self.assertFalse(official_grants('recursive delete'),
                                     'the session grant outlived its deadline')
                    sent = await peer.call('session/prompt', prompt(sid, 'key-sa-exp-b', 'delete after expiry'))
                    self.assertIn('result', sent, sent)
                    request = await permission(peer)
                    await answer(ws, request, 'deny')
                    assert_session_option(self, request['params'], window='1')
                    await wait_idle(peer, timeout=40)
                finally:
                    session_always.SESSION_ALWAYS_TTL_SECONDS = original

    async def test_closing_the_session_revokes_the_grant_early(self):
        replies = scripted(
            tool_reply('call-sa-close', 'terminal', {'command': 'rm -rf r27-sa-close', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-close', 'delete then close'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await require_session_option(self, peer, ws, request)
                await answer(ws, request, 'session')
                await wait_idle(peer, timeout=40)
                self.assertTrue(official_grants('recursive delete'))
                closed = await peer.call('session/close', {'sessionId': sid})
                self.assertIn('result', closed, closed)
                self.assertFalse(official_grants('recursive delete'),
                                 'closing the session did not revoke its session grant')

    async def test_resume_does_not_move_the_deadline(self):
        # Reattaching a live session keeps the existing grant, but the deadline is absolute:
        # the resume must neither extend nor reset it.
        replies = scripted(
            tool_reply('call-sa-resume', 'terminal', {'command': 'rm -rf r27-sa-resume', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                from hermes_plugins.acp_hermes_dialect import session_always
                original = session_always.SESSION_ALWAYS_TTL_SECONDS
                session_always.SESSION_ALWAYS_TTL_SECONDS = 2
                try:
                    sent = await peer.call('session/prompt', prompt(sid, 'key-sa-resume', 'delete before resume'))
                    self.assertIn('result', sent, sent)
                    request = await permission(peer)
                    await require_session_option(self, peer, ws, request)
                    await answer(ws, request, 'session')
                    await wait_idle(peer, timeout=40)
                    self.assertTrue(official_grants('recursive delete'))
                    deadline = session_always.deadline_for(sid, 'recursive delete')
                    self.assertIsNotNone(deadline)
                    await asyncio.sleep(0.8)
                    resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp'})
                    self.assertIn('result', resumed, resumed)
                    self.assertEqual(session_always.deadline_for(sid, 'recursive delete'), deadline,
                                     'resume moved the session grant deadline')
                    self.assertTrue(official_grants('recursive delete'))
                    await asyncio.sleep(1.4)
                    self.assertFalse(official_grants('recursive delete'),
                                     'the grant outlived its original deadline across resume')
                finally:
                    session_always.SESSION_ALWAYS_TTL_SECONDS = original

    async def test_a_later_grant_does_not_extend_an_earlier_rule(self):
        # Two rules granted minutes apart must each keep their own 24 h clock; the later grant
        # must not re-arm the earlier rule to the later deadline.
        replies = scripted(
            tool_reply('call-sa-mix-a', 'terminal', {'command': 'rm -rf r27-sa-mix-a', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-mix-b', 'terminal', {'command': 'chmod -R 777 r27-sa-mix-b', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                from hermes_plugins.acp_hermes_dialect import session_always
                original = session_always.SESSION_ALWAYS_TTL_SECONDS
                session_always.SESSION_ALWAYS_TTL_SECONDS = 2
                try:
                    sent = await peer.call('session/prompt', prompt(sid, 'key-sa-mix-a', 'first rule'))
                    self.assertIn('result', sent, sent)
                    request = await permission(peer)
                    await require_session_option(self, peer, ws, request)
                    await answer(ws, request, 'session')
                    await wait_idle(peer, timeout=40)
                    first = session_always.deadline_for(sid, 'recursive delete')
                    await asyncio.sleep(1.0)
                    sent = await peer.call('session/prompt', prompt(sid, 'key-sa-mix-b', 'second rule'))
                    self.assertIn('result', sent, sent)
                    request = await permission(peer)
                    await require_session_option(self, peer, ws, request)
                    await answer(ws, request, 'session')
                    await wait_idle(peer, timeout=40)
                    second = session_always.deadline_for(sid, 'world/other-writable permissions')
                    self.assertIsNotNone(first)
                    self.assertIsNotNone(second)
                    self.assertGreater(second, first)
                    self.assertEqual(session_always.deadline_for(sid, 'recursive delete'), first,
                                     'the later grant moved the earlier rule deadline')
                    # Past the first rule's deadline, only the first rule is gone.
                    await asyncio.sleep(max(0.0, first - time.monotonic()) + 0.3)
                    self.assertFalse(official_grants('recursive delete'),
                                     'the first rule outlived its own deadline')
                    self.assertTrue(official_grants('world/other-writable permissions'),
                                    'the later rule was revoked with the earlier one')
                finally:
                    session_always.SESSION_ALWAYS_TTL_SECONDS = original

    async def test_another_session_does_not_inherit_the_grant(self):
        # The grant is bound to the logical session that approved it; a second ACP session on
        # the same connection starts with no rule pre-approved.
        replies = scripted(
            tool_reply('call-sa-one', 'terminal', {'command': 'rm -rf r27-sa-one', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-two', 'terminal', {'command': 'rm -rf r27-sa-two', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                first = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(first, 'key-sa-one', 'grant in session one'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await require_session_option(self, peer, ws, request)
                await answer(ws, request, 'session')
                await wait_idle(peer, timeout=40)
                second = (await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []}))['result']['sessionId']
                self.assertNotEqual(first, second)
                sent = await peer.call('session/prompt', prompt(second, 'key-sa-two', 'same rule, new session'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                assert_session_option(self, request['params'])
                await answer(ws, request, 'deny')
                await wait_idle(peer, timeout=40)

    async def test_deny_persists_nothing(self):
        replies = scripted(
            tool_reply('call-sa-deny-a', 'terminal', {'command': 'rm -rf r27-sa-deny-a', 'workdir': str(tmpdir())}),
            text_reply(),
            tool_reply('call-sa-deny-b', 'terminal', {'command': 'rm -rf r27-sa-deny-b', 'workdir': str(tmpdir())}),
            text_reply())
        async with runtime(config={**TOOLSETS, **MANUAL}, model_reply=replies) as (
                client, authority, requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-deny-a', 'delete one'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await answer(ws, request, 'deny')
                await wait_idle(peer, timeout=40)
                self.assertFalse(official_grants('recursive delete'))
                sent = await peer.call('session/prompt', prompt(sid, 'key-sa-deny-b', 'delete two'))
                self.assertIn('result', sent, sent)
                request = await permission(peer)
                await require_session_option(self, peer, ws, request)
                await answer(ws, request, 'deny')
                await wait_idle(peer, timeout=40)
