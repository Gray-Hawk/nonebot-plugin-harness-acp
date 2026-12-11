"""Scripted ACP stdio peer (NDJSON helpers retained from the old v1 fixture)."""
import json
from pathlib import Path
import sys

scenario, trace = sys.argv[1:]
trace = Path(trace)


def record(direction, frame):
    with trace.open('a', encoding='utf-8') as log:
        log.write(json.dumps([direction, frame]) + '\n')


def send(**fields):
    frame = {'jsonrpc': '2.0', **fields}
    record('agent', frame)
    print(json.dumps(frame), flush=True)


def reply(request, result):
    send(id=request['id'], result=result)


def update(sid, kind, **fields):
    send(method='session/update', params={'sessionId': sid, 'update': {'sessionUpdate': kind, **fields}})


INFO = {'name': 'stdio-fixture', 'version': '1'}
version = None
count = 0
sessions = set()
held = {}
forms = {}
PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l2QAAAAASUVORK5CYII='
for line in sys.stdin:
    frame = json.loads(line)
    record('client', frame)
    method, params = frame.get('method'), frame.get('params', {})
    if method == 'initialize':
        assert version is None
        requested = params['protocolVersion']
        if scenario == 'bad-version':
            reply(frame, {'protocolVersion': True})
            continue
        if scenario == 'bad-v1-shape':
            reply(frame, {'protocolVersion': 1, 'agentCapabilities': 'invalid'})
            continue
        if scenario == 'duplicate-version':
            print(f'{{"jsonrpc":"2.0","id":{frame["id"]},"result":{{"protocolVersion":2,"protocolVersion":1}}}}', flush=True)
            continue
        if scenario == 'initialization-error':
            send(id=frame['id'], error={'code': -32602, 'message': 'invalid params'})
            continue
        version = 2 if scenario.startswith('v2') else 1
        if version == 2:
            assert requested == 2
            # Keep the identity only as input to the missing-foreground negative case.
            info = ({'name': 'dsh-acp', 'version': '0.8.2'}
                    if scenario == 'v2-missing-foreground-known-identity' else INFO)
            session_caps = {'systemPrompt': {}} if scenario == 'v2-system-prompt' else {}
            reply(frame, {'protocolVersion': 2, 'info': info, 'capabilities': {'session': session_caps}})
        else:
            caps = {} if scenario == 'minimal' else {
                'loadSession': True, 'sessionCapabilities': {'list': {}, 'resume': {}, 'close': {}},
                'promptCapabilities': {'image': True, 'embeddedContext': True},
            }
            if scenario.startswith('mcp-'):
                caps['mcpCapabilities'] = {'http': True}
            if scenario in ('load-only', 'mcp-load'):
                del caps['sessionCapabilities']['resume']
            reply(frame, {'protocolVersion': 1, 'agentInfo': INFO, 'agentCapabilities': caps})
    elif method == 'session/new':
        count += 1
        sid = f's{count}'
        sessions.add(sid)
        reply(frame, {'sessionId': sid})
    elif method == 'session/prompt':
        sid = params['sessionId']
        assert sid in sessions
        if scenario.endswith('eof'):
            sys.exit(0)
        if scenario.endswith('error') and not scenario.endswith('idle-error'):
            send(id=frame['id'], error={'code': -32603, 'message': 'private diagnostic'})
        elif version == 2:
            if scenario in ('v2', 'v2-system-prompt'):
                reply(frame, {'messageId': 'u1'})
                update(sid, 'user_message', messageId='u1', content=params['prompt'])
                update(sid, 'state_update', state='running')
                update(sid, 'agent_message', messageId='a1', content=[{'type': 'text', 'text': 'v2 reply'}])
                update(sid, 'state_update', state='idle', stopReason='end_turn')
                continue
            update(sid, 'user_message', messageId='different' if scenario.endswith('mismatch') else 'u1', content=params['prompt'])
            if scenario.endswith('early-output'):
                update(sid, 'agent_message_chunk', messageId='a1', content={'type': 'text', 'text': 'too early'})
            reply(frame, {} if scenario.endswith('no-receipt') else {'messageId': 'u1'})
            if scenario.endswith('native'):
                update(sid, 'state_update', state='running', background=[])
            if scenario in ('v2-idle-error', 'v2-cancel'):
                update(sid, 'state_update', state='running')
            if scenario.endswith('required'):
                update(sid, 'state_update', state='requires_action')
                update(sid, 'state_update', state='running')
            if scenario.endswith('idle-error'):
                update(sid, 'state_update', state='idle', stopReason='error', error={'code': -32603, 'message': 'execution error'})
                continue
            if scenario.endswith('empty'):
                update(sid, 'agent_message_chunk', messageId='blank', content={'type': 'text', 'text': ''})
                update(sid, 'state_update', state='idle', stopReason='end_turn')
                continue
            if scenario.endswith('background'):
                update(sid, 'state_update', state='idle', background=[{'type': 'tool_call', 'toolCallId': 'bg'}])
                update(sid, 'tool_call_update', toolCallId='bg', status='in_progress')
                update(sid, 'state_update', state='idle')
                continue
            update(sid, 'agent_message_chunk', messageId='a1', content={'type': 'text', 'text': 'v2 '})

            if scenario.endswith('cancel'):
                held[sid] = frame
                continue
            update(sid, 'agent_message_chunk', messageId='a1', content={'type': 'text', 'text': 'reply'})
            update(sid, 'state_update', state='idle', stopReason='end_turn')
        else:
            assert set(params) == {'sessionId', 'prompt'}
            if scenario == 'hold':
                held[sid] = frame
                update(sid, 'agent_message_chunk', content={'type': 'text', 'text': 'partial'})
                continue
            if scenario in ('permission', 'permission-null'):
                held[sid] = frame
                update(sid, 'tool_call', toolCallId='t', title='fixture operation', status='pending')
                send(id=None if scenario == 'permission-null' else frame['id'], method='session/request_permission', params={
                    'sessionId': sid, 'toolCall': {'toolCallId': 't', 'title': None},
                    'options': [{'optionId': 'oa', 'kind': 'allow_once', 'name': 'Do once'},
                                {'optionId': 'no', 'kind': 'reject_once', 'name': 'Skip'}],
                })
                continue
            if scenario == 'standard-updates':
                update(sid, 'agent_message_chunk', messageId='first', content={'type': 'text', 'text': 'one'})
                update(sid, 'agent_thought_chunk', content={'type': 'text', 'text': 'NOT FOR IM'})
                update(sid, 'plan', entries=[{'content': 'check', 'priority': 'medium', 'status': 'in_progress'}])
                update(sid, 'tool_call', toolCallId='t', title='tool', status='pending')
                update(sid, 'tool_call_update', toolCallId='t', status='completed')
                update(sid, 'usage_update', used=40, size=1000)
                update(sid, 'agent_message_chunk', messageId='second', content={'type': 'text', 'text': 'two'})
                update(sid, 'agent_message_chunk', content={'type': 'resource_link', 'uri': 'file:///not-read', 'name': 'reference'})
                reply(frame, {'stopReason': 'end_turn'})
                continue
            if scenario.startswith('form-'):
                forms[frame['id']] = frame
                send(id=frame['id'], method='elicitation/create', params={
                    'sessionId': sid, 'mode': 'form', 'message': 'Choose a color',
                    'requestedSchema': {'type': 'object', 'properties': {
                        'color': {'type': 'string', 'enum': ['red', 'blue']},
                        'note': {'type': 'string', 'maxLength': 20}, 'score': {'type': 'number'},
                    }, 'required': ['color']},
                })
                continue
            if scenario == 'timeout':
                continue
            if scenario == 'crash-first':
                marker = Path(trace).with_suffix('.crashed')
                if not marker.exists():
                    marker.write_text('1', encoding='utf-8')
                    sys.exit(1)
                prompt_text = params['prompt'][0].get('text', '') if params.get('prompt') else ''
                update(sid, 'agent_message_chunk', content={'type': 'text', 'text': f'重连后收到:{prompt_text}'})
                reply(frame, {'stopReason': 'end_turn'})
                continue
            if scenario in ('multimedia', 'image-only', 'malformed-media'):
                if scenario != 'image-only':
                    update(sid, 'agent_message_chunk', content={'type': 'text', 'text': '看图'})
                update(sid, 'agent_message_chunk', content={'type': 'image', 'mimeType': 'image/png',
                                                           'data': '???' if scenario == 'malformed-media' else PNG})
                reply(frame, {'stopReason': 'end_turn'})
                continue
            if scenario.startswith('stop-'):
                update(sid, 'agent_message_chunk', content={'type': 'text', 'text': 'partial'})
                reply(frame, {'stopReason': scenario[5:]})
                continue
            update(sid, 'agent_message_chunk', content={'type': 'text', 'text': '你好'})
            reply(frame, {'stopReason': 'end_turn'})
            update(sid, 'agent_message_chunk', content={'type': 'text', 'text': 'late'})
    elif method == 'session/close':
        sessions.discard(params['sessionId'])
        reply(frame, {})
    elif method == 'session/cancel':
        assert 'id' not in frame
        if (prompt := held.pop(params['sessionId'], None)) is not None:
            if version == 2:
                update(params['sessionId'], 'state_update', state='idle', stopReason='cancelled')
            else:
                reply(prompt, {'stopReason': 'cancelled'})
    elif method == 'session/list':
        reply(frame, {'sessions': [{'sessionId': 'saved', 'cwd': '/tmp'}], 'nextCursor': 'more'})
    elif method in ('session/load', 'session/resume'):
        sid = params['sessionId']
        sessions.add(sid)
        if method == 'session/load':
            update(sid, 'agent_message_chunk', messageId='old', content={'type': 'text', 'text': 'history'})
        reply(frame, {})
    elif 'id' in frame and method is not None:
        send(id=frame['id'], error={'code': -32601, 'message': 'unknown'})
    elif scenario in ('permission', 'permission-null') and 'result' in frame:
        for sid, prompt in tuple(held.items()):
            if (None if scenario == 'permission-null' else prompt['id']) == frame['id']:
                held.pop(sid)
                update(sid, 'agent_message_chunk', content={'type': 'text', 'text': '许可结案'})
                reply(prompt, {'stopReason': 'end_turn'})
    elif scenario.startswith('form-') and frame.get('id') in forms:
        reply(forms.pop(frame['id']), {'stopReason': 'end_turn'})
