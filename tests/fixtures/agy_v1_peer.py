"""Scripted AGY (Antigravity CLI) ACP v1 peer for the independent adapter tests.

形态照真机 agy 1.5.27 的 initialize／session/new／session/update 帧：
protocolVersion=1，``_meta.antigravity.systemPrompt.append: true``，
``sessionCapabilities`` 含 resume/close/list，``promptCapabilities`` 含 image／
embeddedContext，mcpCapabilities.http；``agent_message_chunk`` 没有 messageId。
session 映射写在 trace 旁的 ``*.sessions.json``，用于跨进程 resume。
"""
import json
from pathlib import Path
import sys

scenario, trace = sys.argv[1:3]
trace = Path(trace)


def _dump_exception(exc_type, exc, tb):
    import traceback
    trace.with_name(trace.name + '.stderr').write_text(
        ''.join(traceback.format_exception(exc_type, exc, tb)))


sys.excepthook = _dump_exception
store_path = trace.with_name(trace.name + '.sessions.json')


def record(direction, frame):
    with trace.open('a', encoding='utf-8') as log:
        log.write(json.dumps([direction, frame], ensure_ascii=False) + '\n')


def send(**fields):
    frame = {'jsonrpc': '2.0', **fields}
    record('agent', frame)
    print(json.dumps(frame, ensure_ascii=False), flush=True)


def send_batch(frames):
    """把多帧一次写进 stdout：模拟「响应与通知同批落在同一读缓冲」。"""
    for frame in frames:
        record('agent', frame)
    sys.stdout.write(''.join(json.dumps(frame, ensure_ascii=False) + '\n' for frame in frames))
    sys.stdout.flush()


def reply(request, result):
    send(id=request['id'], result=result)


def error(request, code, message):
    send(id=request['id'], error={'code': code, 'message': message})


def update(sid, kind, **fields):
    send(method='session/update', params={'sessionId': sid, 'update': {'sessionUpdate': kind, **fields}})


def chunk(sid, text):
    update(sid, 'agent_message_chunk', content={'type': 'text', 'text': text})


def text_unit(body):
    return f'§\n{body}\n§\n'


#: 真实 AGY 1.5.27 MCP 帧（EVIDENCE/agy-mcp-control-probe/frames.json）：
#: MCP 调用统一走 `call_mcp_tool`，来源/工具名在 rawInput 三元组里，终态带
#: rawOutput（JSON 字符串）与 content[0].content.text。
def mcp_update(sid, *, tool_id='call_1', server='nonebot', tool='submit_control',
               arguments=None, status='in_progress', result=None, first=False):
    update = {
        'sessionUpdate': 'tool_call' if first else 'tool_call_update',
        'toolCallId': tool_id,
        'name': 'call_mcp_tool',
        'kind': 'execute',
        'title': f'MCP Tool {tool}',
        'status': status,
        'rawInput': {'ServerName': server, 'ToolName': tool,
                     'Arguments': dict(arguments or {'reply_to': 'm:12345'})},
    }
    if result is not None:
        text = json.dumps(result, ensure_ascii=False)
        update['rawOutput'] = text
        update['content'] = [{'type': 'content', 'content': {'type': 'text', 'text': text}}]
    send(method='session/update', params={'sessionId': sid, 'update': update})


def mcp_tool_call(sid, *, server='nonebot', tool='submit_control', arguments=None,
                  allow=True, result=None, tool_id='call_1'):
    """一次完整 MCP 工具调用：start → permission → (allow) in_progress → completed。"""
    mcp_update(sid, tool_id=tool_id, server=server, tool=tool, arguments=arguments, first=True)
    options = [{'optionId': 'allow', 'kind': 'allow_once', 'name': 'Allow'},
               {'optionId': 'deny', 'kind': 'reject_once', 'name': 'Deny'}]
    tool_call = {'sessionUpdate': 'tool_call', 'toolCallId': tool_id, 'name': 'call_mcp_tool',
                 'kind': 'execute', 'title': f'MCP Tool {tool}', 'status': 'pending',
                 'rawInput': {'ServerName': server, 'ToolName': tool,
                              'Arguments': dict(arguments or {'reply_to': 'm:12345'})}}
    send(method='session/request_permission', id='perm-1',
         params={'sessionId': sid, 'toolCall': tool_call, 'options': options})
    answer = wait_for(lambda f: f.get('id') == 'perm-1' and 'result' in f)
    outcome = (answer.get('result') or {}).get('outcome') or {}
    if outcome.get('optionId') != 'allow':
        mcp_update(sid, tool_id=tool_id, server=server, tool=tool, status='cancelled')
        return False
    mcp_update(sid, tool_id=tool_id, server=server, tool=tool, status='in_progress')
    mcp_update(sid, tool_id=tool_id, server=server, tool=tool, status='completed', result=result)
    return True


CONTROL_RECEIPT = {
    # domain 用业务会话域（与生产 submit_control 的 session_domain 同口径）。
    'ok': True, 'registered': True, 'pending': 1, 'scope': 'private', 'target_id': '1',
    'domain': 'qqtpc', 'fields': ['reply_to'], 'control': {'reply_to': 'm:12345'}, 'error': None,
}


def commands_update_frame(sid):
    """真机 ``available_commands_update`` 帧（session/new 与 session/resume 同形）。"""
    commands = (
        [{'name': 'plan', 'description': 'Plan'}, {'name': 'schedule', 'description': 'Schedule'}]
        if scenario == 'custom-agent-no-compact'
        else [
            {'name': 'compact', 'description': 'Compact the conversation'},
            {'name': 'help', 'description': 'Show help'},
        ]
    )
    return {'jsonrpc': '2.0', 'method': 'session/update',
            'params': {'sessionId': sid, 'update': {
                'sessionUpdate': 'available_commands_update',
                'availableCommands': commands}}}


INFO = {'name': 'Antigravity ACP Server', 'version': '1.5.27'}


def capabilities():
    caps = {
        'loadSession': True,
        'promptCapabilities': {'image': True, 'audio': True, 'embeddedContext': True},
        'sessionCapabilities': {'resume': {}, 'close': {}, 'load': {}, 'list': {}, 'fork': {}},
        'mcpCapabilities': {'http': True},
        '_meta': {'antigravity': {'tier': True, 'systemPrompt': {'append': True}, 'autoReview': True}},
    }
    if scenario in ('no-close', 'slow-new-no-close'):
        caps['sessionCapabilities'].pop('close', None)
    return caps


def load_store():
    try:
        data = json.loads(store_path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_store(store):
    store_path.write_text(json.dumps(store), encoding='utf-8')


def read_client_frame():
    """Nested read for permission/cancel waits; returns parsed client frame."""
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    frame = json.loads(line)
    record('client', frame)
    return frame


def wait_for(predicate):
    while True:
        frame = read_client_frame()
        if predicate(frame):
            return frame


store = load_store()
sessions = store.setdefault('sessions', {})
store.setdefault('counter', 0)
if scenario == 'resume-only' and not sessions:
    sessions['s1'] = {'system': None}
    store['counter'] = 1
save_store(store)

def new_sid():
    store['counter'] += 1
    return f's{store["counter"]}'


def handle_prompt(frame):
    params = frame.get('params') or {}
    sid = params.get('sessionId')
    prompt = params.get('prompt')
    texts = [b.get('text') for b in prompt or [] if isinstance(b, dict) and b.get('type') == 'text']
    first_text = texts[0] if texts else ''
    if scenario == 'permission-once':
        options = [{'optionId': 'oa', 'kind': 'allow_once', 'name': 'Allow once'},
                   {'optionId': 'od', 'kind': 'reject_once', 'name': 'Deny'}]
        tool = {'toolCallId': 't1', 'title': 'fixture operation', 'name': 'run_shell',
                'rawInput': {'command': 'echo fixture', 'cwd': '/tmp'}}
        send(method='session/request_permission', id='perm-1',
             params={'sessionId': sid, 'toolCall': tool, 'options': options})
        answer = wait_for(lambda f: f.get('id') == 'perm-1' and 'result' in f)
        outcome = (answer.get('result') or {}).get('outcome') or {}
        if outcome.get('optionId') == 'oa':
            chunk(sid, text_unit('许可结案'))
        else:
            chunk(sid, text_unit('已拒绝'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario in ('permission-mcp', 'permission-mcp-other', 'permission-mcp-unknown'):
        server, tool_name = {
            'permission-mcp': ('nonebot', 'get_recent_messages'),
            'permission-mcp-other': ('github', 'delete_all'),
            'permission-mcp-unknown': ('nonebot', 'rm_rf'),
        }[scenario]
        options = [{'optionId': 'oa', 'kind': 'allow_once', 'name': 'Allow once'},
                   {'optionId': 'od', 'kind': 'reject_once', 'name': 'Deny'}]
        tool = {'toolCallId': 't1', 'title': f'MCP Tool {tool_name}', 'name': 'call_mcp_tool',
                'rawInput': {'ServerName': server, 'ToolName': tool_name,
                             'Arguments': {'limit': 1}}}
        send(method='session/request_permission', id='perm-1',
             params={'sessionId': sid, 'toolCall': tool, 'options': options})
        answer = wait_for(lambda f: f.get('id') == 'perm-1' and 'result' in f)
        outcome = (answer.get('result') or {}).get('outcome') or {}
        if outcome.get('optionId') == 'oa':
            chunk(sid, text_unit('MCP 放行'))
        else:
            chunk(sid, text_unit('MCP 拒绝'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'control-receipt':
        chunk(sid, text_unit('准备登记'))
        allowed = mcp_tool_call(sid, tool='submit_control', arguments={'reply_to': 'm:12345'},
                                result=CONTROL_RECEIPT)
        chunk(sid, text_unit('已完成' if allowed else '未登记'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'tool-then-close':
        # 工具起点 + 正文后挂起，等 /clear 的 session/close；随后再发迟到的完成帧。
        mcp_update(sid, first=True, status='in_progress')
        chunk(sid, text_unit('第一段'))
        wait_for(lambda f: f.get('method') == 'session/close')
        mcp_update(sid, status='completed', result=CONTROL_RECEIPT)
        chunk(sid, text_unit('迟到正文'))
        return
    if scenario == 'control-after-tool':
        # 真机顺序：普通工具先完成（此时还没有任何正文），随后才分段输出正文并登记控制。
        update(sid, 'tool_call', toolCallId='read-1', name='read_file',
               title='read file', status='in_progress', rawInput={'path': '/tmp/fixture'})
        update(sid, 'tool_call_update', toolCallId='read-1', status='completed')
        chunk(sid, text_unit('第一段'))
        allowed = mcp_tool_call(sid, tool='submit_control', arguments={'reply_to': 'm:12345'},
                                result=CONTROL_RECEIPT)
        chunk(sid, text_unit('第二段' if allowed else '未登记'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'control-no-permission':
        # 免权限弹窗：`tool_call(in_progress)` → `tool_call_update(completed)`，没有
        # session/request_permission 这一跳（真机内置工具 Frame 7→8 同形）。
        chunk(sid, text_unit('准备登记'))
        mcp_update(sid, first=True, status='in_progress')
        mcp_update(sid, status='completed', result=CONTROL_RECEIPT)
        chunk(sid, text_unit('已完成'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'control-rawoutput':
        # 起点帧只把工具名放在 rawOutput（JSON 字符串）里，rawInput 缺席。
        chunk(sid, text_unit('准备登记'))
        origin = json.dumps({'ServerName': 'nonebot', 'ToolName': 'submit_control',
                             'Arguments': {'reply_to': 'm:12345'}}, ensure_ascii=False)
        update(sid, 'tool_call_update', toolCallId='call-r1', name='call_mcp_tool',
               title='MCP Tool submit_control', status='in_progress', rawOutput=origin)
        receipt = json.dumps(CONTROL_RECEIPT, ensure_ascii=False)
        update(sid, 'tool_call_update', toolCallId='call-r1', name='call_mcp_tool', status='completed',
               rawOutput=receipt, content=[{'type': 'content',
                                           'content': {'type': 'text', 'text': receipt}}])
        chunk(sid, text_unit('已完成'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'body-overflow':
        chunk(sid, text_unit('短句'))
        chunk(sid, '§\n' + ('长' * 4500) + '\n§\n')
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'stop-missing':
        chunk(sid, text_unit('没有终态'))
        reply(frame, {})
        return
    if scenario == 'json':
        chunk(sid, '{"facts": [{"text": "用户喜欢蓝色", "kind": "preference", '
                   '"confidence": 0.9, "subject_id": "u:1", "relation": {"type": "add"}, '
                   '"sources": ["m:1"]}]}')
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'json-prose':
        chunk(sid, '好的，这是抽取结果：{"facts": []}')
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'late-end-turn':
        chunk(sid, text_unit('本来要发'))
        wait_for(lambda f: f.get('method') == 'session/cancel')
        # 对端在收到 cancel 前已经决定收尾：迟到的 end_turn 不得当成正常完成。
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'steer-max-tokens':
        if first_text == 'A':
            chunk(sid, text_unit('A1'))
            steer_frame = wait_for(lambda f: f.get('method') == 'session/prompt' and
                                   (f.get('params') or {}).get('sessionId') == sid)
            reply(frame, {'stopReason': 'end_turn'})
            chunk(sid, text_unit('B1'))
            reply(steer_frame, {'stopReason': 'max_tokens'})
            return
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'clear':
        if sid == 's1':
            chunk(sid, text_unit('不会完成'))
            return  # 保持挂起等取消／关闭；不伪造终态
        chunk(sid, text_unit('清理后正常'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'cancel':
        chunk(sid, '§\n半截')
        wait_for(lambda f: f.get('method') == 'session/cancel')
        reply(frame, {'stopReason': 'cancelled'})
        return
    if scenario == 'no-reply':
        return  # 永不回应：等客户端超时后 session/cancel
    if scenario == 'app-error':
        error(frame, -32603, 'execution error')
        return
    if scenario == 'steer-no-boundary':
        if first_text == 'A':
            chunk(sid, text_unit('A1') + '\n' + text_unit('A2') + '\n§\n')
            # 等 steer 的第二条 prompt 到达；旧 RPC 先结束，旧正文随后继续。
            steer_frame = wait_for(lambda f: f.get('method') == 'session/prompt' and
                                   (f.get('params') or {}).get('sessionId') == sid)
            reply(frame, {'stopReason': 'end_turn'})
            chunk(sid, 'A3\n§')
            update(sid, 'usage_update', used=10)
            chunk(sid, '\n\n' + text_unit('STEER_OK'))
            reply(steer_frame, {'stopReason': 'end_turn'})
            return
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'steer-boundary':
        if first_text == 'A':
            chunk(sid, text_unit('A1'))
            steer_frame = wait_for(lambda f: f.get('method') == 'session/prompt' and
                                   (f.get('params') or {}).get('sessionId') == sid)
            # 旧 1.5.9 的真边界帧；1.5.27 已取消。
            update(sid, 'user_message_chunk', messageId='u2')
            reply(frame, {'stopReason': 'end_turn'})
            chunk(sid, text_unit('B1'))
            reply(steer_frame, {'stopReason': 'end_turn'})
            return
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'timeout':
        chunk(sid, text_unit('不会完成'))
        return
    if scenario == 'crash-first':
        marker = Path(trace).with_suffix('.crashed')
        if not marker.exists():
            marker.write_text('1', encoding='utf-8')
            chunk(sid, text_unit('已受理开始干活'))
            sys.exit(1)
        chunk(sid, text_unit(f'重连后收到:{first_text}'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'stream':
        chunk(sid, '§\nA1\n§\n\n§\n')
        chunk(sid, 'A2\n§\n\n§\n')
        chunk(sid, 'A3\n§')
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'tail':
        chunk(sid, text_unit('A') + '§\nB')
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'same-text':
        chunk(sid, text_unit('同一句'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'plain':
        if first_text.strip().startswith('/compact'):
            chunk(sid, text_unit('命令被当正文'))
        else:
            chunk(sid, text_unit('普通回复'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'compact':
        if first_text.strip().startswith('/compact'):
            chunk(sid, text_unit('压缩完成'))
        else:
            chunk(sid, text_unit('压缩后还记得'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'images':
        chunk(sid, text_unit('收到图片'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'two-turns':
        if first_text == '第一轮':
            chunk(sid, text_unit('回答一'))
        else:
            chunk(sid, text_unit('回答二'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'model':
        chunk(sid, text_unit('模型已选'))
        reply(frame, {'stopReason': 'end_turn'})
        return
    if scenario == 'steer-noop':
        chunk(sid, '§\nA1\n§\n')
        chunk(sid, 'A2\n§\n')
        reply(frame, {'stopReason': 'end_turn'})
        return
    # minimal / resume / system-prompt 场景
    if first_text == '第二轮':
        chunk(sid, text_unit('第二轮回答'))
    else:
        chunk(sid, text_unit('你好'))
    reply(frame, {'stopReason': 'end_turn'})


for line in sys.stdin:
    frame = json.loads(line)
    record('client', frame)
    method = frame.get('method')
    params = frame.get('params') or {}
    if method == 'initialize':
        reply(frame, {'protocolVersion': 1, 'agentInfo': INFO, 'agentCapabilities': capabilities(),
                      'authMethods': [{'id': 'oauth-personal', 'name': 'Log in with Google'}]})
    elif method == 'session/new':
        if scenario in ('slow-new', 'slow-new-no-close'):
            # 让 session/new 的响应晚到，测试可以在 RPC 在途时执行 /clear。
            import time
            time.sleep(0.4)
        sid = new_sid()
        sessions[sid] = {'system': ((params.get('_meta') or {}).get('antigravity') or {})
                         .get('systemPrompt', {}).get('append')}
        save_store(store)
        setup = {'sessionId': sid}
        # resume-lost-model-empty：只有首个会话广告模型；-32602 重建出来的空白会话
        # 不广告（用来验证「半建会话 set_model 失败」的真实时序）。
        advertise = scenario != 'model-empty' and not (
            scenario == 'resume-lost-model-empty' and len(sessions) > 1)
        if advertise:
            setup['models'] = {'availableModels': [
                {'modelId': 'gemini-4-neon', 'name': 'Gemini 4 Neon'},
                {'modelId': 'gemini-4-carbon', 'name': 'Gemini 4 Carbon'},
            ]}
        commands_update = commands_update_frame(sid)
        if scenario == 'plain':
            reply(frame, setup)
        elif scenario == 'delayed-commands':
            import time
            reply(frame, setup)
            time.sleep(0.03)
            send(method=commands_update['method'], params=commands_update['params'])
        else:
            # 真机／高负载下响应与紧随的通知会落在同一次管道读缓冲里：一律同批写入，
            # 让「同步登记点」成为确定性前提，而不是靠调度运气。
            send_batch([{'jsonrpc': '2.0', 'id': frame['id'], 'result': setup}, commands_update])
    if scenario == 'resume-lost' and method == 'session/resume':
        # 对端已经没有这个会话：客户端必须在 prompt 之前重建。
        error(frame, -32602, 'session not found')
        continue
    if scenario == 'resume-lost-model-empty' and method == 'session/resume':
        error(frame, -32602, 'session not found')
        continue
    elif method == 'session/resume':
        sid = params.get('sessionId')
        if sid not in sessions:
            error(frame, -32602, 'session not found')
            continue
        meta = ((params.get('_meta') or {}).get('antigravity') or {}).get('systemPrompt', {})
        append = meta.get('append') if isinstance(meta, dict) else None
        if isinstance(append, str):
            sessions[sid]['system'] = append
            save_store(store)
        if scenario == 'resume-batch':
            # 跨重启首次 resume：响应与 available_commands_update 同批到达。
            send_batch([{'jsonrpc': '2.0', 'id': frame['id'], 'result': {}},
                        commands_update_frame(sid)])
        elif scenario == 'delayed-commands':
            import time
            reply(frame, {})
            time.sleep(0.03)
            commands_update = commands_update_frame(sid)
            send(method=commands_update['method'], params=commands_update['params'])
        elif scenario == 'custom-agent-no-compact':
            send_batch([{'jsonrpc': '2.0', 'id': frame['id'], 'result': {}},
                        commands_update_frame(sid)])
        else:
            reply(frame, {})
    elif method == 'session/set_model':
        store['last_model'] = params.get('modelId')
        sessions.setdefault(params.get('sessionId'), {})['model'] = params.get('modelId')
        save_store(store)
        reply(frame, {})
    elif method == 'session/close':
        sid = params.get('sessionId')
        if scenario != 'custom-agent-no-compact':
            sessions.pop(sid, None)
            save_store(store)
        reply(frame, {})
    elif method == 'session/prompt':
        handle_prompt(frame)
    elif 'id' not in frame or frame.get('id') is None:
        # 通知（session/cancel 等）没有应答义务，不回错误帧。
        continue
    else:
        error(frame, -32601, f'unsupported method: {method}')
