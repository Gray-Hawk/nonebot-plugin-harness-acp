"""Project the existing Hermes admission and committed transcript onto ACP v2."""
import asyncio
from contextlib import suppress
from functools import partial
import json
import uuid

from aiohttp import WSMsgType
from acp_adapter.elicitation import build_clarify_elicitation, client_supports_form_elicitation, elicited_answer
from acp_adapter.tools import _tool_result_failed
from hermes_state_runtime import RuntimeStoreError, get_session_admission, list_session_admissions
from gateway.session_contract import SessionRef

from . import turn_context
from .events import PRINCIPAL
from .native import require_unicode
from .rpc import RpcError, invalid, receive


def text_blocks(text):
    return [{'type': 'text', 'text': text}] if text else []


def assistant_id(aid):
    return f'{aid}:assistant'


def persisted_prompt(db, sid, aid):
    with db._read_ctx() as conn:
        return conn.execute("SELECT 1 FROM messages WHERE session_id = ? AND platform_message_id = ? AND role = 'user'",
                            (sid, aid)).fetchone() is not None


class Preview:
    def __init__(self, native, transport, prompts, editor_context):
        self.native, self.transport, self.prompts = native, transport, prompts
        self.editor_context = editor_context
        self.initialized = False
        self.insertions = {}  # Unsettled RPCs from this socket only, not an admission store.
        self.running = {}  # Session -> admission named by the native start event.
        self.controls = {}  # Outstanding reverse JSON-RPC requests, scoped to this socket.
        self.form = False

    async def update(self, sid, kind, **fields):
        await self.transport.send({'jsonrpc': '2.0', 'method': 'session/update', 'params': {
            'sessionId': sid, 'update': {'sessionUpdate': kind, **fields},
        }})

    async def state(self, sid, state, **fields):
        await self.update(sid, 'state_update', state=state, **fields)

    async def initialize(self, params):
        version, info = params.get('protocolVersion'), params.get('info')
        if type(version) is not int or not 0 <= version <= 65535:
            raise invalid('invalid_protocol_version')
        if version < 2:
            raise RpcError(-32022, 'Unsupported protocol version', requested=version, supported=[2])
        if version == 2 and (not isinstance(info, dict) or not all(isinstance(info.get(k), str) for k in ('name', 'version'))):
            raise invalid('invalid_client_info')
        self.native.connect()
        static_prompt = self.prompts is not None and self.prompts.available
        self.native.preview_capabilities = {'systemPrompt': static_prompt}
        self.form = client_supports_form_elicitation(params)
        self.initialized = True
        return {'protocolVersion': 2, 'info': {'name': 'hermes-agent', 'version': '1.0.0'}, 'capabilities': {'session': {
            'prompt': {'_meta': {turn_context.KEY: {'version': 1}}} if self.editor_context is not None else {},
            'mcp': {'http': {}, 'stdio': {}},
            **({'systemPrompt': {}} if static_prompt else {}),
        }}}

    async def dispatch(self, method, params, *, notification):
        if not self.initialized and method != 'initialize':
            raise RpcError(-32000, 'Initialize this connection first')
        if method == 'session/cancel' and notification:
            await self.cancel(params)
            return None
        handlers = {'initialize': self.initialize, 'session/new': self.new, 'session/resume': self.resume,
                    'session/prompt': self.prompt, 'session/close': self.close}
        if method not in handlers:
            raise RpcError(-32601, 'Method not found')
        if notification:
            raise invalid('rpc_id_required')
        return await handlers[method](params)

    async def new(self, params):
        return await self.native.new_editor(params)

    async def resume(self, params):
        sid, replay = params.get('sessionId'), params.get('replayFrom')
        if replay is not None and replay != {'type': 'start'}:
            raise invalid('unsupported_replay_cursor', field='replayFrom')
        try:
            snapshot = await self.native.resume_editor({key: value for key, value in params.items() if key != 'replayFrom'})
        except RuntimeStoreError as exc:
            if exc.reason == 'not_found':
                raise RpcError(-32002, 'Session not found', sessionId=sid) from None
            raise

        if replay is not None:
            await self.replay(sid)
            await self.update(sid, 'replay_complete')
        await self.state(sid, 'running' if snapshot.handle.execution_state == 'running' else 'idle')
        if snapshot.handle.execution_state == 'running':
            for entry in snapshot.pending:
                if entry.status != 'started':
                    continue
                row = await asyncio.to_thread(get_session_admission, self.transport.db, admission_id=entry.admission_id)
                if row is not None and row['principal_id'] == PRINCIPAL:
                    self.running[sid] = entry.admission_id
                    for body in snapshot.prompts:
                        await self.ask(sid, entry.admission_id, body['kind'], body)
        return {}

    async def replay(self, sid):
        # A retained input's durable platform message ID is the native admission ID.
        authority = self.native.authority
        target = authority.physical_target(SessionRef(authority.profile_id, sid))
        messages = await asyncio.to_thread(self.transport.db.get_messages, target, include_ancestors=True)
        aid = None
        assistant = []
        pending_tools = {}
        for row in messages:
            if row['role'] == 'user':
                if aid is not None and assistant:
                    await self.update(sid, 'agent_message', messageId=assistant_id(aid), content=assistant)
                aid, assistant = None, []
                pending_tools.clear()
                if input_id := row.get('platform_message_id'):
                    entry = await asyncio.to_thread(get_session_admission, self.transport.db, admission_id=input_id)
                    if entry is not None and entry['principal_id'] == PRINCIPAL and isinstance(row['content'], str):
                        aid = input_id
                        await self.update(sid, 'user_message', messageId=aid, content=text_blocks(row['content']))
            elif aid is not None and row['role'] == 'assistant':
                if isinstance(row['content'], str):
                    assistant.extend(text_blocks(row['content']))
                for call in row.get('tool_calls') or ():
                    tool = call['id']
                    function = call['function']
                    pending_tools[tool] = function['name']
                    fields = {'toolCallId': tool, 'name': function['name'], 'title': function['name']}
                    if 'arguments' in function:
                        fields['rawInput'] = function['arguments']
                        with suppress(TypeError, ValueError):
                            fields['rawInput'] = json.loads(function['arguments'])
                    await self.update(sid, 'tool_call_update', **fields)
            elif aid is not None and row['role'] == 'tool' and (tool := row.get('tool_call_id')) in pending_tools:
                name = pending_tools.pop(tool)
                result = row['content']
                # A retained result settles the call. Keep the native output verbatim.
                text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                await self.update(sid, 'tool_call_update', toolCallId=tool, rawOutput=result,
                                  status='failed' if _tool_result_failed(text, name) else 'completed',
                                  content=[{'type': 'content', 'content': block} for block in text_blocks(text)])
        if aid is not None and assistant:
            await self.update(sid, 'agent_message', messageId=assistant_id(aid), content=assistant)

    async def prompt(self, params):
        sid, key = params.get('sessionId'), params.get('idempotencyKey')
        if not isinstance(sid, str) or sid not in self.native.subscriptions:
            raise RpcError(-32002, 'Session not found', sessionId=sid)
        if key is None:
            key = uuid.uuid4().hex
        if not isinstance(key, str) or not key.strip() or len(key.encode('utf-8', 'surrogatepass')) > 255:
            raise invalid('invalid_idempotency_key', field='idempotencyKey')
        blocks = params.get('prompt')
        if (not isinstance(blocks, list) or not blocks or any(not isinstance(block, dict)
                or block.get('type') != 'text' or not isinstance(block.get('text'), str) for block in blocks)):
            raise invalid('unsupported_prompt_content', field='prompt')
        text = '\n\n'.join(block['text'] for block in blocks)
        if not text.strip() or len(text) > 65_536 or text.lstrip().startswith('/'):
            raise invalid('invalid_text', field='prompt')
        require_unicode(key, 'idempotencyKey')
        require_unicode(text, 'prompt')
        context = turn_context.standard(params.get('_meta'))
        stage = None
        if context is not None:
            if self.editor_context is None:
                raise invalid('invalid_turn_context', field=turn_context.KEY)
            stage = partial(self.editor_context.stage, text=context)
        receipt = await self.native.submit(sid, key, text, None, stage_editor=stage)
        aid = receipt['admissionId']
        authority = self.native.authority
        target = authority.physical_target(SessionRef(authority.profile_id, sid))
        waiter = self.insertions.get(aid)
        if waiter is not None:
            await asyncio.shield(waiter)
            return {'messageId': aid}
        if receipt['status'] == 'terminal' and await asyncio.to_thread(persisted_prompt, self.transport.db, target, aid):
            return {'messageId': aid}
        waiter = asyncio.get_running_loop().create_future()
        self.insertions[aid] = waiter
        try:
            # message.start is a committed native claim, not a committed user row. The ordinary
            # Hermes turn-start flush supplies the insertion receipt; neither claim nor model finish does.
            while not waiter.done():
                if await asyncio.to_thread(persisted_prompt, self.transport.db, target, aid):
                    if not waiter.done():
                        await self.update(sid, 'user_message', messageId=aid, content=blocks)
                        if not waiter.done():
                            waiter.set_result(None)
                    break
                row = await asyncio.to_thread(get_session_admission, self.transport.db, admission_id=aid)
                if row is None or row['status'] in ('terminal', 'unknown'):
                    if not waiter.done():
                        code = -32800 if row and row['outcome'] in ('cancelled', 'interrupted') else -32603
                        waiter.set_exception(RpcError(code, 'Prompt not inserted'))
                    break
                await asyncio.sleep(0.01)
            await waiter
            return {'messageId': aid}
        finally:
            self.insertions.pop(aid, None)

    async def cancel(self, params):
        sid = params.get('sessionId')
        if sid not in self.native.subscriptions:
            return
        rows = await asyncio.to_thread(list_session_admissions, self.transport.db, session_id=sid)
        for row in reversed(rows):
            if row['principal_id'] == PRINCIPAL:
                await self.native.cancel({'sessionId': sid, 'admissionId': row['admission_id']})

    async def close(self, params):
        await self.cancel(params)
        await self.native.close(params)
        return {}

    async def ask(self, sid, aid, kind, body):
        if kind == 'clarify':
            if not self.form:
                return
            method = 'elicitation/create'
            params = build_clarify_elicitation(sid, body)
        elif kind == 'approval':
            method = 'session/request_permission'
            options = [{'optionId': choice, 'name': name, 'kind': disposition}
                       for choice, name, disposition in (('once', 'Allow once', 'allow_once'), ('deny', 'Reject', 'reject_once'))
                       if choice in body.get('choices', [])]
            if not options:
                return
            params = {'sessionId': sid, 'title': body.get('description') or 'Approve operation', 'options': options}
            if command := body.get('command'):
                params['description'] = command
        else:
            return
        args = {'sessionId': sid, 'admissionId': aid, 'executionGeneration': body['execution_generation'],
                'promptId': body['prompt_id']}
        if any(other == args for _, other, _ in self.controls.values()):
            return
        rid = 'editor-control-' + uuid.uuid4().hex
        self.controls[rid] = (kind, args, params)
        await self.transport.send({'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params})

    async def answer(self, frame):
        pending = self.controls.pop(frame['id'], None)
        if pending is None or not isinstance(result := frame.get('result'), dict):
            return
        kind, args, params = pending
        if kind == 'clarify':
            if result.get('action') == 'accept':
                from jsonschema import Draft202012Validator
                if not Draft202012Validator(params['requestedSchema']).is_valid(result.get('content')):
                    return
            value = elicited_answer(result)
            if value is None:
                return
            args['answer'] = value
        else:
            outcome = result.get('outcome')
            if not isinstance(outcome, dict) or outcome.get('outcome') != 'selected':
                return
            option = outcome.get('optionId')
            if not any(item['optionId'] == option for item in params['options']):
                return
            args['choice'] = option
        with suppress(RuntimeStoreError, RpcError):  # An interrupted or expired request has no live waiter.
            await self.native.respond(args, kind=kind)

    async def retire_controls(self, sid, prompt_id=None):
        for rid, (_, args, _) in tuple(self.controls.items()):
            if args['sessionId'] == sid and (prompt_id is None or args['promptId'] == prompt_id):
                del self.controls[rid]
                await self.transport.send({'jsonrpc': '2.0', 'method': '$/cancel_request', 'params': {'requestId': rid}})

    async def event(self, frame):
        sid, aid, kind = frame['sessionId'], frame['admissionId'], frame['type']
        body = frame['payload']
        if kind == 'message.start':
            self.running[sid] = aid
            await self.state(sid, 'running')
            return
        if self.running.get(sid) != aid:
            return
        if waiter := self.insertions.get(aid):
            with suppress(RpcError):
                await asyncio.shield(waiter)
        if kind in ('approval.request', 'clarify.request'):
            await self.ask(sid, aid, kind.partition('.')[0], body)
        elif kind in ('approval.settled', 'clarify.settled'):
            await self.retire_controls(sid, body.get('prompt_id'))
        elif kind == 'message.delta' and body.get('text'):
            await self.update(sid, 'agent_message_chunk', messageId=assistant_id(aid), content={'type': 'text', 'text': body['text']})
        elif kind == 'tool.start' and (tool := body.get('tool_call_id') or body.get('tool_id')):
            await self.update(sid, 'tool_call_update', toolCallId=tool, status='in_progress',
                              title=body.get('tool_name') or body.get('name') or 'Tool')
        elif kind == 'tool.complete' and (tool := body.get('tool_call_id') or body.get('tool_id')):
            result = body.get('result')
            fields = {'content': [{'type': 'content', 'content': block} for block in text_blocks(result)]}
            if isinstance(result, str):
                with suppress(ValueError):
                    output = json.loads(result)
                    if isinstance(output, dict) and isinstance(output.get('structuredContent'), dict):
                        output = output['structuredContent']
                    if isinstance(output, dict) and isinstance(output.get('result'), str):
                        with suppress(ValueError):
                            output = json.loads(output['result'])
                    fields['rawOutput'] = output
            await self.update(sid, 'tool_call_update', toolCallId=tool,
                              status='failed' if body.get('is_error') else 'completed', **fields)
        elif kind == 'message.complete':
            await self.retire_controls(sid)
            await self.update(sid, 'agent_message', messageId=assistant_id(aid), content=text_blocks(body.get('text')))
            self.running.pop(sid, None)
            reason = {'completed': 'end_turn', 'cancelled': 'cancelled', 'interrupted': 'cancelled'}
            await self.state(sid, 'idle', stopReason=reason.get(frame.get('durableOutcome'), 'error'))


async def standard_dispatch(ws, native, transport, sockets, prompts, editor_context):
    preview = transport.standard = Preview(native, transport, prompts, editor_context)
    tasks = set()

    async def send_reply(text):
        try:
            frame = json.loads(text)
        except ValueError:
            frame = None
        if (isinstance(frame, dict) and frame.get('jsonrpc') == '2.0' and 'method' not in frame
                and isinstance(frame.get('id'), str) and frame['id'] in preview.controls):
            await preview.answer(frame)
            return
        reply = await receive(text, preview.dispatch)
        if reply is not None:
            await transport.send(reply)

    try:
        async for message in ws:
            if message.type is WSMsgType.TEXT:
                task = asyncio.create_task(send_reply(message.data))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await native.disconnect()
        finally:
            sockets.discard(ws)
    return ws
