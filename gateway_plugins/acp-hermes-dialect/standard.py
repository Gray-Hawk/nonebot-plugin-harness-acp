"""Project the existing Hermes admission and committed transcript onto ACP v2.

The insertion receipt is produced by the plugin's official ``pre_llm_call`` hook
(:mod:`insertion`), which persists the current user message with the agent's native
``_persist_session`` before turn-start compression and before any model call. This module
waits on that receipt instead of polling a turn-start flush.
"""
import asyncio
from contextlib import suppress
import contextvars
from functools import partial
import json
import uuid

from aiohttp import WSMsgType
from acp_adapter.elicitation import build_clarify_elicitation, client_supports_form_elicitation, elicited_answer
from acp_adapter.tools import _tool_result_failed
from agent.message_metadata import WITHHELD_PROMPT
from gateway.session_contract import SessionRef
from persistence.core.errors import AuthorityRefusal

from . import commands
from . import store as persistence
from . import session_always
from . import turn_context
from .events import PRINCIPAL
from .insertion import NOT_INSERTED, fingerprint, pre_submit_refusal
from .native import require_unicode
from .rpc import RpcError, invalid, receive


def text_blocks(text):
    return [{'type': 'text', 'text': text}] if text else []


#: The insertion whose ``session/prompt`` reply the current task is answering. ``prompt()``
#: and the socket loop's reply writer run in the same task, so the task's own context is the
#: exact correlation: no shared map, and a second prompt on the same socket cannot overwrite
#: it. Only after the reply frame is written does the turn's event barrier open.
_REPLY_OWNERS = contextvars.ContextVar('acp_prompt_reply_owners', default=None)


def own_reply(insertion):
    owners = _REPLY_OWNERS.get()
    if owners is None:
        _REPLY_OWNERS.set([insertion])
    else:
        owners.append(insertion)


#: Session updates this task must write only once its JSON-RPC reply is on the wire. A
#: command's lifecycle belongs to its prompt reply — a client that correlates later events by
#: the receipt must have it before anything else in the same lifecycle arrives.
_AFTER_REPLY = contextvars.ContextVar('acp_after_reply', default=None)


def after_reply(frames):
    """Queue ``(session_id, kind, fields)`` updates for after this task's reply is written."""
    pending = _AFTER_REPLY.get()
    if pending is None:
        _AFTER_REPLY.set(list(frames))
    else:
        pending.extend(frames)


def not_inserted_stop(outcome, insertion, failure=None):
    """The locked ACP v2 stop reason (schema 2.0.0-beta.4) for a turn that never inserted.

    ``cancelled`` is reserved for the client's own decision — the spec makes it a ``MUST``
    even when aborting raises. Everything else that failed before insertion (a SQLite write
    failure, no database, a refused turn identity) is ``error``, which the spec names
    explicitly for pre-insertion work; Hermes' ``completed`` outcome here only means the hook
    vetoed the turn, not that the Agent refused to continue.

    ``failure`` is the turn's first recorded reason. It is passed explicitly when the registry
    entry is already gone: the first subscriber retires it, and the others must still report
    the same reason from the bounded terminal record.
    """
    if outcome in ('cancelled', 'interrupted'):
        return {'stopReason': 'cancelled'}
    if failure is None:
        failure = getattr(insertion, 'failure', None)
    body = failure.body if isinstance(failure, RpcError) else None
    if body is not None and body.get('code') == -32800:
        return {'stopReason': 'cancelled'}
    return {'stopReason': 'error',
            'error': {'code': body.get('code') if body else -32603,
                      'message': (body or {}).get('message') or NOT_INSERTED}}


def assistant_id(aid):
    return f'{aid}:assistant'


class Preview:
    def __init__(self, native, transport, prompts, editor_context, insertions):
        self.native, self.transport, self.prompts = native, transport, prompts
        self.editor_context = editor_context
        self.insertions = insertions
        self.initialized = False
        self.running = {}  # Session -> admission named by the native start event.
        self.controls = {}  # Outstanding reverse JSON-RPC requests, scoped to this socket.
        self.form = False
        self.inbound = {}  # Session -> short lock serializing bind+submit+attach (wire FIFO).
        self.commits = set()  # In-flight submit+bind tasks: they outlive a cancelled caller.

    def gate(self, sid):
        """The connection's inbound gate for *sid*: prompts commit in arrival order."""
        lock = self.inbound.get(sid)
        if lock is None:
            lock = self.inbound[sid] = asyncio.Lock()
        return lock

    async def commit(self, insertion, sid, request_id, text, stage):
        """Submit and bind as one unit, so a cancelled caller cannot lose the binding.

        Hermes shields the admission's SQLite write: a disconnect that cancels the prompt's
        task cannot stop the commit, and the committed row is drained by Hermes itself. If the
        binding were left to that cancelled task, the drained turn would find no registry
        entry, run its unstamped original text through the model, and a same-key retry would
        execute it a second time. Running the pair in its own task means the binding lands
        with the commit; ``asyncio.shield`` only decides who waits for the answer.
        """
        receipt = await self.native.submit(sid, request_id, text, None, stage_editor=stage)
        # No await between the committed admission and this binding: the drain may claim the
        # row as soon as ``submit`` returns and schedule the turn whose hook needs the entry.
        self.insertions.attach(insertion, receipt['admissionId'])
        return receipt

    def commit_finished(self, task):
        self.commits.discard(task)
        if not task.cancelled():
            task.exception()  # a caller cancelled by a disconnect already answered its own error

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
        reply = await self.native.new_editor(params)
        entries = commands.catalogue()
        # The reply carries the negotiation; the follow-up frame is Hermes's own post-attach
        # notice, so a client that only reads updates learns the same list.
        after_reply([(reply['sessionId'], 'available_commands_update', {'availableCommands': entries})])
        return {**reply, 'availableCommands': entries}

    async def resume(self, params):
        sid, replay = params.get('sessionId'), params.get('replayFrom')
        if replay is not None and replay != {'type': 'start'}:
            raise invalid('unsupported_replay_cursor', field='replayFrom')
        try:
            snapshot = await self.native.resume_editor({key: value for key, value in params.items() if key != 'replayFrom'})
        except AuthorityRefusal as exc:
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
                row = await asyncio.to_thread(persistence.admission, self.transport.db, entry.admission_id)
                if row is not None and row['principal_id'] == PRINCIPAL:
                    self.running[sid] = entry.admission_id
                    for body in snapshot.prompts:
                        await self.ask(sid, entry.admission_id, body['kind'], body)
        return {'availableCommands': commands.catalogue()}

    async def replay(self, sid):
        # A retained input's durable platform message ID is the native admission ID.
        authority = self.native.authority
        target = authority.physical_target(SessionRef(authority.profile_id, sid))
        messages = await asyncio.to_thread(persistence.transcript, self.transport.db, target, include_ancestors=True)
        aid = None
        assistant = []
        pending_tools = {}
        for row in messages:
            if row['role'] == 'user':
                if aid is not None and assistant:
                    await self.update(sid, 'agent_message', messageId=assistant_id(aid), content=assistant)
                aid, assistant = None, []
                pending_tools.clear()
                if isinstance(row.get('display_metadata'), dict) and WITHHELD_PROMPT in row['display_metadata']:
                    # A native veto placeholder is not an accepted prompt: replaying it as
                    # ``user_message`` would fabricate a committed turn the client never sent.
                    continue
                if input_id := row.get('platform_message_id'):
                    entry = await asyncio.to_thread(persistence.admission, self.transport.db, input_id)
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
        if not text.strip() or len(text) > 65_536:
            raise invalid('invalid_text', field='prompt')
        slash = commands.parse(text)
        if slash is not None:
            return await self.slash(sid, *slash)
        if text.lstrip().startswith('/'):
            raise invalid('invalid_text', field='prompt')
        require_unicode(key, 'idempotencyKey')
        require_unicode(text, 'prompt')
        context = turn_context.standard(params.get('_meta'))
        stage = None
        if context is not None:
            if self.editor_context is None:
                raise invalid('invalid_turn_context', field=turn_context.KEY)
            stage = partial(self.editor_context.stage, text=context)
        # Same key in flight on this socket: one insertion, one identical result.
        running = self.insertions.pending_for_key(sid, key)
        if running is not None:
            if running.digest != fingerprint(text):
                raise invalid('idempotency_conflict', field='idempotencyKey')
            await asyncio.shield(running.waiter)
            if not running.echo.done():
                # The first request's ``user_message`` and receipt must be on the wire before
                # this second waiter answers the same message id.
                await asyncio.shield(running.echo)
            if not running.admission_id:
                raise RpcError(-32603, NOT_INSERTED)
            return {'messageId': running.admission_id}
        authority = self.native.authority
        st = persistence.store(authority)
        # Opened before the first await: a cancellation that lands while this prompt is still
        # binding or submitting must still find it and win.
        insertion = self.insertions.open(session_id=sid, key=key, text=text, authority=authority,
                                         owner=self.transport)
        # This task will answer this prompt: whoever writes the reply frame releases the
        # turn's event barrier (see ``send_reply``), so ``user_message`` and the
        # ``session/prompt`` receipt are both on the wire before any delta. There is
        # deliberately no ``finally`` that releases it here: ``publish`` (reply path) or
        # ``release_owned`` (disconnect) are the only places that may open the barrier.
        own_reply(insertion)
        try:
            # Committing in arrival order is what makes two back-to-back prompts FIFO: the
            # store read is a thread hop, so without this gate the later prompt's submit can
            # return first.
            async with self.gate(sid):
                request_id, settled = await asyncio.to_thread(bind_prompt_key, st, sid, key, text)
                if settled is not None:
                    insertion.settle_existing(settled)
                    return {'messageId': settled}
                refusal = pre_submit_refusal(insertion)
                if refusal is not None:
                    raise refusal
                # The submission and its binding are one shielded unit: a disconnect that
                # cancels this task while the commit is in flight must not separate them.
                commit = asyncio.create_task(self.commit(insertion, sid, request_id, text, stage))
                self.commits.add(commit)
                commit.add_done_callback(self.commit_finished)
                receipt = await asyncio.shield(commit)
            await asyncio.shield(insertion.waiter)
            await self.update(sid, 'user_message', messageId=receipt['admissionId'], content=blocks)
            return {'messageId': receipt['admissionId']}
        except BaseException as exc:
            # Every exit settles every waiter: a second same-key prompt must never hang, and
            # must never see an empty admission id.
            if not insertion.inserted:
                insertion.fail(exc if isinstance(exc, RpcError) else RpcError(-32603, NOT_INSERTED))
            raise

    async def slash(self, sid, name, arg):
        """Run one declared command; its whole lifecycle belongs to this prompt's reply.

        Hermes answers the command through its own mutation route (``commands.execute``). The
        reply is written first, then the lifecycle a local command uses (``running`` -> the
        report -> ``idle``), carrying the compaction boundary only when Hermes reported a
        committed compression.
        """
        receipt = f'{sid}:command:{uuid.uuid4().hex}'
        try:
            reply, operation, result = await commands.execute(self.native, sid, name, arg)
        except commands.Unsupported as exc:
            raise RpcError(-32603, str(exc)) from None
        frames = [(sid, 'state_update', {'state': 'running'})]
        if commands.compaction(operation, result) is not None:
            frames.append((sid, 'compaction_update', {
                'compactionId': f'{sid}:compress:{uuid.uuid4().hex[:16]}',
                'status': 'completed',
                'summary': text_blocks(reply),
            }))
        frames.append((sid, 'agent_message',
                       {'messageId': assistant_id(receipt), 'content': text_blocks(reply)}))
        frames.append((sid, 'state_update', {'state': 'idle', 'stopReason': 'end_turn'}))
        after_reply(frames)
        return {'messageId': receipt}

    async def cancel(self, params):
        sid = params.get('sessionId')
        if sid not in self.native.subscriptions:
            return
        # Cancellation first: these prompts answer -32800 and the official hook blocks them
        # before any model call. Insertion-first prompts only lose their execution.
        self.insertions.cancel_session(sid)
        rows = await asyncio.to_thread(persistence.admissions, self.transport.db, sid, pending_only=False)
        settled = set()
        for row in reversed(rows):
            if row['principal_id'] == PRINCIPAL:
                with suppress(AuthorityRefusal):  # a row already settled by a concurrent cancel
                    receipt = await self.native.cancel({'sessionId': sid, 'admissionId': row['admission_id']})
                    if receipt['status'] == 'terminal':
                        settled.add(row['admission_id'])
        # A queued prompt the native cancel just settled will never start a turn, so its hook
        # can never fire: drop it instead of leaving its key permanently busy.
        self.insertions.drop_settled(sid, settled)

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
            # Standard kinds only: the session scope is ACP's ``allow_always`` hint with the
            # scope and the 24 h ceiling named in the label (ACP has no session-scoped kind).
            # A permanent ``always`` is never projected.
            spec = (('once', 'Allow once', 'allow_once'),
                    ('session', session_always.option_name(), 'allow_always'),
                    ('deny', 'Reject', 'reject_once'))
            options = [{'optionId': choice, 'name': name, 'kind': disposition}
                       for choice, name, disposition in spec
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
        with suppress(AuthorityRefusal, RpcError):  # An interrupted or expired request has no live waiter.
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
        # The prompt's own reply path publishes ``user_message`` before the turn's later
        # events: without this barrier a fast model's delta/complete can take the transport
        # lock first and arrive ahead of the message they belong to.
        insertion = self.insertions.get(aid)
        if insertion is not None and kind == 'message.complete':
            # A turn that ended without the hook's receipt (native refusal, veto, lost claim,
            # turn-lease timeout) fails its prompt *before* the barrier: the failing waiter is
            # what lets ``prompt()`` answer its own error, and that reply is what releases the
            # barrier below. Waiting first would leave both sides waiting on each other.
            self.insertions.fail_admission(
                aid, -32800 if frame.get('durableOutcome') in ('cancelled', 'interrupted') else -32603)
        if insertion is not None and not insertion.echo.done():
            await asyncio.shield(insertion.echo)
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
            outcome = frame.get('durableOutcome')
            await self.retire_controls(sid)
            inserted = await asyncio.to_thread(persistence.admission_inserted, self.transport.db, sid, aid)
            if not inserted:
                # Nothing was accepted for this prompt, so there is no agent answer to publish:
                # the withheld placeholder text must not surface as a completed turn. The stop
                # reason follows the locked schema: the client's own cancellation is
                # ``cancelled`` (a ``MUST``), every other pre-insertion failure is ``error``
                # with the JSON-RPC error that ``session/prompt`` answered.
                self.running.pop(sid, None)
                failure = (insertion.failure if insertion is not None
                           else self.insertions.terminal_failure(aid))
                await self.state(sid, 'idle', **not_inserted_stop(outcome, insertion, failure))
            else:
                await self.update(sid, 'agent_message', messageId=assistant_id(aid), content=text_blocks(body.get('text')))
                self.running.pop(sid, None)
                reason = {'completed': 'end_turn', 'cancelled': 'cancelled', 'interrupted': 'cancelled'}
                await self.state(sid, 'idle', stopReason=reason.get(outcome, 'error'))
            # The turn is over: this admission can never reach the hook again.
            if insertion is not None:
                self.insertions.retire(insertion)


def bind_prompt_key(st, sid, key, text):
    """Resolve the native request id for *key*, and any already-inserted result.

    The authoritative "already inserted" index is the dialect's own metadata on the durable
    user row, searched across the session's whole lineage (archived and rotated rows
    included): a key that inserted before a retry, a compression or a rotation answers its
    original ``messageId`` and never executes twice. A key whose attempt never inserted
    stays usable under a fresh native request id (its tombstone is never retried); a key
    reused with different text is refused.
    """
    inserted = persistence.inserted_prompt_row(st, sid, key)
    if inserted is not None:
        metadata = inserted.display_metadata or {}
        if metadata.get(persistence.FINGERPRINT) != fingerprint(text):
            raise invalid('idempotency_conflict', field='idempotencyKey')
        return key, inserted.platform_message_id
    row = persistence.find_admission(st, principal_id=PRINCIPAL, session_id=sid, request_id=key)
    if row is None:
        return key, None
    payload = row.get('payload')
    stored = payload.get('text') if isinstance(payload, dict) else None
    if isinstance(stored, str) and stored != text:
        raise invalid('idempotency_conflict', field='idempotencyKey')
    # The key exists but no row proves an insertion. A live prompt for it never reaches here
    # (it short-circuits on its own waiter), so this attempt is spent: a retry that reused
    # its request id would only collide with the refused turn's terminal admission.
    return f'{key}#{uuid.uuid4().hex}', None


async def standard_dispatch(ws, native, transport, sockets, prompts, editor_context, insertions):
    preview = transport.standard = Preview(native, transport, prompts, editor_context, insertions)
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
        reply, owners = None, ()
        try:
            reply = await receive(text, preview.dispatch)
        finally:
            # Whatever this task answered, its turn's later events may only start once the
            # reply frame is written: ``user_message`` and the JSON-RPC receipt both precede
            # the first delta. Releasing before the write is what let a fast model overtake.
            owners = _REPLY_OWNERS.get() or ()
            _REPLY_OWNERS.set(None)
        updates = _AFTER_REPLY.get() or ()
        _AFTER_REPLY.set(None)
        try:
            if reply is not None:
                await transport.send(reply)
            # A command's own lifecycle follows its reply in this same task, so no other
            # writer can interleave before it.
            for sid, kind, fields in updates:
                await preview.update(sid, kind, **fields)
        finally:
            for owner in owners:
                insertions.publish(owner)

    try:
        async for message in ws:
            if message.type is WSMsgType.TEXT:
                task = asyncio.create_task(send_reply(message.data))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
    finally:
        # Mark this socket's prompts before its tasks are cancelled. A prompt whose waiter is
        # cancelled first closes itself, and then the hook can no longer find the admission it
        # has to block: the queued turn would run as an unstamped native message and a retry
        # with the same key would execute it a second time.
        for sid in tuple(native.subscriptions):
            insertions.cancel_session(sid, owner=transport)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # No reply frame can be written on this socket any more: release every barrier this
        # socket still holds so no event waits on it, and keep the unstarted turns' entries
        # for the hook that will block them.
        insertions.release_owned(transport)
        try:
            await native.disconnect()
        finally:
            sockets.discard(ws)
    return ws
