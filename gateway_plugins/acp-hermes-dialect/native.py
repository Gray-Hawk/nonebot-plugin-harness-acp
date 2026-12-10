"""Bind private dialect conversations to the gateway's native API lane."""
import asyncio
import uuid
from pathlib import PurePosixPath, PureWindowsPath

from gateway.platforms.api_server_fire_startup import runner_is_draining
from gateway.session_api import bind_api_steps, declared_api_session, restore_api_session, run_steps_off_loop
from gateway.session_authorities import require_active_authority, require_serving
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.session_local import commit_local_session
from gateway.session_runtime_workers import track_mutation, tracked_write
from persistence.core.errors import AuthorityRefusal

from . import store as persistence
from . import session_always
from . import turn_context
from .events import PRINCIPAL, event_payload
from .rpc import invalid
from .system_prompt import SESSION_ID, SystemPrompts, parse_append

CONTINUATION_TEXT = '[System: Continue the preceding turn. This is a machine-triggered continuation, not a new user message.]'


class NativeConnection:
    def __init__(self, runner, transport, *, prompts=None, editor=False):
        self.runner = runner
        self.transport = transport
        self.prompts = prompts
        self.editor = editor
        self.preview_capabilities = None
        self.authority = None
        self.actor = None
        self.subscriptions = {}

    def connect(self):
        if self.authority is None:
            authority = require_active_authority(self.runner)
            require_serving(authority)
            capabilities = {'session:read', 'session:submit', 'session:control', 'session:approve', 'session:respond'}
            if self.editor:
                capabilities.add('session:create')
            actor = SessionActor(PRINCIPAL, authority.profile_id, frozenset(capabilities), uuid.uuid4().hex)
            self.transport.db = persistence.store(authority)
            authority.events[actor.transport_id] = self.transport
            self.authority, self.actor = authority, actor
        require_serving(self.authority)
        return self.authority, self.actor

    async def new_editor(self, params):
        from gateway.session_local import stage_local_session
        from gateway.session_local_recovery import restore_local_session

        self.require_admission_open()
        authority, actor = self.connect()
        options = self.setup(params, resume=False)
        if set(options) - {'systemPrompt'}:
            raise invalid('unsupported_session_options')
        text = parse_append(options.get('systemPrompt'), preview=True)
        combined = self.require_prompts().compose(authority, text, editor=True) if text is not None else None
        launch = {'request_id': uuid.uuid4().hex, 'source': 'acp', 'cwd': params['cwd'],
                  'editor': {'mcp_servers': params.get('mcpServers') or [], 'edit_approval_policy': 'ask'}}
        receipt = await asyncio.to_thread(stage_local_session, authority, actor, launch)
        await tracked_write(authority, lambda: commit_local_session(
            persistence.store(authority), epoch=authority.epoch, receipt=receipt))
        ref = restore_local_session(authority, receipt['session_id'])
        if text is not None:
            await self.install_append(authority, ref, text, combined=combined)
        await self.attach(authority, actor, ref)
        session_always.track_session(ref.session_id)
        return {'sessionId': ref.session_id}

    def require_admission_open(self, _conn=None):
        if runner_is_draining(self.runner):
            raise AuthorityRefusal('runtime_draining')

    async def new(self, params):
        params = self.setup(params, resume=False)
        if set(params) - {'systemPrompt'} or isinstance(params.get('systemPrompt'), str):
            raise invalid('unsupported_session_options')
        value = params.get('systemPrompt')
        self.require_admission_open()
        authority, actor = self.connect()
        sid = 'acpd-' + uuid.uuid4().hex
        text = parse_append(value, preview=self.preview_capabilities is not None)
        combined = (await asyncio.to_thread(self.require_prompts().compose, authority, text)
                    if text is not None else None)
        ref = await run_steps_off_loop(authority, bind_api_steps(authority, sid, declared_key=sid))
        if text is not None:
            await self.install_append(authority, ref, text, combined=combined)
        await self.attach(authority, actor, ref)
        session_always.track_session(sid)
        return {'sessionId': sid}

    def setup(self, params, *, resume):
        if self.preview_capabilities is None:
            return params
        cwd = params.get('cwd')
        if (not isinstance(cwd, str) or '\0' in cwd
                or not (PurePosixPath(cwd).is_absolute() or PureWindowsPath(cwd).is_absolute())):
            raise invalid('absolute_cwd_required', field='cwd')
        require_unicode(cwd, 'cwd')
        remaining = dict(params)
        remaining.pop('cwd')
        for option in ('mcpServers', 'additionalDirectories'):
            value = remaining.pop(option, None)
            if self.editor and option == 'mcpServers':
                if value is not None and (not isinstance(value, list) or any(
                        not isinstance(server, dict) or server.get('type', 'stdio') not in ('stdio', 'http') for server in value)):
                    raise invalid('unsupported_mcp_servers', field=option)
            elif value not in (None, []):
                raise invalid('unsupported_session_options', field=option)
        if resume and remaining.get('replayFrom') is None:
            remaining.pop('replayFrom', None)
        meta = remaining.pop('_meta', None)
        if meta is not None and not isinstance(meta, dict):
            raise invalid('invalid_session_metadata', field='_meta')
        if isinstance(remaining.get('systemPrompt'), dict) and not self.preview_capabilities['systemPrompt']:
            raise AuthorityRefusal('system_prompt_unavailable', field='systemPrompt')
        return remaining

    def require_prompts(self):
        if self.prompts is None:
            raise AuthorityRefusal('system_prompt_unavailable', field='systemPrompt')
        self.prompts.require_available()
        return self.prompts

    async def install_append(self, authority, ref, text, *, combined=None):
        prompts = self.require_prompts()

        async def install():
            live = authority.sessions.get(ref.session_id)
            if live is None:
                raise AuthorityRefusal('not_found')
            async with live.mutation_lock:
                if authority.sessions.get(ref.session_id) is not live:
                    raise AuthorityRefusal('not_found')

                def write():
                    require_serving(authority)
                    self.require_admission_open()
                    prompts.install(authority, ref, text, combined)

                await tracked_write(authority, write, ordered=True)

        # Keep the session lock until the write finishes even when the socket disappears.
        await asyncio.shield(track_mutation(authority, install()))

    async def attach(self, authority, actor, ref):
        snapshot = await authority.attach(actor, ref, history=False)
        self.subscriptions[ref.session_id] = snapshot.subscription_id
        return snapshot

    async def resume_editor(self, params):
        from gateway.session_local_mcp import resume_editor_mcp
        from gateway.session_local_recovery import restore_local_session
        from gateway.session_mutations import mutate_session

        options = self.setup(params, resume=True)
        sid = options.get('sessionId')
        if not isinstance(sid, str) or set(options) - {'sessionId', 'systemPrompt'}:
            raise invalid('unsupported_resume_options')
        text = parse_append(options.get('systemPrompt'), preview=True)
        authority, actor = self.connect()
        st = persistence.store(authority)
        if await asyncio.to_thread(persistence.session_row, st, sid) is None:
            raise AuthorityRefusal('not_found')
        binding = await asyncio.to_thread(st.bindings.receipt, sid)
        if binding.principal_id != actor.subject or binding.policy.get('source') != 'acp':
            raise AuthorityRefusal('not_found')
        ref = restore_local_session(authority, sid)
        authority.authorize(actor, ref, 'session:control')
        servers = params.get('mcpServers') or []
        if servers or binding.policy.get('editor_mcp_json'):
            payload = {'mcp_servers': servers}
            try:
                if not servers:
                    raise AuthorityRefusal('acp_mcp_policy_conflict')  # v2 replaces the selection, including removal.
                await asyncio.to_thread(resume_editor_mcp, authority, ref, payload)
            except AuthorityRefusal as exc:
                if exc.reason != 'acp_mcp_policy_conflict':
                    raise
                row = await asyncio.to_thread(persistence.session_row, st, sid)
                await mutate_session(authority, actor, ref, {
                    'session_id': sid, 'request_id': uuid.uuid4().hex, 'operation': 'editor_mcp',
                    'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation'],
                    'payload': payload,
                })
        if text is not None:
            combined = self.require_prompts().compose(authority, text, editor=True)
            await self.install_append(authority, ref, text, combined=combined)
        else:
            await asyncio.to_thread(self.check_saved_append, authority, ref)
        snapshot = await self.attach(authority, actor, ref)
        session_always.track_session(sid)
        return snapshot

    async def resume(self, params):
        params = self.setup(params, resume=True)
        if ('sessionId' not in params or set(params) - {'sessionId', 'systemPrompt'}
                or isinstance(params.get('systemPrompt'), str)):
            raise invalid('unsupported_resume_options')
        text = parse_append(params.get('systemPrompt'), preview=self.preview_capabilities is not None)
        authority, actor = self.connect()
        sid = params['sessionId']
        st = persistence.store(authority)
        if (not isinstance(sid, str) or SESSION_ID.fullmatch(sid) is None
                or await asyncio.to_thread(declared_api_session, st, sid) != sid):
            raise AuthorityRefusal('not_found')
        ref = restore_api_session(authority, sid)
        if text is not None:
            await self.install_append(authority, ref, text)
        else:
            await asyncio.to_thread(self.check_saved_append, authority, ref)
        snapshot = await self.attach(authority, actor, ref)
        session_always.track_session(sid)
        handle = snapshot.handle
        owned = []
        for item in snapshot.pending:
            row = await asyncio.to_thread(persistence.admission, st, item.admission_id)
            if row is not None and row['principal_id'] == PRINCIPAL:
                owned.append(item)
        result = {'sessionId': sid, 'executionState': handle.execution_state,
                'authorityEpoch': handle.authority_epoch, 'executionGeneration': handle.execution_generation,
                'replayEpoch': snapshot.replay_epoch, 'lastSequence': snapshot.last_sequence,
                'eventsReplayed': False, 'pending': [
                    {'requestId': item.input_id, **receipt_fields(item)} for item in owned
                ], 'pendingControls': [
                    {'sessionId': sid, 'admissionId': item.admission_id, 'requestId': item.input_id,
                     'authorityEpoch': item.authority_epoch, 'executionGeneration': item.execution_generation,
                     'payload': event_payload(control['kind'] + '.request', control)}
                    for control in snapshot.prompts for item in owned
                    if control['kind'] in ('approval', 'clarify') and item.status == 'started'
                    and control['execution_generation'] == item.execution_generation
                ]}
        return ({'_meta': {'nousresearch.com/liveSnapshot': result}}
                if self.preview_capabilities is not None else result)

    async def prompt(self, params):
        context = None
        if self.preview_capabilities is not None:
            # PromptRequest framing, but no standard insertion or idempotencyKey:
            # the negotiated requestId identifies a native admission instead.
            if set(params) != {'sessionId', 'prompt', '_meta'}:
                raise invalid('prompt_params_required')
            meta = params['_meta']
            if not isinstance(meta, dict) or not isinstance(turn := meta.get('nousresearch.com/turn'), dict):
                raise invalid('invalid_prompt_metadata', field='_meta.nousresearch.com/turn')
            if 'hermes_context' in turn and not self.preview_capabilities.get('hermesContext'):
                raise invalid('turn_context_unavailable', field='_meta.nousresearch.com/turn.hermes_context')
            params = {**params, '_meta': turn}
        if set(params) == {'sessionId', 'prompt', '_meta'}:
            meta = params['_meta']
            if not isinstance(meta, dict) or not {'requestId'} <= meta.keys() <= {'requestId', 'hermes_context'}:
                raise invalid('invalid_prompt_metadata', field='_meta')
            key = meta['requestId']
            if 'hermes_context' in meta:
                context = turn_context.parse(meta['hermes_context'])
                if not turn_context.available():
                    raise invalid('turn_context_unavailable', field='_meta.hermes_context')
            elif (self.preview_capabilities is None or self.preview_capabilities.get('hermesContext')) and turn_context.available():
                context = {}
        elif set(params) == {'sessionId', 'requestId', 'prompt'}:
            key = params['requestId']
        else:
            raise invalid('prompt_params_required')
        sid, blocks = params['sessionId'], params['prompt']
        self.require_submission(sid, key)
        if (not isinstance(blocks, list) or not 1 <= len(blocks) <= 11 or not isinstance(blocks[0], dict)
                or set(blocks[0]) != {'type', 'text'} or blocks[0]['type'] != 'text'):
            raise invalid('unsupported_prompt_content', field='prompt')
        if len(blocks) > 1 and not (self.preview_capabilities or {}).get('imagePrompt'):
            raise invalid('unsupported_prompt_content', field='prompt')
        text = blocks[0]['text']
        if not isinstance(text, str) or not text.strip() or len(text) > 65_536:
            raise invalid('invalid_text', field='prompt[0].text')
        require_unicode(text, 'prompt[0].text')
        if text.lstrip().startswith('/'):
            raise invalid('slash_not_supported', field='prompt[0].text')
        if len(blocks) > 1:
            from .image_prompt import stage_images
            with stage_images(blocks[1:]) as attachments:
                return await self.submit(sid, key, text, context, attachments=attachments)
        return await self.submit(sid, key, text, context)

    async def continue_turn(self, params):
        if not self.preview_capabilities.get('continuation') or not turn_context.continuation_available():
            raise AuthorityRefusal('continuation_unavailable')
        meta = params.get('_meta')
        if (params.keys() != {'sessionId', '_meta'} or not isinstance(meta, dict)
                or meta.keys() != {'nousresearch.com/turn'}
                or not isinstance(turn := meta['nousresearch.com/turn'], dict)
                or turn.keys() != {'requestId', 'previousAdmissionId', 'previousExecutionGeneration', 'hermes_context'}):
            raise invalid('continuation_params_required')
        sid, key = params['sessionId'], turn['requestId']
        self.require_submission(sid, key)
        aid, generation = turn['previousAdmissionId'], turn['previousExecutionGeneration']
        if not isinstance(aid, str) or not aid.strip() or len(aid) > 256:
            raise invalid('invalid_admission_id', field='previousAdmissionId')
        require_unicode(aid, 'previousAdmissionId')
        if type(generation) is not int or not 0 < generation <= 2**63 - 1:
            raise invalid('invalid_generation', field='previousExecutionGeneration')
        context = turn_context.parse(turn['hermes_context'])
        if 'notices' not in context:
            raise invalid('continuation_notice_required', field='hermes_context.notices')
        # Trusted adapter data, not a field accepted by either wire context parser.
        context['continuation_v1'] = {'admission_id': aid, 'generation': generation}
        return await self.submit(sid, key, CONTINUATION_TEXT, context)

    def require_submission(self, sid, key):
        if not isinstance(sid, str) or sid not in self.subscriptions:
            raise AuthorityRefusal('not_attached', field='sessionId')
        if not isinstance(key, str) or not key.strip() or len(key) > 256:
            raise invalid('invalid_request_id', field='requestId')
        require_unicode(key, 'requestId')

    async def submit(self, sid, key, text, context, *, attachments=None, stage_editor=None):
        self.require_admission_open()
        authority, actor = self.connect()
        ref = SessionRef(authority.profile_id, sid)
        # The insertion receipt is durable inside this process. A session that executes in a
        # managed worker would produce it in another process, so refuse it before any commit
        # instead of answering an insertion this side cannot witness.
        from gateway.session_managed_worker import managed_policy
        try:
            managed = managed_policy(authority, ref)
        except AuthorityRefusal as exc:
            # The native policy check refuses a non-CLI local session with its own reason.
            # The dialect's contract is one reason for "this backend cannot witness the
            # insertion", so map it at the same pre-commit boundary.
            if exc.reason == 'unsupported_managed_policy':
                raise AuthorityRefusal('unsupported_execution_backend') from None
            raise
        if managed is not None:
            raise AuthorityRefusal('unsupported_execution_backend')
        # Model-config reads can flush usage and must not nest inside the admission transaction.
        requires_append = await asyncio.to_thread(self.check_saved_append, authority, ref)
        parent = context.get('continuation_v1') if context is not None else None
        self.require_admission_open()
        if requires_append:
            self.require_prompts()
        if parent is not None:
            # 1.0 has no in-transaction caller hook; the parent's durable state is read here,
            # under the route lock the admission itself takes. A continuation needs the
            # admitted-turn seam, which 1.0 does not have, so this path is unreachable there.
            await asyncio.to_thread(require_latest_completion, persistence.store(authority), sid, actor.subject, parent)

        payload = {'text': text}
        if attachments:
            payload['attachments'] = attachments
        receipt = await authority.submit(actor, Submission(key, ref, payload, 'queue'))
        if stage_editor is not None:
            stage_editor(authority, ref, receipt.admission_id)
        return {'sessionId': sid, 'requestId': key, **receipt_fields(receipt),
                'metadata': {'receiptKind': 'nativeAdmission', 'standardInsertionReceipt': False}}

    def check_saved_append(self, authority, ref):
        if SystemPrompts.saved(persistence.store(authority), ref.session_id)['client'] is not None:
            self.require_prompts()
            return True
        return False

    async def close(self, params):
        if set(params) != {'sessionId'} or not isinstance(params.get('sessionId'), str):
            raise invalid('session_id_required', field='sessionId')
        sid = params['sessionId']
        if sid not in self.subscriptions:
            raise AuthorityRefusal('not_attached', field='sessionId')
        authority, actor = self.connect()
        await authority.detach(actor, self.subscriptions.pop(sid))
        # An explicit close is the session's end: its session-scoped approvals die with it.
        session_always.revoke_session(sid)
        if self.preview_capabilities is not None:
            return {'_meta': {'nousresearch.com/detached': True}}
        return {'sessionId': sid, 'detached': True}

    async def owned_admission(self, params):
        if set(params) != {'sessionId', 'admissionId'}:
            raise invalid('session_and_admission_required')
        sid, aid = params['sessionId'], params['admissionId']
        if not isinstance(sid, str) or sid not in self.subscriptions:
            raise AuthorityRefusal('not_attached', field='sessionId')
        if not isinstance(aid, str) or not aid or len(aid) > 256:
            raise invalid('invalid_admission_id', field='admissionId')
        require_unicode(aid, 'admissionId')
        authority, actor = self.connect()
        row = await asyncio.to_thread(persistence.admission, persistence.store(authority), aid)
        if row is None or row['target_session_id'] != sid or row['principal_id'] != PRINCIPAL:
            raise AuthorityRefusal('not_found')
        return authority, actor, SessionRef(authority.profile_id, sid), row

    async def receipt(self, params):
        authority, actor, ref, row = await self.owned_admission(params)
        receipt = await authority.receipt(actor, ref, row['admission_id'])
        return {'sessionId': ref.session_id, 'requestId': row['request_id'], **receipt_fields(receipt)}

    async def cancel(self, params):
        authority, actor, ref, row = await self.owned_admission(params)
        aid = row['admission_id']
        receipt = await authority.receipt(actor, ref, aid)
        action = 'none'
        if receipt.status == 'queued':
            try:
                receipt = await authority.cancel_queued(actor, ref, aid)
                if receipt.outcome == 'cancelled':
                    action = 'cancelQueued'
            except AuthorityRefusal as exc:
                if exc.reason != 'stale_generation':
                    raise
                receipt = await authority.receipt(actor, ref, aid)
        if receipt.status == 'unknown':
            raise AuthorityRefusal('unknown_execution')
        if receipt.status == 'started':
            await authority.interrupt(actor, ref, receipt.execution_generation)
            action = 'interruptRequested'
        return {'sessionId': ref.session_id, 'requestId': row['request_id'], 'action': action,
                **receipt_fields(receipt)}

    async def respond(self, params, *, kind):
        field = 'choice' if kind == 'approval' else 'answer'
        if set(params) != {'sessionId', 'admissionId', 'executionGeneration', 'promptId', field}:
            raise invalid('invalid_control_params')
        value = params[field]
        if kind == 'approval' and value not in ('once', 'session', 'deny'):
            raise invalid('unsupported_approval_choice', field='choice')
        if kind == 'clarify' and (not isinstance(value, str) or len(value) > 16_384):
            raise invalid('invalid_clarify_answer', field='answer')
        if kind == 'clarify':
            require_unicode(value, 'answer')
        authority, actor, ref, row = await self.owned_admission({key: params[key] for key in ('sessionId', 'admissionId')})
        generation = params['executionGeneration']
        expected = await authority.receipt(actor, ref, row['admission_id'])
        if type(generation) is not int or expected.status != 'started' or expected.execution_generation != generation:
            raise AuthorityRefusal('stale_generation')
        return await authority.respond(actor, ref, generation, params['promptId'], {field: value}, kind=kind)

    async def disconnect(self):
        if self.authority is not None and self.actor is not None:
            try:
                for subscription in self.subscriptions.values():
                    try:
                        await self.authority.detach(self.actor, subscription)
                    except AuthorityRefusal as exc:
                        if exc.reason != 'not_found':
                            raise
            finally:
                self.authority.events.pop(self.actor.transport_id, None)
                self.subscriptions.clear()


def require_latest_completion(store, sid, principal, parent):
    """The newest admission of the session must be this continuation's completed parent.

    Reads the same durable state the store's insert would have checked: a newer admission of
    any status or principal spends the parent; an exact replay of the parent itself does not.
    """
    row = persistence.admission(store, parent['admission_id'])
    if row is None or row['target_session_id'] != sid or row['principal_id'] != principal:
        raise AuthorityRefusal('stale_continuation_parent', field='previousAdmissionId')
    session = persistence.session_row(store, sid)
    generation = session['runtime_generation'] if session is not None else None
    if (row['status'] != 'terminal' or row['outcome'] != 'completed'
            or row['generation'] != parent['generation'] or parent['generation'] != generation):
        raise AuthorityRefusal('stale_continuation_parent', field='previousAdmissionId')
    newer = [item for item in persistence.admissions(store, sid, pending_only=False) if item['seq'] > row['seq']]
    if newer:
        raise AuthorityRefusal('stale_continuation_parent', field='previousAdmissionId')


def receipt_fields(receipt):
    return {'admissionId': receipt.admission_id, 'sequence': receipt.sequence, 'status': receipt.status,
            'outcome': receipt.outcome, 'authorityEpoch': receipt.authority_epoch,
            'executionGeneration': receipt.execution_generation}


def require_unicode(value, field):
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        raise invalid('invalid_unicode', field=field) from None
