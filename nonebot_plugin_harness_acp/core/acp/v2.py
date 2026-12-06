"""ACP v2 Preview client over the WebSocket profile."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
import hashlib
import json
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import aiohttp

from .content import prompt_blocks
from .contract import CLIENT_INFO, PermissionCallback, UpdateCallback, permission_result, report_update, validate_key
from .rpc import ACPDisconnected, ACPError, ACPRequestError, RPC
from .session import Session, require_absolute


@dataclass
class _Fingerprint:
    digest: bytes
    pending: int = 0
    retained: bool = False  # A receipt or an attempt whose insertion outcome is unknown.


_PromptFingerprints = dict[tuple[str, str], _Fingerprint]


@dataclass
class _ResumeScope:
    # Shared by a lost attachment and the explicitly pending resumes it hands off.
    pending: int = 0


@dataclass
class _Attachment(Session):
    # A first resume receives live synchronization before the Agent activates it.
    active: bool = False
    resumes: _ResumeScope = field(default_factory=_ResumeScope)
    generation: int = 0  # Advances on successful resume, without losing live entities.
    compactions: dict = field(default_factory=dict, repr=False)
    replay_compactions: dict | None = field(default=None, repr=False)
    replay_done: bool = False
    replay_invalid: bool = False


def _compaction_update(items, event):
    kind = event['sessionUpdate']
    cid = event.get('compactionId')
    if not isinstance(cid, str) or not 0 < len(cid) <= 256:
        return
    if cid not in items and len(items) >= 128:
        return
    status, text = items.get(cid, ('in_progress', ''))
    if kind == 'compaction_update':
        if 'status' in event:
            status = event['status'] if event['status'] is not None else 'in_progress'
            if not isinstance(status, str):
                return
        if 'summary' in event:
            summary = event['summary']
            if summary is not None and (not isinstance(summary, list) or len(summary) > 128):
                return
            blocks = summary or []
        else:
            blocks = None
    else:
        blocks = [event.get('content')]
    if blocks is not None:
        if any(not isinstance(block, dict) or not isinstance(block.get('type'), str)
               or (block['type'] == 'text' and not isinstance(block.get('text'), str)) for block in blocks):
            # Never promote a valid prefix after losing part of the summary.
            items[cid] = (status, None)
            return
        incoming = ''.join(block['text'] for block in blocks if block['type'] == 'text')
        text = incoming if kind == 'compaction_update' else ((text + incoming) if text is not None else None)
    if text is not None:
        try:
            if len(text.encode()) > 65536:
                text = None
        except UnicodeEncodeError:
            text = None
    items[cid] = (status, text)


class _WebSocket:
    def __init__(self, http: aiohttp.ClientSession, ws: aiohttp.ClientWebSocketResponse,
                 message_type: type[aiohttp.WSMsgType]) -> None:
        self.http = http
        self.ws = ws
        self.message_type = message_type

    async def receive(self) -> str | None:
        async for message in self.ws:
            if message.type is self.message_type.TEXT:
                return message.data
            if message.type is self.message_type.ERROR:
                break
        return None

    async def send(self, text: str) -> None:
        await self.ws.send_str(text)

    async def close(self) -> None:
        try:
            await self.ws.close()
        finally:
            await self.http.close()


class V2Client:
    def __init__(self, rpc: RPC, on_update: UpdateCallback | None,
                 on_permission: PermissionCallback | None, *,
                 _prompt_fingerprints: _PromptFingerprints | None = None,
                 _foreground_permissions_only: bool = False,
                 _permission_gate: Callable[[str], bool] | None = None,
                 _capture_permission: Callable[[str], PermissionCallback | None] | None = None,
                 _on_attachment_retired: Callable[[str], None] | None = None,
                 elicitation_form: bool = False, mcp_server: dict | None = None) -> None:
        self._rpc = rpc
        self.on_update = on_update
        self.on_permission = on_permission
        self.capabilities: dict = {}
        self.sessions: dict[str, _Attachment] = {}
        self._owns_prompt_fingerprints = _prompt_fingerprints is None
        self._prompt_fingerprints = {} if _prompt_fingerprints is None else _prompt_fingerprints
        self._foreground_permissions_only = _foreground_permissions_only
        self._permission_gate = _permission_gate
        self._capture_permission = _capture_permission
        self._on_attachment_retired = _on_attachment_retired
        self._mcp_server = mcp_server
        rpc.on_notification = self._on_notification
        rpc.on_permission = self._on_permission
        if elicitation_form:
            rpc.on_elicitation = self._on_elicitation
        rpc.on_disconnect = self._on_disconnect

    @classmethod
    async def connect(cls, url: str, *, timeout: float = 30, bearer: str = '',
                      on_update: UpdateCallback | None = None,
                      on_permission: PermissionCallback | None = None,
                      _prompt_fingerprints: _PromptFingerprints | None = None,
                      _foreground_permissions_only: bool = False,
                      _permission_gate: Callable[[str], bool] | None = None,
                      _capture_permission: Callable[[str], PermissionCallback | None] | None = None,
                      _on_attachment_retired: Callable[[str], None] | None = None,
                      elicitation_form: bool = False, mcp_server: dict | None = None) -> V2Client:
        try:
            parsed = urlsplit(url)
            if (parsed.scheme not in ('ws', 'wss') or not parsed.hostname or parsed.path != '/acp'
                    or parsed.username is not None or parsed.query or parsed.fragment):
                raise ValueError
        except ValueError:
            raise ACPError('ACP endpoint must be ws(s)://host[:port]/acp') from None
        try:
            import aiohttp
        except ModuleNotFoundError as exc:
            if exc.name != 'aiohttp':
                raise
            raise ACPError('ACP v2 WebSocket requires aiohttp, a core runtime dependency') from None

        async def reject_redirect(_http, _context, redirect) -> None:
            redirect.response.close()
            raise ACPDisconnected('ACP WebSocket endpoint redirected')

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(reject_redirect)
        http = aiohttp.ClientSession(trust_env=False, trace_configs=[trace])
        try:
            ws = await asyncio.wait_for(http.ws_connect(
                url, headers={'Authorization': f'Bearer {bearer}'} if bearer else None,
                heartbeat=30,
            ), timeout)
        except BaseException as exc:
            await http.close()
            if isinstance(exc, (aiohttp.ClientError, OSError, asyncio.TimeoutError)):
                raise ACPDisconnected('ACP WebSocket handshake failed') from None
            raise
        client = cls(RPC(_WebSocket(http, ws, aiohttp.WSMsgType), timeout), on_update, on_permission,
                     _prompt_fingerprints=_prompt_fingerprints,
                     _foreground_permissions_only=_foreground_permissions_only,
                     _permission_gate=_permission_gate,
                     _capture_permission=_capture_permission,
                     _on_attachment_retired=_on_attachment_retired, elicitation_form=elicitation_form,
                     mcp_server=mcp_server)
        try:
            result = await client._rpc.call('initialize', {
                'protocolVersion': 2, 'capabilities': {'elicitation': {'form': {}}} if elicitation_form else {},
                'info': dict(CLIENT_INFO),
            })
            version = result.get('protocolVersion') if isinstance(result, dict) else None
            if type(version) is not int or version != 2:
                raise ACPError('Invalid or unsupported ACP protocol version')
            capabilities = result.get('capabilities', {})
            if not isinstance(capabilities, dict):
                raise ACPError('Invalid ACP capabilities')
            client.capabilities = capabilities
            return client
        except BaseException:
            await client.close()
            raise

    @property
    def supports_resume(self) -> bool:
        return isinstance(self.capabilities.get('session'), dict)

    def _require_sessions(self) -> None:
        if not self.supports_resume:
            raise ACPError('Agent does not advertise ACP sessions')

    @property
    def supports_close(self) -> bool:
        # Preview v2 advertises close with the baseline session methods.
        return self.supports_resume

    @property
    def supports_system_prompt(self) -> bool:
        session = self.capabilities.get('session')
        return isinstance(session, dict) and isinstance(session.get('systemPrompt'), dict)

    @property
    def supports_images(self) -> bool:
        session = self.capabilities.get('session')
        prompt = session.get('prompt') if isinstance(session, dict) else None
        return isinstance(prompt, dict) and isinstance(prompt.get('image'), dict)

    @property
    def disconnected(self) -> bool:
        return self._rpc.disconnected.is_set()

    async def wait_disconnected(self) -> None:
        await self._rpc.disconnected.wait()

    def _setup_params(self, cwd: str, system_prompt: str | Sequence[dict], mcp_bearer: str | None = None) -> dict:
        require_absolute(cwd)
        params: dict = {'cwd': cwd}
        if mcp_bearer is not None and self._mcp_server is not None:
            session = self.capabilities.get('session', {})
            mcp = session.get('mcp') if isinstance(session, dict) else None
            if not isinstance(mcp, dict) or not isinstance(mcp.get('http'), dict):
                raise ACPError('Configured NB tools require advertised ACP session.mcp.http')
            params['mcpServers'] = [{**self._mcp_server, 'headers': [
                {'name': 'Authorization', 'value': f'Bearer {mcp_bearer}'},
            ]}]
        if system_prompt:
            if not self.supports_system_prompt:
                raise ACPError('Agent does not advertise ACP systemPrompt')
            blocks = [{'type': 'text', 'text': system_prompt}] if isinstance(system_prompt, str) else system_prompt
            params['systemPrompt'] = {'mode': 'append', 'content': prompt_blocks(blocks, {'text'})}
        return params

    def _on_disconnect(self) -> None:
        for sid, session in self.sessions.items():
            session.state = 'unknown'
            if self._on_attachment_retired is not None:
                self._on_attachment_retired(sid)

    def _on_permission(self, params: dict) -> Awaitable[dict]:
        session_id = params.get('sessionId')
        if (not isinstance(session_id, str) or (session := self.sessions.get(session_id)) is None
                or not session.active):
            return permission_result(None, '', params)
        subject = params.get('subject')
        # Capture optional host ownership in reader order. Validation still
        # happens before invoking the captured callback.
        callback = (self._capture_permission(session_id) if self._capture_permission is not None
                    else self.on_permission)
        # Check the caller's foreground filter before the reader advances to
        # later frames; the asynchronous approval can run in a different interval.
        if self._permission_gate is not None and not self._permission_gate(session_id):
            callback = None
        if self._foreground_permissions_only and isinstance(subject, dict):
            kind = subject.get('type')
            refs = subject if kind == 'command' else subject.get('toolCall') if kind == 'tool_call' else None
            if isinstance(refs, dict) and any(
                refs.get(field) == entity_id for field, entity_id in session.background_permission_ids
            ):
                # Snapshot this decision in reader order as well: NB has only
                # a foreground approval callback, not a background approval UI.
                callback = None
        if isinstance(subject, dict) and subject.get('type') == 'tool_call':
            tool = subject.get('toolCall')
            if isinstance(tool, dict) and isinstance(tool.get('toolCallId'), str):
                # Apply the patch and take a snapshot on receipt, not when
                # the async approval callback gets scheduled. Later frames
                # must not change the command that this request asks to approve.
                preview = session.patch_tool_preview(tool)
                params = {**params, 'subject': {**subject, 'toolCall': {**preview, **tool}}}
        return permission_result(callback, session_id, params)

    def _on_elicitation(self, params: dict) -> Awaitable[dict]:
        sid = params.get('sessionId')
        session = self.sessions.get(sid) if isinstance(sid, str) else None
        tool_id = params.get('toolCallId')
        callback = None
        # The admin UI answers only current foreground session forms.
        if (session is not None and session.active and 'requestId' not in params
                and (tool_id is None or isinstance(tool_id, str)
                     and ('toolCallId', tool_id) not in session.background_permission_ids)
                and (self._permission_gate is None or self._permission_gate(sid))):
            callback = self._capture_permission(sid) if self._capture_permission is not None else self.on_permission
        from .adapters.v1_stdio.forms import answer_form
        return answer_form(params, callback, sid)

    def _on_notification(self, method: str, params: dict) -> None:
        if method != 'session/update':
            return
        session_id, update = params.get('sessionId'), params.get('update')
        if not isinstance(session_id, str) or not isinstance(update, dict):
            return
        if (session := self.sessions.get(session_id)) is not None:
            kind = update.get('sessionUpdate')
            if kind in ('compaction_update', 'compaction_summary_chunk'):
                items = session.compactions if session.replay_compactions is None else session.replay_compactions
                if session.replay_compactions is not None and session.replay_done:
                    session.replay_invalid = True
                else:
                    _compaction_update(items, update)
            if kind == 'replay_complete' and session.replay_compactions is not None:
                session.replay_invalid |= session.replay_done
                session.replay_done = True
            session.apply_update(update)
            if update.get('sessionUpdate') == 'tool_call_update':
                session.patch_tool_preview(update)
            report_update(self.on_update, session_id, update)

    def completed_compactions(self, sid):
        session = self.sessions.get(sid)
        if session is None or not session.active:
            return ()
        return tuple((cid, text) for cid, (status, text) in session.compactions.items()
                     if status == 'completed' and text and text.strip())

    async def new_session(self, cwd: str, *, system_prompt: str | Sequence[dict] = '',
                          mcp_bearer: str | None = None) -> str:
        self._require_sessions()

        def attach(result) -> None:
            sid = result.get('sessionId') if isinstance(result, dict) else None
            if not isinstance(sid, str) or not sid or sid in self.sessions:
                raise ACPError('Invalid or duplicate ACP sessionId')
            self.sessions[sid] = _Attachment(active=True)
            self.sessions[sid].apply_setup(result)

        result = await self._rpc.call('session/new', self._setup_params(cwd, system_prompt, mcp_bearer), on_result=attach)
        return result['sessionId']

    async def list_sessions(self, *, cwd: str | None = None, cursor: str | None = None) -> dict:
        self._require_sessions()
        if cwd is not None:
            require_absolute(cwd)
        params = {key: value for key, value in {'cwd': cwd, 'cursor': cursor}.items() if value is not None}
        result = await self._rpc.call('session/list', params)
        if not isinstance(result, dict) or not isinstance(result.get('sessions'), list):
            raise ACPError('Invalid ACP session list')
        return result

    def _detach_on_missing(self, session_id: str, attachment: _Attachment, exc: ACPRequestError, *,
                           preserve_resumes: bool = False, generation: int | None = None) -> None:
        # An old request's error cannot retire a newer, successfully resumed attachment.
        if (exc.code == -32002 and isinstance(exc.data, dict)
                and exc.data.get('sessionId') == session_id and self.sessions.get(session_id) is attachment
                and (generation is None or attachment.generation == generation)):
            if preserve_resumes and attachment.resumes.pending:
                # A failed operation proves the old attachment inactive, not the
                # session absent. Transfer only the independent resume attempts.
                self.sessions[session_id] = _Attachment(state='unknown', resumes=attachment.resumes)
            else:
                del self.sessions[session_id]
            if self._on_attachment_retired is not None:
                self._on_attachment_retired(session_id)
            self._rpc.cancel_session_permissions(session_id)

    async def resume_session(self, session_id: str, cwd: str, *, system_prompt: str | Sequence[dict] = '',
                             replay: bool = False, mcp_bearer: str | None = None) -> None:
        self._require_sessions()
        params = self._setup_params(cwd, system_prompt, mcp_bearer)
        # Resume without replay synchronizes activity, not the entities of
        # an existing attachment. Their live patches continue in reader order.
        session = self.sessions.get(session_id)
        if session is None:
            session = self.sessions[session_id] = _Attachment(state='unknown')
        resumes = session.resumes
        if session.replay_compactions is not None or (replay and resumes.pending):
            raise ACPError('ACP replay cannot overlap a resume')
        if replay:
            params['replayFrom'] = {'type': 'start'}
            session.replay_compactions = {}
            session.replay_done = session.replay_invalid = False
        resumes.pending += 1
        settled = False

        def current() -> _Attachment | None:
            target = self.sessions.get(session_id)
            return target if target is not None and target.resumes is resumes else None

        def settle() -> None:
            nonlocal settled
            if settled:
                return
            settled = True
            resumes.pending -= 1
            if not resumes.pending and (target := current()) is not None and not target.active:
                del self.sessions[session_id]

        def sync_setup(result) -> None:
            try:
                if not isinstance(result, dict):
                    raise ACPError('Invalid ACP resume response')
                if (target := current()) is None:
                    raise ACPRequestError(-32002, 'Session not found', {'sessionId': session_id})
                if replay:
                    if target is not session or not session.replay_done or session.replay_invalid:
                        raise ACPError('Incomplete ACP replay')
                    target.compactions = session.replay_compactions
                    target.replay_compactions = None
                target.apply_setup(result)
                if target.active and self._on_attachment_retired is not None:
                    self._on_attachment_retired(session_id)
                target.active = True
                target.generation += 1
            finally:
                settle()

        def reject(exc: ACPRequestError) -> None:
            if (target := current()) is not None:
                self._detach_on_missing(session_id, target, exc)
            settle()  # Ordinary failures leave any overlapping resume's attachment in place.

        try:
            await self._rpc.call('session/resume', {'sessionId': session_id, **params},
                                 on_result=sync_setup, on_error=reject)
        finally:
            if replay:
                session.replay_compactions = None
            settle()  # Also release ownership on cancellation, timeout or disconnect.

    async def close_session(self, session_id: str) -> None:
        self._require_sessions()
        session = self.sessions.get(session_id)
        resumes = session.resumes if session is not None else None
        responders = []

        def detach(_result) -> None:
            target = self.sessions.get(session_id)
            if (target.resumes if target is not None else None) is resumes:
                self.sessions.pop(session_id, None)
                if self._on_attachment_retired is not None:
                    self._on_attachment_retired(session_id)
                responders.extend(self._rpc.cancel_session_permissions(session_id))

        def missing(exc: ACPRequestError) -> None:
            if exc.code == -32002:
                detach(None)

        try:
            await self._rpc.call('session/close', {'sessionId': session_id}, on_result=detach, on_error=missing)
        except ACPRequestError as exc:
            if exc.code != -32002:
                raise
        if responders:
            # Flush cancelled reverse replies before the caller starts another request.
            await asyncio.wait_for(asyncio.gather(*responders), self._rpc.timeout)

    async def set_config_option(self, session_id: str, config_id: str, value: bool | str) -> list[dict]:
        self._require_sessions()
        session = self.sessions.get(session_id)
        if session is None or not session.active:
            raise ACPRequestError(-32002, 'Session not found', {'sessionId': session_id})
        config_type = 'boolean' if type(value) is bool else 'select'
        if (not isinstance(value, (bool, str)) or not any(
            isinstance(o, dict) and o.get('configId') == config_id and o.get('type') == config_type
            for o in session.config_options
        )):
            raise ACPRequestError(-32602, 'ACP config option not advertised for this value type')

        def apply(result) -> None:
            if not isinstance(result, dict) or not isinstance(result.get('configOptions'), list):
                raise ACPError('Invalid ACP config options response')
            session.config_options = result['configOptions']

        result = await self._rpc.call('session/set_config_option', {
            'sessionId': session_id, 'configId': config_id,
            'type': 'boolean' if config_type == 'boolean' else 'id', 'value': value,
        }, on_result=apply, on_error=partial(self._detach_on_missing, session_id, session,
                                            preserve_resumes=True, generation=session.generation))
        return result['configOptions']

    @property
    def supports_turn_context(self) -> bool:
        session = self.capabilities.get('session')
        prompt = session.get('prompt') if isinstance(session, dict) else None
        meta = prompt.get('_meta') if isinstance(prompt, dict) else None
        capability = meta.get('io.nonebot.harness-acp/turnContext') if isinstance(meta, dict) else None
        version = capability.get('version') if isinstance(capability, dict) else None
        return type(version) is int and version == 1

    async def prompt(self, session_id: str, blocks: Sequence[dict], *, idempotency_key: str | None = None,
                     on_inserted: Callable[[str], None] | None = None,
                     on_rejected: Callable[[], None] | None = None,
                     turn_context: dict[str, str] | None = None) -> str:
        """Observe insertion or definite pre-insertion rejection in reader order."""
        self._require_sessions()
        if (session := self.sessions.get(session_id)) is None or not session.active:
            raise ACPRequestError(-32002, 'Session not found')
        validate_key(idempotency_key)
        prompt_caps = self.capabilities['session'].get('prompt')
        allowed = {'text', 'resource_link'}
        if self.supports_images:
            allowed.add('image')
        if isinstance(prompt_caps, dict) and isinstance(prompt_caps.get('embeddedContext'), dict):
            allowed.add('resource')
        params = {'sessionId': session_id, 'prompt': prompt_blocks(blocks, allowed)}
        if turn_context and self.supports_turn_context:
            params['_meta'] = {'io.nonebot.harness-acp/turnContext': turn_context}
        try:
            canonical = json.dumps(params, sort_keys=True, allow_nan=False, separators=(',', ':'))
        except (TypeError, ValueError):
            raise ACPRequestError(-32602, 'Invalid ACP prompt content') from None
        key = None
        entry = None
        if idempotency_key is not None:
            key = (session_id, idempotency_key)
            fingerprint = hashlib.sha256(canonical.encode('ascii')).digest()
            entry = self._prompt_fingerprints.setdefault(key, _Fingerprint(fingerprint))
            if entry.digest != fingerprint:
                raise ACPRequestError(-32602, 'Idempotency key already in use for a different prompt')
            entry.pending += 1
            params['idempotencyKey'] = idempotency_key

        resolved = False
        generation = session.generation

        def settle(*, retain: bool) -> None:
            nonlocal resolved
            if resolved or entry is None or key is None:
                return
            resolved = True
            entry.pending -= 1
            entry.retained |= retain
            if not entry.pending and not entry.retained and self._prompt_fingerprints.get(key) is entry:
                self._prompt_fingerprints.pop(key, None)

        def inserted(result) -> None:
            settle(retain=True)
            message_id = result.get('messageId') if isinstance(result, dict) else None
            if not isinstance(message_id, str):
                raise ACPError('Invalid ACP messageId')
            if on_inserted is not None:
                on_inserted(message_id)

        def reject(exc: ACPRequestError) -> None:
            self._detach_on_missing(session_id, session, exc, preserve_resumes=True, generation=generation)
            settle(retain=False)
            if on_rejected is not None:
                on_rejected()

        # Observe the response on the reader, before any following updates.
        try:
            result = await self._rpc.call('session/prompt', params, on_result=inserted, on_error=reject)
            return result['messageId']
        finally:
            # Cancellation, disconnect or timeout is not proof of non-insertion.
            settle(retain=True)

    async def cancel(self, session_id: str) -> None:
        self._require_sessions()
        await self._rpc.notify('session/cancel', {'sessionId': session_id})

    async def __aenter__(self) -> V2Client:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def close(self) -> None:
        await self._rpc.close()
        if self._owns_prompt_fingerprints:
            self._prompt_fingerprints.clear()
