"""NoneBot's standard ACP chat path: one connection, existing NB session keys.

No durable delivery ledger here: a foreground ACP turn state is not an execution
record and does not trigger replay or background reconciliation.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
import re
from typing import Literal
import uuid

from nonebot import logger

from ..session import ACP_MCP_TOKEN_PREFIX, session_manager
from .content import prompt_blocks
from .contract import HarnessClient, PromptNotSubmitted
from .rpc import ACPDisconnected, ACPError, ACPRequestError, ACPTimeout
from .session import require_absolute
from .v2 import V2Client, _PromptFingerprints


class CandidateRefusal(ACPError):
    """Nothing was submitted to the Agent."""


class CandidateInterrupted(ACPError):
    """The Agent confirmed cancellation."""


class CandidateDuplicate(CandidateInterrupted):
    """A known committed input must not deliver twice."""


class CandidateFailed(ACPError):
    """Post-insertion failure, distinct from a prompt RPC rejection."""

    def __init__(self, detail: dict | None, *, output: str = '') -> None:
        self.output = output
        code = detail.get('code') if detail else None
        self.code = code if type(code) is int else None
        self.data = detail.get('data') if detail else None
        message = detail.get('message') if detail else None
        super().__init__(message if isinstance(message, str) else 'ACP foreground work failed')


@dataclass
class _Foreground:
    messages: dict[str, list[dict]] = field(default_factory=dict)
    compactions: dict[str, str] = field(default_factory=dict)
    user_ids: set[str] = field(default_factory=set)
    active: bool = False
    terminal: dict | None = None

    def text_messages(self) -> tuple[str, ...]:
        return tuple(''.join(block['text'] for block in blocks
                             if isinstance(block, dict) and block.get('type') == 'text'
                             and isinstance(block.get('text'), str)) for blocks in self.messages.values())

    def output(self) -> tuple[str, list[str]]:
        images = []
        for blocks in self.messages.values():
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get('type') == 'image' and isinstance(block.get('data'), str):
                    mime = block.get('mimeType')
                    if mime in ('image/png', 'image/jpeg', 'image/gif', 'image/webp'):
                        images.append(f"data:{mime};base64,{block['data']}")
        return ''.join(self.text_messages()), images


@dataclass
class _Turn:
    approval: Callable[[dict], Awaitable[None]] | None
    activity: Callable[[], None] | None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    foreground: _Foreground = field(default_factory=_Foreground)
    echoes: dict[str, _Foreground] = field(default_factory=dict)
    matched: _Foreground | None = None
    receipt_id: str | None = None
    unclaimed_completion: _Foreground | None = None
    completed_count: int = 0
    observation_gap: Literal['unknown', 'idle_snapshot'] | None = None
    permission_epoch: int = 0
    permissions_closed: bool = False
    retired: bool = False
    terminal_rpc: bool = False
    on_tool: Callable[[str, _Foreground, dict], None] | None = None

    @property
    def foreground_conflicts(self) -> bool:
        user_ids = self.foreground.user_ids
        if self.receipt_id is None:
            # Before the receipt we cannot name our input, but one submission
            # cannot account for multiple distinct IDs in this foreground.
            return len(user_ids) > 1
        return bool(user_ids - {self.receipt_id})

    def inserted(self, message_id: str) -> None:
        self.receipt_id = message_id
        self.matched = self.echoes.get(message_id, self.foreground)
        if (self.unclaimed_completion is not None and not self.foreground.active
                and len(self.echoes) == 1 and self.echoes.get(message_id) is self.foreground):
            # The sole late echo names this receipt; a new running interval
            # or a competing echo prevents claiming the earlier completion.
            self.matched = self.unclaimed_completion
        if self.echoes or self.foreground.active or self.matched.terminal is not None:
            self.unclaimed_completion = None
        self.echoes.clear()
        if self.matched.user_ids - {message_id}:
            self.matched = None
        elif self.matched.terminal is not None:
            self.done.set()

    def _agent_foreground(self, message_id: str, *, first: bool) -> _Foreground | None:
        if self.done.is_set():
            # Completion freezes selection and stop reason, not the content
            # of known entities while chat still holds this unsnapshotted turn.
            selected = self.matched
            return selected if (selected is not None and selected.terminal is not None
                                and message_id in selected.messages) else None
        # Known entities can still be patched across a temporary gap, but
        # first sightings belong only to an observable active interval.
        if message_id in self.foreground.messages:
            return self.foreground
        if first:
            return self.foreground if self.foreground.active else None
        pending = self.unclaimed_completion
        if pending is not None and message_id in pending.messages:
            return pending
        # Idle rotates the foreground, not the timeline entity. A completed
        # interval can still be selected by the pending insertion receipt.
        # Edit its buffer in place, without changing which interval can win.
        return next((segment for segment in self.echoes.values()
                     if segment.terminal is not None and len(segment.user_ids) == 1
                     and message_id in segment.messages), None)

    def update(self, event: dict, *, first_agent_message: bool = False) -> None:
        kind = event.get('sessionUpdate')
        if self.done.is_set() and kind not in ('agent_message', 'agent_message_chunk'):
            return
        foreground = self.foreground
        if kind in ('user_message', 'user_message_chunk'):
            message_id = event['messageId']
            foreground.user_ids.add(message_id)
            if self.receipt_id is None:
                self.echoes.setdefault(message_id, foreground)
            elif message_id != self.receipt_id:
                # A receipt alone is only a provisional association. A different
                # user ID in this interval defeats it, even after the receipt.
                if self.matched is foreground:
                    self.matched = None
                self.unclaimed_completion = None
            elif foreground.user_ids == {message_id}:
                # A matching late echo can reconcile a receipt with the sole
                # unclaimed completed interval. Do not select from competing
                # intervals or use the echoed content as correlation evidence.
                if self.unclaimed_completion is not None and not foreground.active:
                    self.matched = self.unclaimed_completion
                    self.done.set()
                else:
                    self.matched = foreground
                self.unclaimed_completion = None
        elif kind == 'state_update':
            state = event.get('state')
            if state in ('running', 'requires_action'):
                self.observation_gap = None
                foreground.active = True
                self.unclaimed_completion = None
            elif state != 'idle':
                # Losing observability is not a stop reason. Keep the known
                # entities in case active work becomes observable again.
                self.observation_gap = 'unknown'
                foreground.active = False
                self.unclaimed_completion = None
            elif self.observation_gap == 'unknown':
                # Even with a last stopReason, the recovery snapshot cannot
                # establish this interval's outcome or complete its buffer.
                self.observation_gap = 'idle_snapshot'
                self.foreground = _Foreground()
                if self.matched is foreground:
                    self.matched = None
            elif state == 'idle' and foreground.active:
                foreground.terminal = event
                self.foreground = _Foreground()
                self.completed_count += 1
                if self.receipt_id is None and self.completed_count == 1 and not foreground.user_ids:
                    self.unclaimed_completion = foreground
                if foreground is self.matched:
                    self.done.set()
        elif kind == 'compaction_update' and foreground.active:
            cid = event.get('compactionId')
            if isinstance(cid, str):
                status = event.get('status', foreground.compactions.get(cid))
                foreground.compactions[cid] = status if isinstance(status, str) else 'in_progress'
        elif kind in ('agent_message', 'agent_message_chunk'):
            message_id = event['messageId']
            target = self._agent_foreground(message_id, first=first_agent_message)
            if target is None:
                return
            content = event.get('content')
            blocks = target.messages.setdefault(message_id, [])
            if kind == 'agent_message_chunk' and isinstance(content, dict):
                blocks.append(content)
            elif kind == 'agent_message' and 'content' in event:
                target.messages[message_id] = content if isinstance(content, list) else []
            if target is not foreground:
                return  # A patch to a completed interval is not live activity.
        if self.activity is not None and kind in (
            'state_update', 'agent_message', 'agent_message_chunk', 'tool_call_update', 'tool_call_content_chunk',
        ):
            self.activity()


@dataclass
class _Permission:
    turn: _Turn
    choices: dict[str, str]
    answer: asyncio.Future[str | dict | None]
    notice: asyncio.Task | None = None
    parse_form: Callable[[str], dict] | None = None


@dataclass
class _ChatLifetime:
    entered: bool = False
    retired: bool = False
    new_unconfirmed: bool = False
    setup_done: asyncio.Event = field(default_factory=asyncio.Event)


_SECRET_FIELD = (r'[\w-]*(?:api[_-]?key|token|password|passwd|secret|credential|authorization|cookie|'
                 r'private[_-]?key|access[_-]?key)[\w-]*')
_ASSIGNED_SECRET = re.compile(
    rf'''(?i)(\b{_SECRET_FIELD}\b["']?\s*[=:]\s*|(?<!\S)--{_SECRET_FIELD}\s+)'''
    r'''("(?:\\.|[^"\\])*"|'[^']*'|[^\s;&|]+)'''
)
_AUTH_HEADER = re.compile(r'''(?i)(\b(?:authorization|(?:set-)?cookie)\s*:\s*)[^'"\r\n]+''')
_URL_CREDENTIALS = re.compile(r'(?<=://)[^/\s@]+@')
_BEARER_SECRET = re.compile(r'(?i)\bBearer\s+[^\s;,"\']+')
_MCP_SECRET = re.compile(rf'{ACP_MCP_TOKEN_PREFIX}[A-Za-z0-9_-]{{43}}')
_URL_QUERY = re.compile(r'(https?://[^\s"\'?#]+)[?#][^\s"\']+')


def redact_acp_text(value: str, secrets=()) -> str:
    for secret in secrets:
        value = value.replace(secret, '[已隐藏]')
    value = _URL_CREDENTIALS.sub('[已隐藏]@', value)
    value = _URL_QUERY.sub(r'\1?[已隐藏]', value)
    value = _AUTH_HEADER.sub(r'\g<1>[已隐藏]', value)
    value = _BEARER_SECRET.sub('Bearer [已隐藏]', value)
    value = _MCP_SECRET.sub('[已隐藏]', value)
    return _ASSIGNED_SECRET.sub(r'\g<1>[已隐藏]', value)


def _permission_preview(params: dict, bearer: str) -> str:
    # Format only known fields; raw tool input/output and opaque metadata are
    # not a safe preview. Redact before notifying or storing a pending record.
    subject = params.get('subject')
    subject = subject if isinstance(subject, dict) else {}
    tool = subject.get('toolCall') if subject.get('type') == 'tool_call' else None
    tool = tool if isinstance(tool, dict) else {}
    raw_input = tool.get('rawInput')
    raw_input = raw_input if isinstance(raw_input, dict) else {}

    def plain(value) -> str:
        if not isinstance(value, str):
            return ''
        value = redact_acp_text(value, (bearer,) if bearer else ())
        return ''.join(ch if ch.isprintable() or ch in '\n\t' else repr(ch)[1:-1] for ch in value).strip()

    title = plain(tool.get('title')) or plain(params.get('title')) or plain(tool.get('name')) or 'ACP 审批'
    command = subject if subject.get('type') == 'command' else raw_input
    operation = plain(command.get('command'))
    cwd = plain(command.get('cwd'))
    locations = tool.get('locations')
    paths = ([plain(item.get('path')) for item in locations if isinstance(item, dict)]
             if isinstance(locations, list) else [])
    path = plain(raw_input.get('path'))
    paths = list(dict.fromkeys(p for p in [path, *paths] if p))
    return '\n'.join([title, f'操作: {operation or plain(tool.get("name")) or "Agent 未提供操作详情"}',
                      f'工作目录: {cwd or "Agent 未提供"}', *(f'路径: {p}' for p in paths)])


def _content_blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    if not isinstance(content, list):
        raise CandidateRefusal('候选 ACP 不支持该输入内容')
    if not content:
        raise CandidateRefusal('候选 ACP 不接受空消息')
    blocks = []
    for part in content:
        if not isinstance(part, dict):
            raise CandidateRefusal('候选 ACP 不支持该输入内容')
        kind = part.get('type')
        if kind == 'text' and isinstance(part.get('text'), str):
            blocks.append({'type': 'text', 'text': part['text']})
        elif kind in ('resource_link', 'resource'):
            keys = ('type', 'uri', 'name', 'description', 'mimeType', 'title', 'size', 'resource')
            blocks.append({key: part[key] for key in keys if key in part})
        elif kind == 'image_url' and isinstance(part.get('image_url'), dict):
            url = part['image_url'].get('url')
            prefix, _, data = url.partition(',') if isinstance(url, str) else ('', '', '')
            if prefix in ('data:image/png;base64', 'data:image/jpeg;base64', 'data:image/gif;base64', 'data:image/webp;base64') and data:
                blocks.append({'type': 'image', 'mimeType': prefix[5:-7], 'data': data})
            else:
                raise CandidateRefusal('候选 ACP 仅转发已内联的图片，不会下载远程资源')
        else:
            raise CandidateRefusal('候选 ACP 不支持该输入内容')
    return blocks


class Candidate:
    """Live adapter state only; never persisted as a second session/task store."""

    def __init__(self, url: str, cwd: str, timeout: float, bearer: str, *, connect=None, standard_connect=None) -> None:
        if connect is None:
            require_absolute(cwd)
        self.url, self.cwd, self.timeout, self._bearer = url, cwd, timeout, bearer
        self._connect_lock = asyncio.Lock()
        self._connect = connect
        self._standard_connect = standard_connect
        self._client: HarnessClient | None = None
        self._session_ids: dict[str, str] = {}
        self._system_prompts: dict[str, str] = {}
        self._mcp_credentials = {}  # Live transport credentials, retired with the attachment.
        self._active_chats: dict[str, _ChatLifetime] = {}
        self._turns: dict[str, _Turn] = {}
        self._seen_agent_messages: dict[str, set[str]] = {}
        # User IDs either echoed on the wire or already tied to an observed
        # foreground terminal by a successful insertion receipt.
        self._seen_user_messages: dict[str, set[str]] = {}
        self._inserted_inputs: dict[str, set[str]] = {}
        # A standard session can outlive the WebSocket that first attached it.
        self._prompt_fingerprints: _PromptFingerprints = {}
        self._permissions: dict[str, _Permission] = {}
        self._closed = False

    async def _connection(self) -> HarnessClient:
        async with self._connect_lock:
            if self._closed:
                raise ACPDisconnected('ACP candidate closed')
            if self._client is not None and not self._client.disconnected:
                return self._client
            if self._client is not None:
                await self._client.close()
            client: HarnessClient
            if self._connect is None:
                client = await (self._standard_connect or V2Client.connect)(
                    self.url, timeout=self.timeout, bearer=self._bearer,
                    on_update=self._update, on_permission=self._permission,
                    _prompt_fingerprints=self._prompt_fingerprints,
                    _foreground_permissions_only=True,
                    _capture_permission=self._capture_permission,
                    _on_attachment_retired=self._attachment_retired,
                )
            else:
                client = await self._connect(
                    self.url, timeout=self.timeout, bearer=self._bearer,
                    on_update=self._update, on_permission=self._permission,
                )
            self._client = client
            return client

    def _update(self, sid: str, event: dict) -> None:
        turn = self._turns.get(sid)
        if turn is not None and turn.retired:
            return
        if turn is not None and turn.terminal_rpc:
            if not turn.done.is_set() and turn.activity is not None:
                turn.activity()
            return
        kind = event.get('sessionUpdate')
        first_agent_message = False
        if (kind == 'tool_call_update' and isinstance(tool_id := event.get('toolCallId'), str)
                and turn is not None and turn.on_tool is not None
                and turn.matched is turn.foreground and turn.foreground.active
                and not turn.foreground_conflicts and not turn.done.is_set()
                and (credential := self._mcp_credentials.get(sid)) is not None
                and session_manager.resolve_acp_mcp(credential.token) is credential
                and ('toolCallId', tool_id) not in
                self._client.sessions[sid].background_permission_ids):
            turn.on_tool(sid, turn.foreground, event)
        if kind in ('agent_message', 'agent_message_chunk', 'user_message', 'user_message_chunk'):
            mid = event.get('messageId')
            if not isinstance(mid, str):
                return
            user = kind in ('user_message', 'user_message_chunk')
            seen = (self._seen_user_messages if user else self._seen_agent_messages).setdefault(sid, set())
            first = mid not in seen
            seen.add(mid)
            # Updates patch an existing timeline entity in place. Record IDs
            # even outside the live foreground (including resume setup).
            if turn is None:
                return
            if user and not first:
                return
            first_agent_message = not user and first
        if turn is not None:
            previous = turn.foreground
            turn.update(event, first_agent_message=first_agent_message)
            if turn.done.is_set() or turn.observation_gap is not None:
                self._retire_turn_permissions(turn, close=True)
            elif previous is not turn.foreground or turn.foreground_conflicts:
                self._retire_turn_permissions(turn)
            self._remember_completed_input(sid, turn)

    def _remember_completed_input(self, sid: str, turn: _Turn) -> None:
        if turn.receipt_id is not None and turn.matched is not None and turn.matched.terminal is not None:
            # A first echo for this ID can now only describe the old input.
            # A receipt alone (e.g. before disconnect) does not prove that.
            self._seen_user_messages.setdefault(sid, set()).add(turn.receipt_id)

    def _accept_foreground_permission(self, sid: str) -> bool:
        turn = self._turns.get(sid)
        return (turn is not None and turn.approval is not None and (turn.terminal_rpc or turn.foreground.active)
                and not turn.permissions_closed and not turn.done.is_set() and not turn.foreground_conflicts)

    def _capture_permission(self, sid: str):
        if not self._accept_foreground_permission(sid):
            return None
        turn = self._turns[sid]
        return partial(self._permission_for_turn, turn, turn.permission_epoch)

    async def _permission(self, sid: str, params: dict) -> str | None:
        action = self._capture_permission(sid)
        return None if action is None else await action(sid, params)

    def _attachment_retired(self, sid: str) -> None:
        session_manager.revoke_acp_mcp(self._mcp_credentials.pop(sid, None))
        if (turn := self._turns.get(sid)) is not None:
            self._retire_turn_permissions(turn, close=True)

    def _retire_turn_permissions(self, turn: _Turn, *, close: bool = False) -> None:
        turn.permission_epoch += 1
        turn.permissions_closed |= close
        for token, pending in tuple(self._permissions.items()):
            if pending.turn is turn:
                self._finish_permission(token, pending, None)

    def _finish_permission(self, token: str, pending: _Permission, outcome: str | dict | None) -> None:
        from ..approvals import settle_permission

        if self._permissions.get(token) is not pending:
            return
        del self._permissions[token]
        settle_permission(run_id=token, request_id=token)
        if not pending.answer.done():
            pending.answer.set_result(outcome)
        if pending.notice is not None and not pending.notice.done():
            pending.notice.cancel()

    async def _permission_for_turn(self, turn: _Turn, epoch: int, sid: str, params: dict) -> str | dict | None:
        if (self._turns.get(sid) is not turn or turn.permission_epoch != epoch
                or not self._accept_foreground_permission(sid)):
            return None
        parse_form = params.get('form_answer')
        if parse_form is not None:
            choices = {'answer': '', 'deny': 'decline'}
            preview = params['form_preview']
        elif turn.terminal_rpc:
            # Never collapse ambiguous choices or grant permanent authority via IM.
            choices = {}
            for name, kind in (('once', 'allow_once'), ('deny', 'reject_once')):
                options = [o['optionId'] for o in params['options'] if o.get('kind') == kind]
                if len(options) == 1:
                    choices[name] = options[0]
            preview = _permission_preview(params, self._bearer)
        else:
            options = {o['kind']: o['optionId'] for o in params['options'] if isinstance(o, dict)
                       and isinstance(o.get('kind'), str) and isinstance(o.get('optionId'), str)}
            choices = {choice: options[kind] for choice, kind in (('once', 'allow_once'), ('always', 'allow_always'),
                                                                  ('deny', 'reject_once')) if kind in options}
            preview = _permission_preview(params, self._bearer)

        if not choices:
            return None
        # One local correlation token, not an upstream execution ID on the wire.
        token = f'acp-{uuid.uuid4().hex}'
        answer: asyncio.Future[str | dict | None] = asyncio.get_running_loop().create_future()
        pending = self._permissions[token] = _Permission(turn, choices, answer, parse_form=parse_form)
        from ..approvals import _approval_expiry_sec
        notify = turn.approval

        async def publish() -> None:
            if self._permissions.get(token) is not pending:
                return
            await notify({
                'run_id': token, 'request_id': token, 'command': preview,
                'choices': list(choices),
            })

        notice = pending.notice = asyncio.create_task(publish())

        async def wait_for_answer() -> str | dict | None:
            await asyncio.wait((answer, notice), return_when=asyncio.FIRST_COMPLETED)
            if answer.done():
                return answer.result()
            notice.result()
            return await answer

        try:
            return await asyncio.wait_for(wait_for_answer(), _approval_expiry_sec())
        except asyncio.TimeoutError:
            return None
        finally:
            self._finish_permission(token, pending, None)
            await asyncio.gather(notice, return_exceptions=True)

    def respond(self, token: str, request_id: str, choice: str) -> tuple[bool, str]:
        pending = self._permissions.get(token)
        if pending is None or request_id != token or pending.answer.done():
            return False, '没有该 ACP 挂起审批'
        if pending.parse_form is not None and choice != 'deny':
            action, _, payload = choice.partition(' ')
            if action != 'answer' or not payload:
                return False, '需要匹配表单的 JSON 对象或 deny'
            try:
                data = pending.parse_form(payload)
            except (ValueError, RecursionError):
                return False, '回答不符合 ACP 表单'
            self._finish_permission(token, pending, data)
            return True, 'answer'  # Never echo form data to IM or logs.
        if choice == 'deny' and choice not in pending.choices:
            outcome = None  # Standard cancelled outcome is also a denial.
        elif choice not in pending.choices:
            return False, '上游没有提供该审批选项'
        else:
            outcome = pending.choices[choice]
        self._finish_permission(token, pending, outcome)
        return True, choice

    @contextmanager
    def reserve_chat(self, session_key: str):
        """Own the key across host preflight, including initial negotiation."""
        lifetime = self._active_chats[session_key] = _ChatLifetime()
        try:
            yield lifetime
        finally:
            self._active_chats.pop(session_key)

    def attached_peer(self, session_key: str, session_id: str):
        """Return only the existing idle peer for a confirmed parent."""
        wire = self._client
        if wire is None or wire.disconnected or self._session_ids.get(session_key) != session_id:
            return None
        state = wire.sessions.get(session_id)
        if state is not None and state.state == 'idle':
            return wire
        return None

    async def idle_turn(self, session_key: str, action: Literal['compress', 'keepalive'], *, reminder='',
                        is_current: Callable[[], bool] = lambda: True) -> None:
        """Use only the current ACP session; do not create a replacement for idle work."""
        sid = self._session_ids.get(session_key)
        if sid is None or not is_current():
            raise CandidateRefusal('没有可恢复的 ACP 会话')
        system_prompt = self._system_prompts[session_key]
        wire = await self._connection()
        if not isinstance(wire, V2Client):
            raise CandidateRefusal('闲置回合需要标准 ACP v2')
        if sid not in wire.sessions or wire.sessions[sid].state == 'unknown':
            if not is_current():
                raise CandidateInterrupted('ACP idle eligibility changed')
            await wire.resume_session(sid, self.cwd, system_prompt=system_prompt)
        if self._session_ids.get(session_key) != sid or not is_current():
            raise CandidateInterrupted('ACP session retired by Clear')
        commands = {item.get('name') for item in wire.sessions[sid].available_commands
                    if isinstance(item, dict) and isinstance(item.get('name'), str)}
        native_command = None
        dynamic = None
        if action == 'compress':
            native_command = next((name for name in ('compact', 'compress') if name in commands), None)
            if native_command is None:
                raise CandidateRefusal('对端未声明压缩命令')
            content = '/' + native_command
        else:
            content = '这是一次缓存保活。不调用工具，不执行任务，只回复两行 §，每行一个。'
            if wire.supports_turn_context:
                dynamic = {'taskNotes': reminder}
            else:
                content += '\n' + reminder

        def completed(_sid, terminal, _receipt, foreground):
            if terminal.get('stopReason') != 'end_turn':
                raise CandidateFailed(None)
            if native_command and ('completed' not in foreground.compactions.values()
                                   or any(status != 'completed' for status in foreground.compactions.values())):
                raise CandidateRefusal('对端没有确认压缩完成')

        await self.chat(session_key=session_key, content=content, system_prompt=system_prompt,
                        idempotency_key=uuid.uuid4().hex, native_command=native_command,
                        on_completed=completed, turn_context=dynamic)

    async def chat(self, *, session_key: str, content, system_prompt: str,
                   idempotency_key: str, approval_callback=None, activity_callback=None,
                   on_completed=None, recover_compactions=False, native_command=None,
                   issue_mcp=None, on_tool=None, turn_context=None, parent_session=None) -> tuple[str, list[str]]:
        if not session_key:
            raise CandidateRefusal('候选 ACP 需要现有 NB 会话标识')
        try:
            allowed = {'text', 'image', 'resource_link', 'resource'}
            blocks = prompt_blocks(_content_blocks(content), allowed)
        except ACPRequestError:
            raise CandidateRefusal('候选 ACP 不接受空消息或无效内容') from None
        # Own the NB key before any await, even if no Agent session ID exists
        # yet. Agent idle status does not tell us whether a chat is pending.
        existing = self._active_chats.get(session_key)
        with (self.reserve_chat(session_key) if existing is None else nullcontext(existing)) as lifetime:
            if lifetime.retired:
                raise CandidateInterrupted('ACP session retired by Clear')
            if lifetime.entered:
                raise CandidateRefusal('候选 ACP 会话已有未完成请求，未提交消息')
            lifetime.entered = True
            try:
                return await self._chat(session_key, blocks, system_prompt, idempotency_key,
                                        approval_callback, activity_callback,
                                        on_completed, lifetime, recover_compactions, native_command, issue_mcp, on_tool,
                                        turn_context, parent_session)
            except PromptNotSubmitted as exc:
                raise CandidateRefusal(str(exc)) from None
            finally:
                lifetime.setup_done.set()

    async def _chat(self, session_key: str, blocks: list[dict], system_prompt: str, idempotency_key: str,
                    approval_callback, activity_callback, on_completed, lifetime: _ChatLifetime, recover_compactions,
                    native_command, issue_mcp, on_tool, turn_context, parent_session) -> tuple[str, list[str]]:
        # A slash request only addresses the live attachment. Never connect, resume,
        # or inject policies around the command text; an unadvertised prompt can chat.
        if parent_session is not None:
            client = self.attached_peer(session_key, parent_session)
            if client is None:
                raise CandidateRefusal('ACP relay parent is no longer attached and idle')
        else:
            client = self._client if native_command else await self._connection()
        if lifetime.retired:
            raise CandidateInterrupted('ACP session retired by Clear')
        sid = self._session_ids.get(session_key)
        if native_command:
            session = client.sessions.get(sid) if client is not None and not client.disconnected else None
            if session is None or session.state == 'unknown':
                raise CandidateRefusal('当前没有可用的标准 ACP 会话，命令未执行。')
            if not any(
                    isinstance(item, dict) and item.get('name') == native_command
                    for item in session.available_commands):
                raise CandidateRefusal('当前 ACP 会话未声明该原生命令，命令未执行。')
        if parent_session is not None:
            # Reuse the parent's exact setup and credential; never create or resume.
            system_prompt = self._system_prompts[session_key]
        elif not native_command:
            if system_prompt and not client.supports_system_prompt:
                raise CandidateRefusal('候选 ACP Agent 未声明 systemPrompt，未提交消息')
            needs_setup = sid is None or (sid not in client.sessions or client.sessions[sid].state == 'unknown'
                                          or self._system_prompts.get(session_key) != system_prompt
                                          or issue_mcp is not None and sid not in self._mcp_credentials)
            credential = issue_mcp() if needs_setup and issue_mcp is not None else None
            mcp = {'mcp_bearer': credential.token} if credential is not None else {}
            try:
                if sid is None:
                    try:
                        sid = await client.new_session(self.cwd, system_prompt=system_prompt, **mcp)
                    except (ACPError, OSError, TimeoutError, asyncio.CancelledError):
                        # Do not claim detach if setup did not identify its remote session.
                        lifetime.new_unconfirmed = True
                        raise
                    self._session_ids[session_key] = sid
                elif needs_setup:
                    # No replacement session on an unknown ID: history cannot be assumed recoverable.
                    if recover_compactions and isinstance(client, V2Client) and sid not in client.sessions:
                        await client.resume_session(sid, self.cwd, system_prompt=system_prompt, replay=True, **mcp)
                    else:
                        await client.resume_session(sid, self.cwd, system_prompt=system_prompt, **mcp)
                if credential is not None and not lifetime.retired:
                    session_manager.revoke_acp_mcp(self._mcp_credentials.get(sid))
                    credential.session_id = sid
                    self._mcp_credentials[sid] = credential
                    credential = None
            finally:
                session_manager.revoke_acp_mcp(credential)
            self._system_prompts[session_key] = system_prompt
        lifetime.setup_done.set()
        if lifetime.retired:
            raise CandidateInterrupted('ACP session retired by Clear')
        if client.sessions[sid].state != 'idle':
            raise CandidateRefusal('候选 ACP 会话尚未空闲，未提交消息')
        turn = _Turn(approval_callback, activity_callback, on_tool=on_tool)
        self._turns[sid] = turn
        if complete := getattr(client, 'prompt_to_completion', None):
            turn.terminal_rpc = True
            try:
                stop, output = await complete(sid, blocks)
                if turn.retired or stop == 'cancelled':
                    raise CandidateInterrupted('ACP request cancelled')
                if stop != 'end_turn':
                    raise CandidateFailed(None)
                if on_completed is not None:
                    on_completed(sid, {'stopReason': stop}, None, None)
                return output
            except ACPRequestError as exc:
                if turn.retired or exc.code == -32800:
                    raise CandidateInterrupted('ACP request cancelled') from None
                raise
            finally:
                turn.done.set()
                self._retire_turn_permissions(turn, close=True)
                self._turns.pop(sid, None)
        completion = asyncio.create_task(turn.done.wait())
        disconnected = asyncio.create_task(client.wait_disconnected())
        duplicate = False
        rejected = False

        def observe_insertion(message_id: str) -> None:
            nonlocal duplicate
            if turn.retired:
                return
            # Record the receipt in reader order, even if we disconnect before
            # observing a terminal state. A retry can confirm that insertion,
            # not whether its reply was delivered. A new ID is a new insertion.
            known = self._inserted_inputs.setdefault(sid, set())
            duplicate = message_id in known
            if duplicate:
                turn.done.set()
            else:
                known.add(message_id)
                turn.inserted(message_id)
                self._remember_completed_input(sid, turn)
            if turn.done.is_set() or turn.foreground_conflicts:
                self._retire_turn_permissions(turn, close=turn.done.is_set())

        def observe_rejection() -> None:
            nonlocal rejected
            rejected = True

        try:
            try:
                if isinstance(client, V2Client):
                    await client.prompt(sid, blocks, idempotency_key=idempotency_key,
                                        on_inserted=observe_insertion, on_rejected=observe_rejection,
                                        **({'turn_context': turn_context} if turn_context else {}))
                else:
                    await client.prompt(sid, blocks, idempotency_key=idempotency_key,
                                        on_inserted=observe_insertion)
                if duplicate:
                    raise CandidateDuplicate('ACP input already inserted')
            except ACPTimeout:
                if not turn.retired:
                    await self._abort(client, sid, turn)
                raise
            done, _ = await asyncio.wait({completion, disconnected}, timeout=self.timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if turn.retired:
                raise CandidateInterrupted('ACP session retired by Clear')
            if turn.matched is not None and (terminal := turn.matched.terminal) is not None:
                if terminal.get('stopReason') == 'cancelled':
                    raise CandidateInterrupted('ACP foreground work cancelled')
                if terminal.get('stopReason') == 'error':
                    error = terminal.get('error')
                    output = '\n'.join(turn.matched.text_messages()) if native_command else ''
                    raise CandidateFailed(error if isinstance(error, dict) else None, output=output)
                if on_completed is not None:
                    on_completed(sid, terminal, turn.receipt_id, turn.matched)
                return turn.matched.output()
            if disconnected in done:
                raise ACPDisconnected('ACP disconnected before foreground completion')
            await self._abort(client, sid, turn)
            raise ACPError('ACP foreground completion timed out')
        except ACPRequestError as exc:
            if turn.retired or exc.code == -32800:
                raise CandidateInterrupted('ACP request cancelled') from None
            raise
        except asyncio.CancelledError:
            # Neither a definite rejection nor a confirmed duplicate started
            # a foreground. A later running state may be independent work.
            if not (duplicate or rejected or turn.retired):
                await self._abort(client, sid, turn)
            raise
        finally:
            self._retire_turn_permissions(turn, close=True)
            self._turns.pop(sid, None)
            completion.cancel()
            disconnected.cancel()
            await asyncio.gather(completion, disconnected, return_exceptions=True)

    async def _abort(self, client: HarnessClient, sid: str, turn: _Turn) -> None:
        self._retire_turn_permissions(turn, close=True)
        if turn.matched is not None and turn.matched.terminal is not None:
            # Our foreground has already ended. Session-wide cancellation
            # could now target newer work, even before NB delivers this reply.
            return
        if turn.foreground_conflicts or turn.observation_gap is not None:
            # Cancel is session-wide. End only this waiter when the interval
            # conflicts or observability has not confirmed any active work.
            return
        try:
            await client.cancel(sid)
        except ACPError:
            pass
        # Keep unrelated sessions attached, but require a fresh state snapshot
        # before using this session again. Never resend the unanswered prompt.
        if (session := client.sessions.get(sid)) is not None:
            session.state = 'unknown'

    async def cancel_current(self, session_key: str) -> bool:
        """Cancel the known live foreground, never an unobserved peer turn."""
        wire = self._client
        sid = self._session_ids.get(session_key)
        if not sid or wire is None or wire.disconnected:
            return False
        turn = self._turns.get(sid)
        if not self._can_cancel(turn):
            return False
        self._retire_turn_permissions(turn, close=True)
        try:
            sent = await wire.cancel(sid)
        except ACPError:
            return False
        return sent is not False

    @staticmethod
    def _can_cancel(turn):
        if turn is not None and turn.terminal_rpc:
            return not (turn.done.is_set() or turn.retired)
        return (turn is not None and not turn.done.is_set() and turn.matched is turn.foreground
                and turn.foreground.active and turn.foreground.terminal is None
                and not turn.foreground_conflicts and turn.observation_gap is None)

    async def clear_session(self, session_key: str, *, cancel: bool) -> bool:
        """Retire one NB binding; never delete the peer's transcript."""
        credential = self._mcp_credentials.get(self._session_ids.get(session_key))
        if credential is not None:
            credential.closing = True
        lifetime = self._active_chats.get(session_key)
        if lifetime is not None:
            lifetime.retired = True
        turn = self._turns.get(self._session_ids.get(session_key))
        cancel = cancel and self._can_cancel(turn)
        if turn is not None:
            turn.retired = True
            self._retire_turn_permissions(turn, close=True)
            turn.done.set()
        # Collect any pending setup's native ID, but never submit its prompt.
        if lifetime is not None and lifetime.entered and not lifetime.setup_done.is_set():
            await lifetime.setup_done.wait()
        sid = self._session_ids.pop(session_key, None)
        self._system_prompts.pop(session_key, None)
        if sid is None:
            if lifetime is not None and lifetime.new_unconfirmed:
                logger.warning('[ACP] /clear detach unconfirmed: session setup did not return an ID')
                return False
            return True
        wire = self._client
        confirmed = True
        try:
            if wire is None or wire.disconnected:
                raise ACPDisconnected('ACP session detach unconfirmed')
            if retire := getattr(wire, 'retire_session', None):
                retire(sid)
            if cancel:
                try:
                    await wire.cancel(sid)
                except (ACPError, OSError, TimeoutError) as exc:
                    logger.warning(f'[ACP] /clear cancellation unconfirmed ({type(exc).__name__})')
                    confirmed = False
            await wire.close_session(sid)
            return confirmed
        except (ACPError, OSError, TimeoutError) as exc:
            logger.warning(f'[ACP] /clear detach unconfirmed ({type(exc).__name__})')
            return False
        finally:
            session_manager.revoke_acp_mcp(self._mcp_credentials.pop(sid, None))
            if wire is not None:
                if forget := getattr(wire, 'forget_session', None):
                    forget(sid)
                else:
                    wire.sessions.pop(sid, None)
            self._seen_agent_messages.pop(sid, None)
            self._seen_user_messages.pop(sid, None)
            self._inserted_inputs.pop(sid, None)
            for key in tuple(self._prompt_fingerprints):
                if key[0] == sid:
                    self._prompt_fingerprints.pop(key, None)

    async def close(self) -> None:
        async with self._connect_lock:
            self._closed = True
            for credential in self._mcp_credentials.values():
                session_manager.revoke_acp_mcp(credential)
            self._mcp_credentials.clear()
            for turn in self._turns.values():
                self._retire_turn_permissions(turn, close=True)
            if self._client is not None:
                await self._client.close()
                self._client = None
            self._session_ids.clear()
            self._system_prompts.clear()
            self._seen_agent_messages.clear()
            self._seen_user_messages.clear()
            self._inserted_inputs.clear()
            self._prompt_fingerprints.clear()
