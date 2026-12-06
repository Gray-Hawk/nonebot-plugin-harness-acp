"""ACP v1 session adapter. A pending prompt RPC, not an insertion receipt, owns a turn."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field

from ...content import _valid, prompt_blocks
from ...contract import PromptNotSubmitted, permission_result, report_update
from ...rpc import ACPDisconnected, ACPError, ACPRequestError
from ...session import Session, require_absolute

_STOPS = frozenset(('end_turn', 'max_tokens', 'max_turn_requests', 'refusal', 'cancelled'))
_IMAGES = frozenset(('image/png', 'image/jpeg', 'image/gif', 'image/webp'))
_MAX_OUTPUT = 6 * 1024 * 1024


@dataclass
class _Prompt:
    messages: OrderedDict = field(default_factory=OrderedDict)
    images: list[str] = field(default_factory=list)
    ids: set[str] = field(default_factory=set)
    boundary: int = 0
    size: int = 0
    frames: int = 0
    invalid: bool = False
    cancelling: bool = False
    finished: bool = False
    sent: bool = False

    def project(self, update):
        self.frames += 1
        if self.frames > 16384:
            self.invalid = True
            return
        block = update.get('content')
        if not isinstance(block, dict):
            self.invalid = True
            return
        kind = block.get('type')
        if kind == 'image':
            if len(self.images) >= 8 or not _image(block):
                self.invalid = True
                return
            data = f"data:{block['mimeType']};base64,{block['data']}"
        elif kind == 'text' and isinstance(block.get('text'), str):
            data = block['text']
        elif kind == 'resource_link' and _valid(block):
            data = f"{block['name']}: {block['uri']}"
        elif kind == 'resource' and _valid(block) and 'text' in block['resource']:
            data = block['resource']['text']
        else:
            self.invalid = True
            return
        mid = update.get('messageId')
        if isinstance(mid, str) and mid:
            self.ids.add(mid)
        self.size += len(data)
        if self.size > _MAX_OUTPUT or len(self.messages) > 4096:
            self.invalid = True
        elif kind == 'image':
            self.images.append(data)
            self.boundary += 1
        else:
            if kind != 'text':
                self.boundary += 1
            key = mid if isinstance(mid, str) and mid else self.boundary
            self.messages.setdefault(key, []).append(data)
            if kind != 'text':
                self.boundary += 1

    def output(self):
        if self.invalid:
            raise ACPError('Invalid or unsupported ACP reply content')
        return '\n\n'.join(''.join(parts) for parts in self.messages.values()), self.images


def _image(block):
    data = block.get('data')
    return (isinstance(block.get('mimeType'), str) and block['mimeType'] in _IMAGES
            and isinstance(data, str) and len(data) <= 4 * 1024 * 1024 and _valid(block))


@dataclass
class _Attachment(Session):
    prompt: _Prompt | None = None
    retired: asyncio.Event = field(default_factory=asyncio.Event)
    plan: dict | None = None
    plans: dict[str, dict] = field(default_factory=dict)
    usage: dict | None = None
    tools: dict[str, dict] = field(default_factory=dict)
    messages: set[str] = field(default_factory=set)
    mode: str | None = None
    info: dict | None = None

    def tool(self, patch):
        tool_id = patch.get('toolCallId')
        if not isinstance(tool_id, str) or len(self.tools) >= 256 and tool_id not in self.tools:
            return {}
        # In v1, omitted AND null both retain an existing tool value.
        patch = {key: value for key, value in patch.items() if value is not None}
        tool = self.tools.setdefault(tool_id, {})
        tool.update({k: patch[k] for k in ('kind', 'status') if isinstance(patch.get(k), str)})
        return self.patch_tool_preview(patch)


class V1Client:
    supports_sessions = True  # v1 baseline is implicit.
    plain_content = True  # Do not interpret untrusted Markdown as platform operations.

    def __init__(self, rpc, hello, on_update=None, on_permission=None, capture_permission=None,
                 on_attachment_retired=None, *, uncertain=None, elicitation_form=False, mcp_server=None):
        self._rpc = rpc
        self.capabilities = hello.get('agentCapabilities', {})
        self.agent_info = hello.get('agentInfo')
        self.auth_methods = hello.get('authMethods', [])
        self.sessions: dict[str, _Attachment] = {}
        self._restoring: dict[str, _Attachment] = {}
        self._uncertain = set() if uncertain is None else uncertain
        self._on_update = on_update
        self._on_permission = on_permission
        self._capture_permission = capture_permission
        self._on_attachment_retired = on_attachment_retired
        self._mcp_server = mcp_server
        rpc.on_notification = self._notification
        rpc.on_disconnect = self._disconnect
        rpc.on_permission = self._permission
        if elicitation_form:
            rpc.on_elicitation = self._elicitation

    def _supports(self, name):
        return isinstance(self.capabilities.get('sessionCapabilities', {}).get(name), dict)

    @property
    def supports_resume(self):
        return self._supports('resume') or self.capabilities.get('loadSession') is True

    @property
    def supports_close(self):
        return self._supports('close')

    @property
    def supports_system_prompt(self):
        return self._supports('systemPrompt')

    @property
    def supports_images(self):
        return self.capabilities.get('promptCapabilities', {}).get('image') is True

    @property
    def disconnected(self):
        return self._rpc.disconnected.is_set()

    async def wait_disconnected(self):
        await self._rpc.disconnected.wait()

    async def _call(self, method, params, **hooks):
        try:
            return await self._rpc.call(method, params, **hooks)
        except ACPRequestError as exc:
            raise ACPRequestError(exc.code, f'ACP {method} rejected: {exc}') from None

    def _setup(self, cwd, system_prompt, mcp_bearer=None):
        require_absolute(cwd)
        params = {'cwd': cwd, 'mcpServers': []}
        if mcp_bearer is not None and self._mcp_server is not None:
            if self.capabilities.get('mcpCapabilities', {}).get('http') is not True:
                raise ACPError('Configured NB tools require advertised ACP v1 mcpCapabilities.http')
            params['mcpServers'] = [{**self._mcp_server, 'headers': [
                {'name': 'Authorization', 'value': f'Bearer {mcp_bearer}'},
            ]}]
        if system_prompt:
            if not self.supports_system_prompt:
                raise ACPError('Agent does not advertise ACP systemPrompt')
            blocks = [{'type': 'text', 'text': system_prompt}] if isinstance(system_prompt, str) else system_prompt
            params['systemPrompt'] = {'mode': 'append', 'content': prompt_blocks(blocks, {'text'})}
        return params

    async def new_session(self, cwd, *, system_prompt='', mcp_bearer=None):
        def attach(result):
            sid = result.get('sessionId') if isinstance(result, dict) else None
            if not isinstance(sid, str) or not sid or sid in self.sessions or sid in self._uncertain:
                raise ACPError('Invalid or duplicate ACP session ID')
            self.sessions[sid] = session = _Attachment()
            session.apply_setup(result)

        result = await self._call('session/new', self._setup(cwd, system_prompt, mcp_bearer), on_result=attach)
        return result['sessionId']

    async def list_sessions(self, *, cwd=None, cursor=None):
        if not self._supports('list'):
            raise ACPError('Agent does not advertise ACP session list')
        if cwd is not None:
            require_absolute(cwd)
        params = {k: v for k, v in {'cwd': cwd, 'cursor': cursor}.items() if v is not None}
        result = await self._call('session/list', params)
        if not isinstance(result, dict) or not isinstance(result.get('sessions'), list):
            raise ACPError('Invalid ACP session list')
        return result

    async def load_session(self, sid, cwd, *, system_prompt='', mcp_bearer=None):
        if self.capabilities.get('loadSession') is not True:
            raise ACPError('Agent does not advertise ACP session load')
        await self._attach('session/load', sid, cwd, system_prompt, mcp_bearer)

    async def resume_session(self, sid, cwd, *, system_prompt='', mcp_bearer=None):
        if self._supports('resume'):
            await self._attach('session/resume', sid, cwd, system_prompt, mcp_bearer)
        else:
            await self.load_session(sid, cwd, system_prompt=system_prompt, mcp_bearer=mcp_bearer)

    async def _attach(self, method, sid, cwd, system_prompt, mcp_bearer):
        if sid in self._uncertain:
            raise PromptNotSubmitted('旧 ACP 请求结果未知；请先 /clear，不会重发')
        if not isinstance(sid, str) or not sid or sid in self._restoring or (
            sid in self.sessions and self.sessions[sid].prompt is not None
        ):
            raise ACPError('Cannot attach this ACP session')
        params = self._setup(cwd, system_prompt, mcp_bearer) | {'sessionId': sid}
        self._restoring[sid] = session = _Attachment()

        def attached(result):
            if result is not None:
                session.apply_setup(result)
            if sid in self.sessions and self._on_attachment_retired is not None:
                self._on_attachment_retired(sid)
            self.sessions[sid] = session

        try:
            await self._call(method, params, on_result=attached)
        finally:
            self._restoring.pop(sid, None)

    def retire_session(self, sid):
        if (session := self.sessions.get(sid)) is not None:
            session.retired.set()
        if self._on_attachment_retired is not None:
            self._on_attachment_retired(sid)
        self._retire_permissions(sid)

    def forget_session(self, sid):
        self.retire_session(sid)
        self.sessions.pop(sid, None)

    async def close_session(self, sid):
        self.retire_session(sid)
        try:
            if not self.supports_close:
                raise ACPError('Remote close not advertised; local ACP detach only')
            await self._call('session/close', {'sessionId': sid})
        finally:
            self.forget_session(sid)

    def _retire_permissions(self, sid):
        self._rpc.cancel_session_permissions(sid)

    async def cancel(self, sid):
        session = self.sessions.get(sid)
        turn = session.prompt if session is not None else None
        if turn is None or turn.finished or turn.cancelling:
            return False
        turn.cancelling = True
        self._retire_permissions(sid)
        if not turn.sent:
            return True  # The scheduled request will observe local cancellation before writing.
        await self._rpc.notify('session/cancel', {'sessionId': sid})
        return True

    def _notification(self, method, params):
        sid, update = params.get('sessionId'), params.get('update')
        if method != 'session/update' or not isinstance(sid, str) or not isinstance(update, dict):
            return
        restoring = self._restoring.get(sid)
        session = restoring or self.sessions.get(sid)
        if session is None or session.retired.is_set():
            return
        kind = update.get('sessionUpdate')
        if not isinstance(kind, str) or kind == 'state_update':
            return  # v2 state has no authority on v1.
        turn = session.prompt
        live = turn is not None and not turn.finished
        if kind == 'agent_message_chunk':
            mid = update.get('messageId')
            if isinstance(mid, str) and mid in session.messages:
                return
            if live:
                if not turn.cancelling and not turn.invalid:
                    turn.project(update)
            elif isinstance(mid, str) and len(session.messages) < 65536:
                session.messages.add(mid)
        elif kind in ('tool_call', 'tool_call_update'):
            session.tool(update)
            if live:
                turn.boundary += 1
        elif kind in ('available_commands_update', 'config_option_update'):
            session.apply_update(update)
        elif kind == 'plan':
            session.plan = update
        elif kind == 'plan_update' and isinstance(plan := update.get('plan'), dict):
            plan_id = plan.get('planId')
            if isinstance(plan_id, str) and (len(session.plans) < 64 or plan_id in session.plans):
                session.plans[plan_id] = plan
        elif kind == 'plan_removed' and isinstance(plan_id := update.get('planId'), str):
            session.plans.pop(plan_id, None)
        elif kind == 'usage_update':
            session.usage = update
        elif kind == 'current_mode_update' and isinstance(update.get('currentModeId'), str):
            session.mode = update['currentModeId']
        elif kind == 'session_info_update':
            session.info = update
        if live and restoring is None:
            report_update(self._on_update, sid, update)

    def _interactive_turn(self, sid):
        session = self.sessions.get(sid) if isinstance(sid, str) else None
        turn = session.prompt if session is not None else None
        if (turn is None or not turn.sent or turn.finished or turn.cancelling
                or session.retired.is_set() or sid in self._restoring):
            return None, None
        callback = self._capture_permission(sid) if self._capture_permission is not None else self._on_permission
        return session, callback

    def _permission(self, params):
        sid = params.get('sessionId')
        session, callback = self._interactive_turn(sid)
        if session is None:
            return permission_result(None, '', params)
        tool = params.get('toolCall')
        preview = session.tool(tool) if isinstance(tool, dict) else {}
        normalized = {'options': params.get('options'), 'title': preview.get('title') or 'Tool permission',
                      'subject': {'type': 'tool_call', 'toolCall': preview}}
        return permission_result(callback, sid, normalized)

    def _elicitation(self, params):
        # Capture the turn synchronously, before RPC schedules the callback.
        sid = params.get('sessionId')
        _, callback = self._interactive_turn(sid)

        from .forms import answer_form
        return answer_form(params, callback, sid)

    def _disconnect(self):
        for sid, session in self.sessions.items():
            if session.prompt is not None and not session.prompt.finished:
                self._uncertain.add(sid)
            session.state = 'unknown'
            if self._on_attachment_retired is not None:
                self._on_attachment_retired(sid)
            self._retire_permissions(sid)

    async def prompt_to_completion(self, sid, blocks):
        if self.disconnected:
            raise ACPDisconnected('ACP disconnected before prompt')
        session = self.sessions.get(sid)
        if session is None or sid in self._uncertain or session.state != 'idle' or session.retired.is_set():
            raise PromptNotSubmitted('ACP 会话不可用，未提交消息')
        if len(session.messages) >= 65536:
            raise PromptNotSubmitted('ACP 会话达到本地消息索引上限；请先 /clear')
        caps = self.capabilities.get('promptCapabilities', {})
        allowed = {'text', 'resource_link'}
        if self.supports_images:
            allowed.add('image')
        if caps.get('embeddedContext') is True:
            allowed.add('resource')
        try:
            blocks = prompt_blocks(blocks, allowed)
        except ACPRequestError:
            raise PromptNotSubmitted('ACP Agent 未声明该输入能力，或内容无效；未提交消息') from None
        if any(b['type'] == 'image' and not _image(b) for b in blocks):
            raise PromptNotSubmitted('ACP 图片格式或大小不可用；未提交消息')
        turn = session.prompt = _Prompt()
        session.state = 'running'
        session.tools.clear()
        session._tool_previews.clear()

        def finish(_result):
            turn.finished = True
            session.messages.update(turn.ids)
            self._retire_permissions(sid)

        async def send_prompt():
            if session.retired.is_set() or turn.cancelling:
                raise ACPRequestError(-32800, 'ACP prompt cancelled before write')
            turn.sent = True
            return await self._call('session/prompt', {'sessionId': sid, 'prompt': blocks}, cancel_request=False,
                                    on_result=finish, on_error=finish)

        request = asyncio.create_task(send_prompt())
        retired = asyncio.create_task(session.retired.wait())
        try:
            await asyncio.wait({request, retired}, return_when=asyncio.FIRST_COMPLETED)
            if session.retired.is_set():
                raise ACPRequestError(-32800, 'ACP attachment retired')
            result = request.result()
            stop = result.get('stopReason') if isinstance(result, dict) else None
            if not isinstance(stop, str) or stop not in _STOPS:
                self._uncertain.add(sid)
                raise ACPError('Invalid ACP prompt stop reason')
            if turn.cancelling and stop == 'end_turn':
                raise ACPRequestError(-32800, 'ACP reply retired by local cancellation')
            return stop, turn.output() if stop == 'end_turn' else ('', [])
        except (ACPError, asyncio.CancelledError):
            if turn.sent and not turn.finished and not session.retired.is_set():
                self._uncertain.add(sid)
                try:
                    await self.cancel(sid)
                except ACPError:
                    pass
            raise
        finally:
            session.prompt = None
            session.state = 'unknown' if sid in self._uncertain or self.disconnected else 'idle'
            self._retire_permissions(sid)
            request.cancel()
            retired.cancel()
            await asyncio.gather(request, retired, return_exceptions=True)

    async def close(self):
        for sid in tuple(self.sessions):
            self.retire_session(sid)
        await self._rpc.close()
