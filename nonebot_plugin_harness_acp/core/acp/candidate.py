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

from ..reply_sections import SectionStreamSplitter
from ..session import ACP_MCP_TOKEN_PREFIX, session_manager
from .content import prompt_blocks
from .contract import HarnessClient, PromptNotSubmitted
from .rpc import ACPDisconnected, ACPError, ACPRequestError, ACPTimeout
from .session import ModelSelectionError, apply_session_model, require_absolute
from .v2 import V2Client, _PromptFingerprints

# 末尾无尾换行但已配平闭合的 § 信封空闲自动刷尾秒数（全适配器统一默认）。
STREAM_IDLE_FLUSH_SEC: float = 1.5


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
    # 终态 RPC 路径（v1 适配器）的“回执前正文”快照：同一轮内复用同一个对象，
    # 宿主才能用 is 比较把工具起点与终点配成一对。
    terminal_view: _Foreground | None = None
    on_tool: Callable[[str, _Foreground, dict], None] | None = None
    on_tool_boundary: Callable[[dict], None] | None = None
    splitter: SectionStreamSplitter | None = None
    session_key: str = ''
    permission_evaluator: Callable[[str, dict], Awaitable[tuple[str, str]]] | None = None
    _idle_flush_handle: asyncio.TimerHandle | None = None
    _stream_v2_msg_id: str | None = None
    _stream_v2_lengths: dict[str, int] = field(default_factory=dict)
    _v2_text_break: bool = False

    def cancel_idle_flush(self) -> None:
        handle = self._idle_flush_handle
        if handle is not None:
            self._idle_flush_handle = None
            handle.cancel()

    def _arm_idle_flush(self) -> None:
        self.cancel_idle_flush()
        if (self.splitter is None or self.done.is_set() or self.retired
                or not self.splitter.has_flushable_tail()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = max(0.0, float(STREAM_IDLE_FLUSH_SEC))
        self._idle_flush_handle = loop.call_later(delay, self._fire_idle_flush)

    def _fire_idle_flush(self) -> None:
        self._idle_flush_handle = None
        if self.done.is_set() or self.retired or self.foreground_conflicts:
            return
        self.stream_flush_tail()

    def stream_feed(self, text: str) -> None:
        if self.splitter is None or not text:
            return
        self.cancel_idle_flush()
        self.splitter.feed(text)
        self._arm_idle_flush()

    def stream_flush_tail(self) -> None:
        if self.splitter is None:
            return
        self.cancel_idle_flush()
        self.splitter.flush_tail()

    def stream_reset_segment(self) -> None:
        if self.splitter is None:
            return
        self.cancel_idle_flush()
        self.splitter.reset_segment()

    def stream_finalize(self) -> None:
        self.cancel_idle_flush()
        if self.splitter is not None:
            self.splitter.finalize()

    def _sync_v2_message(self, target: _Foreground, message_id: str) -> None:
        if self.splitter is None or message_id not in target.messages:
            return
        full = ''.join(
            block['text'] for block in target.messages[message_id]
            if isinstance(block, dict) and block.get('type') == 'text'
            and isinstance(block.get('text'), str)
        )
        prev = self._stream_v2_lengths.get(message_id, 0)
        if len(full) <= prev:
            return
        if self._stream_v2_msg_id is not None and self._stream_v2_msg_id != message_id:
            self.stream_reset_segment()
        self._stream_v2_msg_id = message_id
        self._stream_v2_lengths[message_id] = len(full)
        self.stream_feed(full[prev:])

    def sync_v2_foreground(self, target: _Foreground | None) -> None:
        if self.splitter is None or target is None:
            return
        for message_id in tuple(target.messages):
            self._sync_v2_message(target, message_id)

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
        elif self.matched is self.foreground and not self.foreground_conflicts:
            self.sync_v2_foreground(self.foreground)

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
        if kind in ('tool_call', 'tool_call_update', 'agent_thought_chunk') and foreground.messages:
            self._v2_text_break = True
        if kind in ('user_message', 'user_message_chunk'):
            if foreground.messages:
                self._v2_text_break = True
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
                if self._v2_text_break:
                    self._v2_text_break = False
                    incoming = content.get('text') if content.get('type') == 'text' else None
                    if isinstance(incoming, str) and incoming and not incoming.startswith(('\n', '\r')):
                        last_text = next(
                            (b['text'] for b in reversed(blocks)
                             if isinstance(b, dict) and b.get('type') == 'text' and isinstance(b.get('text'), str) and b['text']),
                            '',
                        )
                        if last_text and not last_text.endswith(('\n', '\r')):
                            blocks.append({'type': 'text', 'text': '\n'})
                blocks.append(content)
            elif kind == 'agent_message' and 'content' in event:
                self._v2_text_break = False
                target.messages[message_id] = content if isinstance(content, list) else []
            if target is not foreground:
                return  # A patch to a completed interval is not live activity.
            if (self.splitter is not None and not self.done.is_set()
                    and not self.foreground_conflicts and self.matched is foreground):
                self._sync_v2_message(foreground, message_id)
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
    session_key: str = ''
    layered_choices: bool = False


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
    operation = (
        plain(command.get('command'))
        or plain(command.get('CommandLine'))
        or plain(command.get('command_line'))
    )
    cwd = plain(command.get('cwd')) or plain(command.get('Cwd'))
    locations = tool.get('locations')
    paths = ([plain(item.get('path')) for item in locations if isinstance(item, dict)]
             if isinstance(locations, list) else [])
    extra_paths = [
        plain(raw_input.get(key))
        for key in ('path', 'Path', 'file_path', 'FilePath', 'TargetFile', 'target_file')
    ]
    paths = list(dict.fromkeys(p for p in [*extra_paths, *paths] if p))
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

    def __init__(self, url: str, cwd: str, timeout: float, bearer: str, *, connect=None, standard_connect=None,
                 model: str = '') -> None:
        if connect is None:
            require_absolute(cwd)
        self.url, self.cwd, self.timeout, self._bearer = url, cwd, timeout, bearer
        self._model = (model or '').strip()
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
                # 旧连接已被替换：它名下的 NB MCP 凭据必须立即失效，不能等到下一次聊天。
                self._revoke_all_attachments()
                await self._client.close()
                self._client = None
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
                # 适配器可选挂同一个吊销回调（只对声明了该属性的适配器生效）。
                if hasattr(client, 'on_attachment_retired'):
                    setattr(client, 'on_attachment_retired', self._attachment_retired)
            self._client = client
            return client

    def _revoke_all_attachments(self) -> None:
        """把一个已被替换／销毁的连接名下所有活动凭据一起吊销。"""
        for sid in list(self._mcp_credentials):
            self._attachment_retired(sid)

    def _remember_acp_session(self, session_key: str, client) -> None:
        """把 NB 会话 → 上游会话的绑定写回唯一的持久映射（只存 id 与提示词哈希）。"""
        if not getattr(client, 'persists_acp_session', False):
            return
        sid = self._session_ids.get(session_key)
        if not sid:
            return
        live = sid
        reader = getattr(client, 'live_session_id', None)
        if callable(reader):
            live = str(reader(sid) or sid)
        digest = ''
        reader = getattr(client, 'system_prompt_digest', None)
        if callable(reader):
            digest = str(reader(sid) or '')
        session_manager.bind_acp_session(session_key, str(live), digest)

    def _live_session_for(self, sid: str):
        """适配器此刻是否仍持有这个 sid 的活会话。

        旧代关闭（``/clear``、断线、半建会话回收）之后，迟到的 ``tool_call``／
        ``tool_call_update`` 不得再触达任何回调；返回 None 即表示该轮已不属于活代。
        """
        wire = self._client
        sessions = getattr(wire, 'sessions', None) if wire is not None else None
        return sessions.get(sid) if isinstance(sessions, dict) else None

    @staticmethod
    async def _discard_new_session(client, sid: str) -> bool:
        """回收一次刚建出来、但已不属于活代的空白上游会话（同一 stdio 会话，不发新协议）。

        返回 ``False`` 表示对端**没有确认关闭**（未广告 close／拒绝／超时）：调用方
        必须把 ``lifetime.new_unconfirmed`` 置真，`/clear` 才能如实回答“分离未确认”。
        本地表已在 ``close_session`` 的 ``finally`` 里清掉不等于对端已确认。
        """
        try:
            closer = getattr(client, 'close_session', None)
            if callable(closer):
                await closer(sid)
                return True
            forget = getattr(client, 'forget_session', None)
            if callable(forget):
                forget(sid)
            return True
        except (ACPError, OSError, TimeoutError) as exc:
            logger.warning(f'[ACP] 退役代新会话回收未确认 ({type(exc).__name__})')
            return False

    def _terminal_foreground(self, sid: str, turn: _Turn) -> _Foreground:
        """终态 RPC 路径（v1 适配器）的“回执前正文”快照。

        v1 没有 ``state_update``／foreground 概念；这里只是把适配器**真实已收到**的
        正文交给宿主既有的前缀校验，不伪造 messageId、不构造执行结果。同一轮内复用
        同一个对象：宿主用 ``is`` 把工具起点与终点配成一对；但每次调用都按当前已
        收到的正文刷新内容——否则轮内第一个工具（真机几乎总是先读工具再分段回复）
        会把前缀冻结成空串，之后所有控制都绑错消息段。
        """
        view = turn.terminal_view
        if view is None:
            view = turn.terminal_view = _Foreground()
        wire = self._client
        reader = getattr(wire, 'turn_text', None) if wire is not None else None
        body = reader(sid) if callable(reader) else ''
        if isinstance(body, str) and body:
            view.messages['live'] = [{'type': 'text', 'text': body}]
        else:
            view.messages = {}
        return view

    def _update(self, sid: str, event: dict) -> None:
        turn = self._turns.get(sid)
        if turn is not None and turn.retired:
            return
        kind = event.get('sessionUpdate')
        if (turn is not None and not turn.done.is_set() and not turn.foreground_conflicts
                and (kind == 'tool_call' or (kind == 'tool_call_update' and event.get('status') == 'in_progress'))):
            # 工具边界（含 tool_call_update in_progress 控制工具）先刷出无尾换行的完整 § 信封，
            # 确保工具前正文在控制快照／批次切换之前同步落位。
            turn.stream_flush_tail()
        if (kind in ('tool_call', 'tool_call_update')
                and isinstance(tool_id := event.get('toolCallId'), str)
                and turn is not None and turn.on_tool is not None
                # 终态 RPC 路径（v1 适配器）没有 state_update：本轮由活的 prompt RPC 拥有，
                # 与 v2 的 foreground.active 等价；两条路径都要求仍未收尾、无冲突。
                and (turn.terminal_rpc or turn.matched is turn.foreground and turn.foreground.active)
                and not turn.foreground_conflicts and not turn.done.is_set()
                and (credential := self._mcp_credentials.get(sid)) is not None
                and session_manager.resolve_acp_mcp(credential.token) is credential
                and (session := self._live_session_for(sid)) is not None
                and ('toolCallId', tool_id) not in session.background_permission_ids):
            foreground = turn.foreground if not turn.terminal_rpc else self._terminal_foreground(sid, turn)
            turn.on_tool(sid, foreground, event)
        if (kind == 'tool_call' and turn is not None and turn.on_tool_boundary is not None
                and not turn.done.is_set() and not turn.foreground_conflicts):
            turn.on_tool_boundary(event)
        if turn is not None and turn.terminal_rpc:
            if not turn.done.is_set() and not turn.retired:
                if kind in ('agent_message_chunk', 'agent_message'):
                    content = event.get('content')
                    if isinstance(content, dict) and content.get('type') == 'text' and isinstance(content.get('text'), str):
                        turn.stream_feed(content['text'])
                elif kind == 'user_message_chunk':
                    turn.stream_reset_segment()
            if not turn.done.is_set() and turn.activity is not None:
                turn.activity()
            return
        first_agent_message = False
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

        layered = False
        notice_choices = list(choices)
        if parse_form is None and turn.permission_evaluator is not None:
            action, reason = await turn.permission_evaluator(preview, params)
            # 评估期间回合可能已结束或换代，二次确认回合仍有效。
            if (self._turns.get(sid) is not turn or turn.permission_epoch != epoch
                    or not self._accept_foreground_permission(sid)):
                return None
            if action == 'allow':
                return choices.get('once')
            if action == 'deny':
                return choices.get('deny')
            if reason:
                preview = f'{preview}\n审批说明: {reason}'
            # L3 四档人工选项（NB 内存按 session_key 管 24h 会话记忆，永不向对端传 allow_always）。
            choices.pop('always', None)
            if turn.session_key and 'once' in choices:
                layered = True
                notice_choices = ['once', 'session', 'deny', 'deny_all']

        # One local correlation token, not an upstream execution ID on the wire.
        token = f'acp-{uuid.uuid4().hex}'
        answer: asyncio.Future[str | dict | None] = asyncio.get_running_loop().create_future()
        pending = self._permissions[token] = _Permission(
            turn, choices, answer, parse_form=parse_form,
            session_key=turn.session_key, layered_choices=layered,
        )
        from ..approvals import _approval_expiry_sec
        notify = turn.approval

        async def publish() -> None:
            if self._permissions.get(token) is not pending:
                return
            await notify({
                'run_id': token, 'request_id': token, 'command': preview,
                'choices': notice_choices,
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
        if pending.layered_choices and choice in ('session', 'deny_all'):
            from ..approval_policy import session_approval_grants
            if choice == 'session':
                if 'once' not in pending.choices:
                    return False, '上游没有提供该审批选项'
                session_approval_grants.grant_session(pending.session_key)
                outcome = pending.choices['once']
            else:
                session_approval_grants.deny_all_session(pending.session_key)
                outcome = pending.choices.get('deny')
            self._finish_permission(token, pending, outcome)
            return True, choice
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
        extension = getattr(wire, 'extension', None)
        caps = getattr(extension, 'capabilities', frozenset())
        native_compact_ext = action == 'compress' and 'native_compact' in caps
        if not isinstance(wire, V2Client) and not native_compact_ext:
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
                supports = getattr(wire, 'supports_native_command', None)
                if callable(supports):
                    native_command = next(
                        (name for name in ('compact', 'compress') if supports(sid, name)),
                        None,
                    )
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
            if native_command and not native_compact_ext and (
                foreground is None
                or 'completed' not in foreground.compactions.values()
                or any(status != 'completed' for status in foreground.compactions.values())
            ):
                raise CandidateRefusal('对端没有确认压缩完成')

        await self.chat(session_key=session_key, content=content, system_prompt=system_prompt,
                        idempotency_key=uuid.uuid4().hex, native_command=native_command,
                        on_completed=completed, turn_context=dynamic)

    async def chat(self, *, session_key: str, content, system_prompt: str,
                   idempotency_key: str, approval_callback=None, activity_callback=None,
                   on_completed=None, recover_compactions=False, native_command=None,
                   issue_mcp=None, on_tool=None, turn_context=None, parent_session=None,
                   on_unit=None, on_tool_boundary=None, permission_evaluator=None) -> tuple[str, list[str]]:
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
                                        turn_context, parent_session, on_unit, on_tool_boundary,
                                        permission_evaluator=permission_evaluator)
            except PromptNotSubmitted as exc:
                raise CandidateRefusal(str(exc)) from None
            finally:
                lifetime.setup_done.set()

    async def _chat(self, session_key: str, blocks: list[dict], system_prompt: str, idempotency_key: str,
                    approval_callback, activity_callback, on_completed, lifetime: _ChatLifetime, recover_compactions,
                    native_command, issue_mcp, on_tool, turn_context, parent_session, on_unit=None,
                    on_tool_boundary=None, *, permission_evaluator=None) -> tuple[str, list[str]]:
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
            advertised = any(
                isinstance(item, dict) and item.get('name') == native_command
                for item in session.available_commands
            )
            if not advertised:
                supports = getattr(client, 'supports_native_command', None)
                if not (callable(supports) and supports(sid, native_command)):
                    raise CandidateRefusal('当前 ACP 会话未声明该原生命令，命令未执行。')
        if parent_session is not None:
            # Reuse the parent's exact setup and credential; never create or resume.
            system_prompt = self._system_prompts[session_key]
        elif not native_command:
            if system_prompt and not client.supports_system_prompt:
                raise CandidateRefusal('候选 ACP Agent 未声明 systemPrompt，未提交消息')
            if sid is None and getattr(client, 'persists_acp_session', False):
                # 真实持久化恢复：只信 session_keys.db 里的绑定，绝不手工造 _session_ids。
                # 恢复出来的 sid 只是候选项——resume 成功后才提交到内存映射。
                binding = session_manager.get_acp_binding(session_key)
                if binding is not None:
                    sid = binding[0]
                    seed = getattr(client, 'remember_system_digest', None)
                    if callable(seed):
                        # 上次已经追加过整份系统提示：把哈希装回去，不再重复 append。
                        seed(sid, binding[1])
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
                    if lifetime.retired:
                        # 建会话 RPC 在途时 /clear 换代：这个新会话属于已退役的代，
                        # 立刻回收——不登记、不写持久绑定、不留凭据与回调。
                        # 对端没有确认关闭时必须如实标记未确认，否则 /clear 会
                        # 在本地表清空后误报“已分离”。
                        if not await self._discard_new_session(client, sid):
                            lifetime.new_unconfirmed = True
                        raise CandidateInterrupted('ACP session retired by Clear')
                    if self._model:
                        try:
                            await apply_session_model(client, sid, self._model)
                        except ModelSelectionError as exc:
                            await self._discard_new_session(client, sid)
                            raise CandidateRefusal(str(exc)) from None
                        except BaseException:
                            await self._discard_new_session(client, sid)
                            raise
                    self._session_ids[session_key] = sid
                    self._remember_acp_session(session_key, client)
                    # 空白新会话：旧水位／下界必须明确归零，下一轮才会重新补全上下文，
                    # 不能一边新建空白会话一边沿用「已推过 N 条」的假设。
                    # 只对本适配器声明了持久绑定的传输生效（标准 v1／v2 行为不变）。
                    if (getattr(client, 'persists_acp_session', False)
                            and session_manager.reset_context_bounds_for_key(session_key)):
                        logger.info('[ACP] 空白新会话已重置推送水位与压缩下界')
                elif needs_setup:
                    # No replacement session on an unknown ID: history cannot be assumed recoverable.
                    previous_sid = sid
                    if recover_compactions and isinstance(client, V2Client) and sid not in client.sessions:
                        resumed = await client.resume_session(sid, self.cwd, system_prompt=system_prompt,
                                                              replay=True, **mcp)
                    else:
                        resumed = await client.resume_session(sid, self.cwd, system_prompt=system_prompt, **mcp)
                    if isinstance(resumed, str) and resumed and resumed != sid:
                        # -32602 重建后适配器换了 live id：Candidate 与持久映射一起跟上。
                        # 旧 sid 的上游会话已被对端确认不存在：它的活凭据与旧水位／下界
                        # 必须同时作废，否则旧 token 会比死会话活得更久、新空白会话还会
                        # 沿用「已推过历史」的假设。
                        self._attachment_retired(previous_sid)
                        session_manager.reset_context_bounds_for_key(
                            session_key, preserve_clear_cutoff=False)
                        sid = resumed
                    if self._model:
                        try:
                            await apply_session_model(client, sid, self._model)
                        except ModelSelectionError as exc:
                            raise CandidateRefusal(str(exc)) from None
                    self._session_ids[session_key] = sid
                    self._remember_acp_session(session_key, client)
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
        splitter = SectionStreamSplitter(on_unit) if on_unit is not None else None
        turn = _Turn(approval_callback, activity_callback, on_tool=on_tool,
                     on_tool_boundary=on_tool_boundary, splitter=splitter,
                     session_key=session_key, permission_evaluator=permission_evaluator)
        self._turns[sid] = turn
        if complete := getattr(client, 'prompt_to_completion', None):
            turn.terminal_rpc = True
            try:
                stop, output = await complete(sid, blocks)
                if turn.retired or stop == 'cancelled':
                    raise CandidateInterrupted('ACP request cancelled')
                if stop != 'end_turn':
                    raise CandidateFailed(None)
                if turn.splitter is not None:
                    turn.stream_finalize()
                    if turn.splitter.tail_flushed and turn.splitter.canonical_text:
                        output = (turn.splitter.canonical_text, output[1])
                if on_completed is not None:
                    on_completed(sid, {'stopReason': stop}, None, None)
                return output
            except ACPRequestError as exc:
                if turn.retired or exc.code == -32800:
                    raise CandidateInterrupted('ACP request cancelled') from None
                raise
            finally:
                turn.cancel_idle_flush()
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
                if turn.splitter is not None:
                    turn.sync_v2_foreground(turn.matched)
                    turn.stream_finalize()
                if on_completed is not None:
                    on_completed(sid, terminal, turn.receipt_id, turn.matched)
                raw_text, images = turn.matched.output()
                if turn.splitter is not None and turn.splitter.canonical_text:
                    return turn.splitter.canonical_text, images
                return raw_text, images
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
            turn.cancel_idle_flush()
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

    async def steer(self, session_key: str, content) -> bool:
        """Live adapter steer, capability-gated; never replays or fabricates a turn.

        Only a transport whose extension explicitly declares ``steer`` is used.
        The adapter must already own a running foreground RPC; otherwise False,
        and the caller falls back to the existing queue path.
        """
        wire = self._client
        sid = self._session_ids.get(session_key)
        if sid is None or wire is None or wire.disconnected:
            return False
        turn = self._turns.get(sid)
        if turn is None or not turn.terminal_rpc or turn.done.is_set() or turn.retired:
            return False
        extension = getattr(wire, 'extension', None)
        if extension is None or 'steer' not in getattr(extension, 'capabilities', frozenset()):
            return False
        try:
            # 与 chat 完全相同的正文块转换：多模态在这里就变成 ACP image 块，
            # 非法结构直接拒绝（零写帧），不把不合规 payload 送上 stdin。
            blocks = prompt_blocks(_content_blocks(content),
                                   {'text', 'image', 'resource_link', 'resource'})
        except ACPError:
            return False
        try:
            return await extension.steer(sid, blocks)
        except (ACPError, OSError, TimeoutError):
            return False

    @staticmethod
    def _can_cancel(turn):
        if turn is not None and turn.terminal_rpc:
            return not (turn.done.is_set() or turn.retired)
        return (turn is not None and not turn.done.is_set() and turn.matched is turn.foreground
                and turn.foreground.active and turn.foreground.terminal is None
                and not turn.foreground_conflicts and turn.observation_gap is None)

    async def clear_session(self, session_key: str, *, cancel: bool) -> bool:
        """Retire one NB binding; never delete the peer's transcript."""
        from ..approval_policy import session_approval_grants
        from .internal_task import aux_session_pool
        session_approval_grants.clear(session_key)
        await aux_session_pool.close_session(f'approval:{session_key}')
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
            # /clear 换代：持久映射里的上游绑定一起作废，旧 sid 不允许被下一代复用。
            session_manager.forget_acp_session(session_key)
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
