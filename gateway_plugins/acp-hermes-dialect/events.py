"""Project selected native execution frames without guessing which admission owns them."""
import asyncio
import logging
import sqlite3

from gateway.session_results import admission_result
from persistence.core.errors import AuthorityRefusal, PersistenceError

from . import store as persistence

logger = logging.getLogger(__name__)
PRINCIPAL = 'hermes-acp-dialect'
TOOL_FIELDS = ('tool_id', 'tool_call_id', 'name', 'tool_name', 'context', 'labels')
EVENT_FIELDS = {
    'message.start': (),
    'message.delta': ('text',),
    'message.interim': ('text', 'already_streamed'),
    'tool.start': TOOL_FIELDS,
    'tool.complete': (*TOOL_FIELDS, 'is_error'),
    'submit_control': ('tool_call_id', 'result'),
    'error': ('message', 'text', 'code', 'recoverable', 'error_surface'),
    'approval.request': ('kind', 'prompt_id', 'execution_generation', 'command', 'description', 'choices', 'timeout_s'),
    'approval.settled': ('prompt_id', 'execution_generation'),
    'clarify.request': ('kind', 'prompt_id', 'execution_generation', 'question', 'choices', 'multi_select', 'timeout_s'),
    'clarify.settled': ('prompt_id', 'execution_generation'),
    'message.complete': ('text', 'status', 'outcome', 'warning', 'error_surface', 'failure_reason',
                         'partial', 'recoverable', 'error_retained', 'response_reused', 'turn_exit_reason'),
}


def event_payload(kind, payload, *, standard=False):
    result = {key: payload[key] for key in EVENT_FIELDS[kind] if key in payload}
    if standard and kind == 'tool.complete' and 'result' in payload:
        result['result'] = payload['result']
    if kind == 'approval.request':
        # The standard client gets the native scopes minus the permanent one: a session grant is
        # offered (bounded by session_always), ``always`` never is.
        result['choices'] = [choice for choice in result.get('choices', [])
                             if choice in ('once', 'session', 'deny')]
    return result


def project(db, frames, *, preview, submit_control, standard=False):
    rows = {}
    for frame in frames:
        native = frame['params']
        kind = native.get('type')
        if kind not in EVENT_FIELDS or not (aid := native.get('admission_id')):
            continue
        if kind == 'submit_control' and (not submit_control or type(native.get('execution_generation')) is not int):
            continue
        if aid not in rows:
            rows[aid] = persistence.admission(db, aid)
        row = rows[aid]
        if row is None or row['principal_id'] != PRINCIPAL or row['target_session_id'] != native['session_id']:
            continue
        payload = native.get('payload') or {}
        if not isinstance(payload, dict):
            payload = {}
        settlement = {}
        if kind == 'message.complete':
            # A batch can see a started row for an earlier delta, then a terminal
            # frame published after commit. Read the actual terminal row here.
            if row['status'] != 'terminal':
                row = persistence.admission(db, aid)
                if row is None:
                    continue
            settlement['durableOutcome'] = row['outcome']
            # Gateway's viewer frame is lossy. Recover only flags actually retained by
            # the native settlement for this admission; never infer them from its text.
            result = (admission_result(db, aid, persistence=db) or {}).get('result', {})
            payload = {**{key: result[key] for key in ('partial', 'recoverable', 'error_retained',
                       'turn_exit_reason', 'failure_reason') if key in result and result[key] is not None}, **payload}
        yield {'jsonrpc': '2.0', 'method': '_hermes/event' if preview else 'hermes/event', 'params': {
            'type': kind, 'sessionId': native['session_id'], 'admissionId': aid,
            'requestId': row['request_id'], 'authorityEpoch': native['authority_epoch'],
            'executionGeneration': native.get('execution_generation'), 'replayEpoch': native['replay_epoch'],
            'sequence': native['seq'],
            'payload': event_payload(kind, payload, standard=standard), **settlement,
        }}


class EventTransport:
    """Adapter to native bounded fanout's awaited, generation-checked write seam."""
    event_principal = PRINCIPAL

    def __init__(self, ws):
        self.ws = ws
        self._loop = asyncio.get_running_loop()
        self.lock = asyncio.Lock()
        self.db = None
        self.preview = False
        self.submit_control = False
        self.standard = None

    async def send(self, frame, current=None):
        try:
            async with self.lock:
                if self.ws.closed:
                    return False
                if current is None or current():
                    await asyncio.wait_for(self.ws.send_json(frame), timeout=10)
                return True
        except (OSError, TimeoutError):
            await self.fail(b'dialect send interrupted')
            return False

    async def write_many_if_current_async(self, frames, current):
        if any(frame.get('params', {}).get('type') == 'session.replay_gap' for frame in frames):
            if current is None or current():
                await self.fail(b'native event gap; reconnect and resume')
            return False
        try:
            projected = await asyncio.to_thread(lambda: list(project(
                self.db, frames, preview=self.preview, submit_control=self.submit_control,
                standard=self.standard is not None,
            )))
        except (OSError, sqlite3.Error, AuthorityRefusal, PersistenceError):
            logger.exception('Cannot project native Hermes dialect events')
            await self.fail(b'native event unavailable; reconnect and resume')
            return False
        for frame in projected:
            if self.standard is not None:
                if current is None or current():
                    await self.standard.event(frame['params'])
            elif not await self.send(frame, current):
                return False
        return not self.ws.closed

    async def fail(self, reason):
        await self.ws.close(code=1011, message=reason, drain=False)

    def write(self, frame):
        # The native fanout selects the awaited batch seam above. Direct, synchronous
        # writes (e.g. native catch-up) are not enabled by this dialect.
        return False
