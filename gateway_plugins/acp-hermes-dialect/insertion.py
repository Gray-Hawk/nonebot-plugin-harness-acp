"""The official ``pre_llm_call`` insertion seam for standard ACP v2 prompts.

A standard ``session/prompt`` may only answer ``messageId`` once the current user message
has a real durable row. This module supplies that receipt from the one official seam that
runs before turn-start compression and before the model: the plugin's ``pre_llm_call``
hook. It holds no transcript of its own; it calls the agent's native
``_persist_session`` and verifies the row the store actually wrote.

Guard: cancellation and insertion share one lock per prompt (``Insertion.guard``), so
"check cancelled -> persist -> publish inserted -> resolve the prompt" is one critical
section. Whichever side takes the guard first wins:

* cancellation first -> the hook returns the official block directive; the prompt answers
  ``-32800``; no ACP ``user_message`` and no successful ``messageId`` exist;
* insertion first -> the prompt answers the native admission id; a later cancellation only
  stops execution.
"""
import asyncio
import hashlib
import threading
import time

from gateway.session_contract import SessionRef
from persistence.core.errors import PersistenceError

from . import store as persistence
from .rpc import RpcError

#: Keys the dialect adds to the current user row's own ``display_metadata``.
KEY = persistence.KEY
FINGERPRINT = persistence.FINGERPRINT
#: The block message a cancellation-first insertion hands the official hook.
CANCELLED = 'cancelled before the durable insertion'
NOT_INSERTED = 'Prompt not inserted'
#: How long a hook waits for the gateway to promote the claimed turn's real agent.
#: The adopted-agent table is checked first; this bounded wait only covers a gateway that
#: still installs its agent from a 50ms poll task (``_run_agent_track_agent``).
AGENT_PROMOTION_TIMEOUT = 3.0
#: How many pre-insertion failures stay readable after their registry entry closed. A turn's
#: terminal reason is read by *every* socket subscribed to the session, while the first reader
#: retires the entry: the reason outlives it by a bounded record instead of a second ledger.
TERMINAL_FAILURES = 64


def fingerprint(text):
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def _observed(future):
    """Mark a settled waiter's exception as retrieved without consuming it for awaiters."""
    if not future.cancelled():
        future.exception()


def pre_submit_refusal(insertion):
    """The guard-protected post-bind check: a cancelled prompt must not submit at all."""
    with insertion.guard:
        if insertion.cancelled and not insertion.inserted:
            return RpcError(-32800, NOT_INSERTED)
    return None


_REGISTRY = None


def registry():
    """The process's single insertion registry (the hook must see every route's prompts)."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = Insertions()
    return _REGISTRY


class Insertion:
    """One ACP prompt waiting for its durable row, plus the guard cancel shares."""

    __slots__ = ('session_id', 'admission_id', 'key', 'digest', 'authority', 'loop', 'waiter',
                 'guard', 'cancelled', 'inserted', 'blocked', 'row_id', 'failure', 'echo', 'owner',
                 'orphaned', 'settled')

    def __init__(self, *, session_id, key, text, authority, loop, owner=None):
        self.session_id = session_id
        self.admission_id = None  # bound once the native admission commits
        self.key = key
        self.digest = fingerprint(text)
        self.authority = authority
        self.loop = loop
        self.waiter = loop.create_future()
        # A prompt whose task ended before it could await (a socket that died, a request that
        # never reached submit) still has to reach a terminal state, and that state must not
        # surface as an unretrieved future. Every awaiter still receives the same exception;
        # this only marks it observed.
        self.waiter.add_done_callback(_observed)
        #: Set once this prompt has published (or finally failed to publish) its
        #: ``user_message``: later events of the same turn must not overtake it.
        self.echo = loop.create_future()
        self.guard = threading.Lock()
        self.cancelled = False
        self.inserted = False
        self.blocked = False  # the official hook already refused this turn
        self.row_id = None
        self.failure = None
        self.owner = owner  # the transport (socket) that opened this prompt
        #: Its socket disconnected. The prompt can no longer answer, so its key must not
        #: look busy to a retry; the hook still blocks (or finishes) the native turn.
        self.orphaned = False
        #: The native turn reached a terminal state before the hook ever saw it (a refusal,
        #: a veto, a lost claim): no hook will run for it, so the entry may go as soon as the
        #: prompt's own reply is on the wire.
        self.settled = False

    def settle_existing(self, message_id):
        """A key inserted before this attempt answers its original message to every waiter.

        The attempt is spent: it never submitted, and no turn can start for it. Settling it
        here is what lets ``publish`` retire the entry instead of keeping it for a stop reason
        that can never arrive (a cancel that won during ``bind_prompt_key`` would otherwise
        leave it in ``_by_session`` forever).
        """
        with self.guard:
            self.admission_id = message_id
            self.settled = True
        self.resolve(message_id)

    def resolve(self, message_id):
        """Resolve the prompt from any thread: the loop owns the future."""
        def done():
            if not self.waiter.done():
                self.waiter.set_result(message_id)
        self.loop.call_soon_threadsafe(done)

    def fail(self, error):
        def done():
            if not self.waiter.done():
                self.waiter.set_exception(error)
        self.loop.call_soon_threadsafe(done)

    def echo_done(self):
        """Release the turn's later events: the reply path is finished with ``user_message``."""
        if not self.echo.done():
            self.echo.set_result(True)


class Insertions:
    """Process-wide registry of prompts awaiting a durable row, keyed by native admission.

    Admission ids are unique, so the hook finds the exact prompt from the current user row's
    ``platform_message_id`` without consulting any second ledger. One instance per process:
    the hook and every route must share it, including across a plugin reload.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._by_admission = {}
        self._by_key = {}
        self._by_session = {}  # session -> {id: insertion}, including prompts not yet admitted
        self._terminal = {}  # admission -> first failure, bounded: see TERMINAL_FAILURES

    # -- prompt side -------------------------------------------------------
    def open(self, *, session_id, key, text, authority, owner=None):
        insertion = Insertion(session_id=session_id, key=key, text=text, authority=authority,
                              loop=asyncio.get_running_loop(), owner=owner)
        with self._lock:
            # Registered before the native submit returns, so a cancel that lands while the
            # admission is still committing still finds this prompt.
            self._by_session.setdefault(session_id, {})[id(insertion)] = insertion
            self._by_key[(session_id, key)] = insertion
        return insertion

    def attach(self, insertion, admission_id, session_id=None):
        """Bind the committed native admission; this is part of the commit, not the caller.

        The commit is shielded, so a caller cancelled by a disconnect can be gone before
        ``submit`` returns. The binding therefore has to land with the commit itself: the
        admission entry is what lets ``pre_llm_call`` find and veto the turn the drain is
        about to run. The disconnect sweep may already have published (and closed) this
        prompt, so the entry is (re)indexed here; the key is never taken back (a retry may
        own it by now) and an already-open echo barrier is never re-armed.
        """
        insertion.admission_id = admission_id
        with self._lock:
            self._by_admission[admission_id] = insertion
            if session_id is not None and session_id != insertion.session_id:
                # The turn was claimed under another (rotated) session: the hook reaches the
                # insertion by admission id, so the session index only feeds cancel scans.
                self._by_session.setdefault(session_id, {})[id(insertion)] = insertion
            if insertion.cancelled and not insertion.inserted:
                # A cancelled key must never look busy to a legal retry, but the hook still
                # needs the admission to block (or finish) the turn it already committed.
                self._drop_key(insertion)

    def _drop_key(self, insertion):
        if self._by_key.get((insertion.session_id, insertion.key)) is insertion:
            del self._by_key[(insertion.session_id, insertion.key)]

    def release_key(self, insertion):
        """This prompt's key no longer identifies pending work: a retry may bind a fresh one.

        The admission entry stays while the turn's own events still need it (stop reason,
        veto), but nothing may await this prompt's waiter through the key again.
        """
        with self._lock:
            self._drop_key(insertion)

    def pending_for_key(self, session_id, key):
        with self._lock:
            insertion = self._by_key.get((session_id, key))
        return None if insertion is None or insertion.orphaned else insertion

    def pending(self, session_id):
        """Snapshot of the session's unsettled prompts."""
        with self._lock:
            return list(self._by_session.get(session_id, {}).values())

    def get(self, admission_id):
        with self._lock:
            return self._by_admission.get(admission_id)

    def drop_settled(self, session_id, settled_ids):
        """Forget cancelled prompts whose admission reached a terminal state without starting.

        Such a turn can never run, so no hook will ever block it: keeping the prompt in the
        registry would only make its key look busy forever. ``settled_ids`` are the admissions
        the native cancel confirmed as settled.
        """
        for insertion in self.pending(session_id):
            if insertion.inserted or insertion.admission_id not in settled_ids:
                continue
            with insertion.guard:
                if insertion.inserted or insertion.admission_id not in settled_ids:
                    continue
                insertion.settled = True
            self.close(insertion)

    def publish(self, insertion):
        """The prompt's reply frame is on the wire (or never will be): open the turn's events.

        This is the single place that releases ``echo``: ``user_message`` and the JSON-RPC
        ``session/prompt`` reply are written by the prompt's own task, so only that task's
        reply path knows the barrier may open. A prompt whose unstarted turn the hook still
        has to block keeps its admission entry; everything else leaves the registry here.
        """
        insertion.echo_done()
        with insertion.guard:
            # A cancelled prompt whose turn has not settled yet must stay reachable: the
            # complete event that follows reads it to report the right stop reason
            # (``cancelled``, not ``error``), and an unstarted turn still has to be blocked by
            # the hook. Everything else — a successful insertion, a turn already settled, or
            # an orphaned turn the hook has already vetoed — leaves the registry here.
            keep = insertion.cancelled and not insertion.settled and insertion.admission_id is not None
            if keep and insertion.orphaned and insertion.blocked:
                keep = False
        if not keep:
            self.close(insertion)

    def retire(self, insertion):
        """The hook finished this turn: drop the entry once its reply path is done too."""
        if insertion.echo.done():
            self.close(insertion)

    def release_owned(self, owner):
        """A socket is gone: its prompts can no longer publish a reply.

        Every prompt the transport opened releases its barrier here, so no event of this
        connection can wait forever; an unstarted turn keeps its admission entry for the
        hook that still has to block it.
        """
        with self._lock:
            pending = [item for entries in self._by_session.values() for item in entries.values()]
        for insertion in pending:
            if insertion.owner is owner and not insertion.echo.done():
                self.publish(insertion)

    def close(self, insertion):
        with self._lock:
            self._remember_terminal(insertion)
            self._by_session.get(insertion.session_id, {}).pop(id(insertion), None)
            if insertion.admission_id is not None and self._by_admission.get(insertion.admission_id) is insertion:
                del self._by_admission[insertion.admission_id]
            self._drop_key(insertion)

    def terminal_failure(self, admission_id):
        """The first failure recorded for a pre-insertion turn that already left the registry.

        Every socket subscribed to the session reads the same ``message.complete``; the first
        reader retires the entry, so the others read the reason from this bounded record.
        """
        with self._lock:
            return self._terminal.get(admission_id)

    def _remember_terminal(self, insertion):
        """Keep a pre-insertion turn's first failure readable after its entry closes.

        The caller holds ``self._lock``. Insertion order is the eviction order, so the record
        never grows past ``TERMINAL_FAILURES`` no matter how many turns fail.
        """
        admission_id = insertion.admission_id
        if admission_id is None or insertion.inserted or insertion.failure is None:
            return
        self._terminal[admission_id] = insertion.failure
        while len(self._terminal) > TERMINAL_FAILURES:
            del self._terminal[next(iter(self._terminal))]

    # -- cancel side ------------------------------------------------------
    def cancel_session(self, session_id, *, owner=None):
        """Cancel every unsettled prompt of *session_id*; returns those that lost the race.

        A prompt whose durable row already exists is insertion-first: the caller only stops
        execution. One that has not inserted yet answers ``-32800`` here and stays in the
        registry, so the official hook still blocks this turn when it starts.

        ``owner`` confines the sweep to one socket's prompts: a second socket attached to the
        same session keeps its own pending work.
        """
        inserted = []
        with self._lock:
            pending = list(self._by_session.get(session_id, {}).values())
        for insertion in pending:
            if owner is not None and insertion.owner is not owner:
                continue
            with insertion.guard:
                if insertion.inserted:
                    inserted.append(insertion)
                    continue
                if insertion.cancelled:
                    if owner is not None:
                        insertion.orphaned = True
                    continue
                insertion.cancelled = True
                if owner is not None:
                    insertion.orphaned = True
            with self._lock:
                self._drop_key(insertion)
            failure = insertion.failure or RpcError(-32800, NOT_INSERTED)
            insertion.failure = failure
            insertion.fail(failure)
        return inserted

    def fail_admission(self, admission_id, code):
        """Fail a prompt whose turn settled without inserting (native refusal, veto, loss).

        The failing waiter comes first: it is what lets ``prompt()`` answer its own error and
        release the event barrier. The entry is dropped only once that reply is published, so
        the barrier never opens before the reply it protects.
        """
        with self._lock:
            insertion = self._by_admission.get(admission_id)
        if insertion is None:
            return
        with insertion.guard:
            if insertion.inserted:
                return
            insertion.cancelled = True
            insertion.settled = True
            failure = RpcError(code, NOT_INSERTED)
            insertion.failure = insertion.failure or failure
            # The first reason wins: a cancellation that already answered this prompt is what
            # ``session/prompt`` replied and what the idle stop reason must report. The waiter
            # gets that same reason, not whatever arrived later.
            failure = insertion.failure
        insertion.fail(failure)
        self.release_key(insertion)
        self.retire(insertion)

    def abandon(self):
        with self._lock:
            pending = {id(item): item for items in self._by_session.values() for item in items.values()}
        for insertion in pending.values():
            insertion.echo_done()
            insertion.fail(RpcError(-32603, NOT_INSERTED))
            self.close(insertion)

    # -- hook side --------------------------------------------------------
    def consume(self, *, session_id, conversation_history, turn_id=None, **_kwargs):
        """The ``pre_llm_call`` body: persist the current prompt, then publish the receipt.

        Returns the official block directive when a cancellation already won, else ``None``.
        Removal of the current prompt's row from the turn is the caller's business: this
        function only ever appends the official block directive.
        """
        supplied = conversation_history
        if not isinstance(supplied, list) or not supplied:
            return None
        current = supplied[-1]
        admission_id = current.get('platform_message_id') if isinstance(current, dict) else None
        if not isinstance(admission_id, str) or not admission_id:
            return None
        insertion = self.get(admission_id)
        if insertion is None:
            return None
        agent = _current_agent(insertion, session_id, turn_id)
        if agent is False or agent is None:
            # This prompt's admission is ours, so this turn is ours: without the matching
            # agent there is no row to verify and no honest way to let the model run.
            return self._refuse(insertion, 'acp insertion refused: turn identity mismatch',
                                RpcError(-32603, NOT_INSERTED))
        with insertion.guard:
            if insertion.inserted:  # a second hook for an already-durable prompt
                return None
            if insertion.cancelled:
                insertion.blocked = True
                blocked = True
            else:
                blocked = False
                metadata = current.get('display_metadata')
                current['display_metadata'] = {
                    **(metadata if isinstance(metadata, dict) else {}),
                    KEY: insertion.key, FINGERPRINT: insertion.digest,
                }
                st = persistence.store(insertion.authority)
                try:
                    agent._persist_session(supplied, supplied[:-1])
                    row_id = _verify(st, insertion, current, metadata, agent)
                except (PersistenceError, OSError, ValueError) as exc:
                    row_id = None
                    insertion.failure = exc
                if row_id is None:
                    insertion.cancelled = True
                    insertion.blocked = True
                    failure = (insertion.failure if isinstance(insertion.failure, RpcError)
                               else RpcError(-32603, NOT_INSERTED))
                    insertion.failure = failure
                    insertion.fail(failure)
                    self.release_key(insertion)
                    return {'action': 'block', 'message': 'acp insertion refused: no durable row'}
                insertion.inserted = True
                insertion.row_id = row_id
        if blocked:
            # The turn must not reach the provider: the official hook vetoes it and the
            # withheld placeholder Hermes stores is not an ACP insertion. The key is free for
            # a retry; the entry stays until the turn's own ``message.complete`` (which reads
            # it for the stop reason) or the disconnect sweep retires it.
            self.release_key(insertion)
            if insertion.orphaned and insertion.echo.done():
                # The socket that opened this prompt is gone and its reply path already
                # published: the veto is the last thing this admission can ever do, so the
                # entry may go now instead of waiting for an event no socket will read. Its
                # stop reason stays readable through ``terminal_failure``.
                self.close(insertion)
            return {'action': 'block', 'message': CANCELLED}
        # The receipt is published: the prompt's task answers ``messageId``, and only after
        # that reply is on the wire does ``publish()`` open the turn's event barrier. Closing
        # here would hide the insertion from ``Preview.event`` and let a delta overtake it.
        insertion.resolve(insertion.admission_id or row_id)
        return None

    def _refuse(self, insertion, message, failure):
        with insertion.guard:
            if insertion.inserted:
                return None
            insertion.cancelled = True
            insertion.blocked = True
            # The first reason wins: a cancellation that already answered this prompt is what
            # ``session/prompt`` replied and what the idle stop reason must report.
            failure = insertion.failure or failure
            insertion.failure = failure
        insertion.fail(failure)
        self.release_key(insertion)
        return {'action': 'block', 'message': message}


def _verify(st, insertion, current, metadata, agent):
    """The row the store actually wrote: markers, exact row, owner and platform id."""
    row_id = current.get('_row_id')
    if not current.get('_db_persisted') or type(row_id) is not int or row_id <= 0:
        return None
    # A pre-compression rotation switches ``agent.session_id`` to the new tip inside
    # ``_persist_session``; the row is then only addressable through that tip.
    session_id = getattr(agent, 'session_id', None) or insertion.session_id
    if not _in_session_scope(insertion, session_id):
        return None
    if st.messages.message_role(session_id, row_id) != 'user':
        return None
    if not st.messages.has_platform_message_id(session_id, insertion.admission_id):
        return None
    owner = metadata.get('gateway_input_owner') if isinstance(metadata, dict) else None
    if isinstance(owner, str) and owner and st.messages.gateway_input_owner_row(session_id, owner) != row_id:
        return None
    return row_id


def _current_agent(insertion, session_id, turn_id):
    """The running turn's agent, from the gateway's own adopted-agent table first.

    ``False`` means a turn is in scope but its identity is not this hook's payload (a
    crossed hook must not write); ``None`` means no agent could be identified at all. The
    caller fails closed for both.

    ``TurnRunner`` calls ``authority.adopt_agent`` synchronously on this thread before the
    model loop, so the adopted table is the real, race-free source. ``turn.agent`` is only
    a fallback for a gateway that promotes it from a poll task; while it still holds the
    claim sentinel this waits for that native promotion (bounded).
    """
    agent = _adopted_agent(insertion, session_id, turn_id)
    if agent is False:
        return False
    if agent is None:
        agent = _polled_agent(insertion, session_id, turn_id)
    if agent is None or agent is False:
        return agent
    # The hook is handed the session the turn was claimed under; the agent it would persist
    # with must be that same session (the ACP session or the physical tip it rotated into).
    # A crossed hook must never write another session's row.
    if not _in_session_scope(insertion, session_id):
        return False
    if getattr(agent, 'session_id', None) != session_id:
        return False
    if turn_id is not None and getattr(agent, '_current_turn_id', None) != turn_id:
        return False
    return agent


def _adopted_agent(insertion, session_id, turn_id):
    """The turn's real agent from the gateway's adopted table.

    The table is keyed by the turn's *owner* id (a local source's chat id, otherwise the
    logical owner), which is not always the session id the hook is handed. The hook's own
    session is therefore looked up directly first; only a miss scans the other entries, and
    that scan tolerates a concurrent adopt/retire resizing the table.
    """
    adopted = getattr(insertion.authority, 'adopted', None)
    if not isinstance(adopted, dict) or not adopted:
        return None
    direct = adopted.get(session_id)
    if direct is None and insertion.session_id != session_id:
        direct = adopted.get(insertion.session_id)
    entries = [direct] if direct is not None else _adopted_snapshot(adopted)
    for entry in entries:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            continue
        agent = entry[1]
        if agent is None:
            continue
        if not _in_session_scope(insertion, getattr(agent, 'session_id', None)):
            continue
        if turn_id is not None and getattr(agent, '_current_turn_id', None) != turn_id:
            return False  # this session's agent belongs to another turn
        return agent
    return None


def _adopted_snapshot(adopted):
    """A stable view of the adopted table, or nothing if it is being rewritten right now."""
    try:
        return list(adopted.values())
    except RuntimeError:  # a concurrent adopt/retire changed the table during the scan
        return []


def _polled_agent(insertion, session_id, turn_id):
    from approval.context import get_current_session_key
    key = get_current_session_key()
    if not key:
        return None
    return _wait_for_agent(insertion.authority.runner, key, session_id, turn_id)


def _wait_for_agent(runner, key, session_id, turn_id):
    from gateway.run import _AGENT_PENDING_SENTINEL
    deadline = time.monotonic() + AGENT_PROMOTION_TIMEOUT
    while True:
        state = _peek_state(runner, key)
        turn = getattr(state, 'turn', None) if state is not None else None
        agent = getattr(turn, 'agent', None)
        if agent is not None and agent is not _AGENT_PENDING_SENTINEL:
            return agent
        if agent is None:  # no claim, no agent: waiting the full budget would only add latency
            return None
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def _peek_state(runner, key):
    """The session state without creating one (1.0 offers ``_peek_session_state``)."""
    peek = getattr(runner, '_peek_session_state', None)
    return peek(key) if peek is not None else runner._session_state(key)


def _in_session_scope(insertion, session_id):
    """Whether *session_id* is the ACP session or the physical tip it rotated into."""
    if session_id == insertion.session_id:
        return True
    if not isinstance(session_id, str) or not session_id:
        return False
    try:
        target = insertion.authority.physical_target(SessionRef(insertion.authority.profile_id, insertion.session_id))
    except Exception:  # a session that is not live yet has no tip to compare against
        return False
    return target == session_id
