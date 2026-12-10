"""Bounded session-scoped approval grants for the ACP bridge.

Authorization stays in Hermes: when a person answers ``session``, the official approval gate
persists the native pattern keys for that session (``approval.gate.approve_session``) and the
gate itself suppresses exactly those rules afterwards. The gate has no time bound and no
per-grant revoke, so this module records the grants a person made through this bridge (the
official ``post_approval_response`` observer carries the pattern keys, the session key and the
chosen scope) and then removes exactly those keys at each rule's own deadline
(``SESSION_ALWAYS_TTL_SECONDS``, 24 h) or when the session ends.

Every rule keeps its own deadline: approving a second rule later never extends the first
one. This module never answers, grants or decides an approval. It is a deadline index over
the gate's own state, not a second permission store; when it cannot revoke the exact keys it
falls back to the gate's own ``clear_session`` so an expired grant can never outlive its
deadline.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

logger = logging.getLogger(__name__)

#: Hard ceiling for a session-scoped ``allow always``. The owner fixed 24 h as the default; it
#: is deliberately a constant (not a user config) so a grant can never be made permanent.
SESSION_ALWAYS_TTL_SECONDS = 24 * 60 * 60

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
#: ACP session ids this bridge created or reattached. Grants for any other session (chat
#: gateways sharing this process) are never touched.
_sessions: set[str] = set()
#: approval route key -> the ACP session id it was first seen serving. A later grant after an
#: in-place compression may carry a different observability session_id but the same route key.
_session_keys: dict[str, str] = {}
#: approval-gate grant key -> {grant_key, session_key, session_ids, rules: {pattern_key: deadline}}
_grants: dict[object, dict] = {}
#: Loop-thread timer handles, one per grant key (armed for that entry's earliest deadline).
_timers: dict[object, asyncio.TimerHandle] = {}


def bind_loop(loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Bind the gateway loop that arms expiry timers (called while the listener is wired)."""
    global _loop
    try:
        _loop = loop or asyncio.get_running_loop()
    except RuntimeError:
        return


def option_name() -> str:
    """The client-visible label: scope and deadline in one standard ``allow_always`` option."""
    ttl = int(SESSION_ALWAYS_TTL_SECONDS)
    if ttl >= 3600 and ttl % 3600 == 0:
        window = f'{ttl // 3600} h'
    elif ttl >= 60 and ttl % 60 == 0:
        window = f'{ttl // 60} min'
    else:
        window = f'{ttl} s'
    return f'Allow for this session (up to {window})'


def track_session(session_id: str) -> None:
    if session_id:
        with _lock:
            _sessions.add(session_id)


def forget_session(session_id: str) -> None:
    if session_id:
        with _lock:
            _sessions.discard(session_id)


def on_approval_response(**kwargs) -> None:
    """Official observer: remember the native rule keys a person granted for this session."""
    if kwargs.get('choice') != 'session':
        return
    session_key = str(kwargs.get('session_key') or '')
    session_id = str(kwargs.get('session_id') or '')
    raw = kwargs.get('pattern_keys') or [kwargs.get('pattern_key')]
    pattern_keys = [key for key in raw if isinstance(key, str) and key]
    if not session_key or not pattern_keys:
        return
    with _lock:
        tracked = (session_key in _sessions or session_key in _session_keys
                   or (bool(session_id) and session_id in _sessions))
    if not tracked:
        return
    try:
        # Resolve the gate's own namespaced store key in the approval thread, where profile
        # routing is bound; the expiry runs on the gateway loop without that context.
        from approval import gate
        grant_key = gate._session_grant_key(session_key)
    except Exception:
        logger.warning('ACP session grant could not be resolved for %s', session_key, exc_info=True)
        return
    deadline = time.monotonic() + SESSION_ALWAYS_TTL_SECONDS
    with _lock:
        entry = _grants.get(grant_key)
        if entry is None:
            entry = {'grant_key': grant_key, 'session_key': session_key,
                     'session_ids': set(), 'rules': {}}
            _grants[grant_key] = entry
        entry['session_ids'].add(session_key)
        if session_id:
            entry['session_ids'].add(session_id)
            _session_keys[session_key] = session_id
        for key in pattern_keys:
            entry['rules'][key] = deadline
        earliest = min(entry['rules'].values())
    logger.info('ACP session grant recorded (session=%s keys=%d ttl=%ss)',
                session_key, len(pattern_keys), int(SESSION_ALWAYS_TTL_SECONDS))
    _arm(grant_key, max(0.0, earliest - time.monotonic()))


def on_session_finalize(session_id: str = '', **_kwargs) -> None:
    """Official observer: the session ended, so its grants end with it."""
    revoke_session(str(session_id or ''))


def revoke_session(session_id: str) -> None:
    """Revoke every recorded grant of *session_id* (explicit close or session end)."""
    if not session_id:
        return
    with _lock:
        _sessions.discard(session_id)
        doomed = [(key, entry) for key, entry in _grants.items()
                  if entry['session_key'] == session_id or session_id in entry['session_ids']]
        for key, _entry in doomed:
            _grants.pop(key, None)
            for alias in _entry['session_ids']:
                _session_keys.pop(alias, None)
    for key, entry in doomed:
        _cancel_timer(key)
        _revoke(entry, set(entry['rules']), reason='session_end')


def deadline_for(session_id: str, pattern_key: str) -> float | None:
    """The absolute deadline of a recorded rule (test seam; no authorization decision)."""
    with _lock:
        for entry in _grants.values():
            if entry['session_key'] == session_id or session_id in entry['session_ids']:
                deadline = entry['rules'].get(pattern_key)
                if deadline is not None:
                    return deadline
    return None


def _arm(grant_key: object, delay: float) -> None:
    loop = _loop
    if loop is None or loop.is_closed():
        # The bridge wires the listener on the gateway loop before any turn can ask, so this is
        # a broken host: say so loudly. The grant is still revoked at session end.
        logger.error('ACP session grant has no gateway loop to expire it (session grant may '
                     'outlive its deadline until the session ends)')
        return
    try:
        loop.call_soon_threadsafe(_schedule, grant_key, delay)
    except RuntimeError:  # loop closed between the check and the call
        logger.error('ACP session grant expiry could not be scheduled: loop closed')


def _schedule(grant_key: object, delay: float) -> None:
    loop = _loop
    if loop is None or loop.is_closed():
        return
    previous = _timers.pop(grant_key, None)
    if previous is not None:
        previous.cancel()
    _timers[grant_key] = loop.call_later(delay, _expire, grant_key)


def _cancel_timer(grant_key: object) -> None:
    loop = _loop
    if loop is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(_timers.pop, grant_key, None)
    except RuntimeError:
        pass


def _expire(grant_key: object) -> None:
    _timers.pop(grant_key, None)
    now = time.monotonic()
    with _lock:
        entry = _grants.get(grant_key)
        if entry is None:
            return
        due = {key for key, deadline in entry['rules'].items() if deadline <= now}
        if not due:
            # A later grant for the same session re-armed the timer; keep the entry.
            next_deadline = min(entry['rules'].values())
            _arm(grant_key, max(0.0, next_deadline - now))
            return
        for key in due:
            entry['rules'].pop(key, None)
        if not entry['rules']:
            _grants.pop(grant_key, None)
    _revoke(entry, due, reason='deadline')
    with _lock:
        remaining = _grants.get(grant_key)
        if remaining is not None:
            next_deadline = min(remaining['rules'].values())
        else:
            next_deadline = None
    if next_deadline is not None:
        _arm(grant_key, max(0.0, next_deadline - time.monotonic()))


def _revoke(entry: dict, keys: set[str], *, reason: str) -> None:
    """Remove exactly the recorded keys from the gate's session store.

    The fallback is the gate's own ``clear_session``: broader than this grant, but it keeps the
    invariant that an expired ``allow for session`` never stays in force.
    """
    if not keys:
        return
    session_key = entry['session_key']
    grant_key = entry['grant_key']
    try:
        from approval import gate
        with gate._lock:
            granted = gate._session_approved.get(grant_key)
            if granted is not None:
                granted.difference_update(keys)
                if not granted:
                    gate._session_approved.pop(grant_key, None)
    except Exception:
        logger.warning('Exact session-grant revoke failed for %s; clearing the session store',
                       session_key, exc_info=True)
        try:
            from approval import gate
            gate.clear_session(session_key)
        except Exception:
            logger.error('Session grant for %s could not be revoked (%s)', session_key, reason,
                         exc_info=True)
            return
    logger.info('ACP session grant revoked (session=%s keys=%d reason=%s)',
                session_key, len(keys), reason)


def install(ctx) -> None:
    """Register the two official observer hooks (no-op on a host without hooks)."""
    register = getattr(ctx, 'register_hook', None)
    if not callable(register):
        return
    register('post_approval_response', on_approval_response)
    register('on_session_finalize', on_session_finalize)
