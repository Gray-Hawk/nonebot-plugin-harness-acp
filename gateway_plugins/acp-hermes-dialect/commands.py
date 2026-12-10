"""The standard ACP surface's slash commands: Hermes's live registry, executed by its own route.

Nothing here names a command. The catalogue is rebuilt from the profile's registry on every
``session/new`` / ``session/resume``, and a command is advertised only when Hermes's own
mutation grammar can build an operation for it (``hermes_cli.gateway_mutations`` is the builder
the ACP gateway's ``/compress`` route uses). A backend that declares no routable command
advertises none, and a prompt naming one is refused rather than invented.

Dispatch reuses that same builder and the authority's mutation entry point
(``gateway.session_mutations.mutate_session``): this plugin never interprets a command's
arguments, and never runs a second compaction state machine.
"""
from __future__ import annotations

import asyncio
import uuid

from gateway.session_contract import SessionRef

from . import store as persistence

#: Argument used to ask the mutation grammar whether it serves a command at all. Every
#: operation the grammar knows accepts a plain word; a command that refuses it is simply not
#: advertised (conservative: never claim a capability the probe could not confirm).
PROBE = 'x'


class Unsupported(RuntimeError):
    """The text names no command this surface can execute."""


def _definition(name):
    from hermes_cli.commands import resolve_command
    return resolve_command(name)


def _served(definition):
    """Whether Hermes's own command->mutation grammar serves this registry command."""
    from hermes_cli.gateway_mutations import slash_mutation
    try:
        slash_mutation('/' + definition.name, PROBE)
    except Exception:
        return False
    return True


def route(name, arg):
    """``(definition, operation, payload)`` for a command this surface can run, else ``None``."""
    from hermes_cli.gateway_mutations import slash_mutation
    definition = _definition(name)
    if definition is None or not _served(definition):
        return None
    try:
        operation, payload = slash_mutation('/' + definition.name, arg)
    except Exception:
        return None
    return definition, operation, payload


def parse(text):
    """``(name, arg)`` when *text* addresses a runnable command, else ``None``.

    A leading slash that names no registered or unroutable command (a path such as ``/tmp/x``,
    an unknown word) stays ordinary prompt text, which the caller rejects as before.
    """
    stripped = text.lstrip()
    if not stripped.startswith('/'):
        return None
    parts = stripped.split(None, 1)
    name = parts[0][1:]
    if not name or '/' in name:
        return None
    definition = _definition(name)
    if definition is None or not _served(definition):
        return None
    return name, (parts[1].strip() if len(parts) > 1 else '')


def _entry(name, definition):
    """One ACP v2 ``AvailableCommand``, in the locked schema's shape."""
    entry = {'type': 'command', 'name': name,
             'description': definition.describe() or definition.description}
    hint = (definition.args_hint or '').strip()
    if hint:
        entry['input'] = {'type': 'text', 'hint': hint}
    return entry


def catalogue():
    """The session's advertised commands: every runnable name of the live registry.

    Canonical names and their registered aliases are both real commands, so both are
    advertised; a backend that drops or renames one changes the list on the next negotiation.
    """
    from hermes_cli.commands import COMMAND_REGISTRY
    entries, seen = [], set()
    for definition in COMMAND_REGISTRY:
        if not _served(definition):
            continue
        for name in (definition.name, *definition.aliases):
            if name in seen:
                continue
            seen.add(name)
            entries.append(_entry(name, definition))
    return entries


def reply_text(name, result):
    """The command's human reply, from the official result fields (never a tool payload)."""
    summary = result.get('summary')
    if isinstance(summary, dict):
        text = '\n'.join(filter(None, (summary.get('headline'), summary.get('token_line'),
                                       summary.get('note'))))
        if text.strip():
            return text
    lines = result.get('lines')
    if isinstance(lines, list) and lines:
        return '\n'.join(str(line) for line in lines)
    return f'/{name}: {result.get("status") or "done"}'


def compaction(operation, result):
    """The committed compression Hermes reported, or ``None`` when it committed none.

    A preview, a no-op and a refusal carry a status instead of a committed boundary; only a
    commit names the target it published and the message count it left behind.
    """
    if operation != 'compress' or result.get('status') in ('preview', 'noop'):
        return None
    if not isinstance(result.get('summary'), dict) or 'message_count' not in result:
        return None
    return result


async def execute(native, sid, name, arg):
    """Run one command through Hermes's own mutation route; ``(reply, result)``.

    The caller projects a compaction boundary only when the mutation reports a committed
    compression, so the boundary Hermes reported is the one the client sees.
    """
    from gateway.session_mutations import mutate_session
    found = route(name, arg)
    if found is None:
        raise Unsupported(f'/{name} is not a command this session can run')
    definition, operation, payload = found
    authority, actor = native.connect()
    ref = SessionRef(authority.profile_id, sid)
    st = native.transport.db if native.transport.db is not None else persistence.store(authority)
    row = await asyncio.to_thread(persistence.session_row, st, sid)
    if row is None:
        raise Unsupported(f'/{definition.name}: the session is no longer stored')
    result = await mutate_session(authority, actor, ref, {
        'session_id': sid, 'request_id': uuid.uuid4().hex, 'operation': operation,
        'expected_revision': row['runtime_revision'],
        'expected_generation': row['runtime_generation'], 'payload': payload,
    })
    if not isinstance(result, dict):
        result = {}
    return reply_text(definition.name, result), operation, result
