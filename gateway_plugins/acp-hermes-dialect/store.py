"""Hermes 1.0 persistence for the dialect: one store handle, dict-shaped rows.

Everything the dialect reads or writes about sessions, admissions and transcripts goes
through :func:`store`, the storage interface handle the authority was built with
(``gateway.session_persistence.authority_persistence``). Rows keep the dict shape the
dialect's wire projection already spoke, produced by the native converters
(``gateway.session_authority.admission_row`` and ``SessionRecord.as_session_row``), so a
single shape is used throughout the plugin.
"""
from agent.message_metadata import WITHHELD_PROMPT
from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView
from persistence.core.errors import PersistenceError

#: Keys the dialect writes into the current user row's own ``display_metadata``. They are the
#: proof an insertion is this prompt's: a native veto placeholder reuses the platform id.
KEY = 'acp_prompt_key'
FINGERPRINT = 'acp_prompt_fingerprint'


def store(authority):
    """*authority*'s storage interface handle."""
    return authority_persistence(authority)


def admission(st, admission_id):
    """The admission row (live row, else its terminal tombstone) or ``None``."""
    return admission_row(st.admissions.get(admission_id=admission_id))


def admissions(st, session_id, *, pending_only=True):
    """The session's admission rows in ``seq`` order."""
    return [admission_row(row) for row in st.admissions.list(session_id=session_id, pending_only=pending_only)]


def find_admission(st, *, principal_id, session_id, request_id):
    """The live row, else its terminal tombstone, at the exact request identity."""
    rows = st.admissions.match(principal_id=principal_id, session_id=session_id, request_id=request_id,
                               include_retired=True)
    return admission_row(rows[-1]) if rows else None


def session_row(st, session_id):
    """The session row dict, or ``None``."""
    record = st.sessions.get(session_id)
    return record.as_session_row() if record is not None else None


def saved_prompt(st, session_id, key):
    return st.sessions.get_model_config_value(session_id, key)


def transcript(st, session_id, *, include_ancestors=False):
    """The stored transcript rows as dicts, root-to-tip when ``include_ancestors``."""
    rows = st.messages.read_transcript(session_id, TranscriptRead(include_lineage=include_ancestors))
    return [row.as_wire_row() for row in rows]


def conversation(st, session_id, *, include_ancestors=False):
    """The replay projection (OpenAI-shaped dicts) of the stored transcript."""
    return [message.as_openai_message() for message in st.messages.read_conversation(
        session_id, ConversationRequest(include_lineage=include_ancestors))]


def persisted_platform_id(st, session_id, platform_message_id):
    """Whether a durable ``user`` row of the session carries this platform message id."""
    return st.messages.has_platform_message_id(session_id, platform_message_id)


def physical_tip(st, session_id):
    """The live tip of *session_id*: rotation moves the session's rows into a child."""
    try:
        return st.lineage.tip(session_id) or session_id
    except (PersistenceError, KeyError, ValueError):  # not a live session (yet)
        return session_id


def lineage_rows(st, session_id):
    """Every row of the logical session: root to tip, compaction-archived rows included.

    ``ACTIVE`` (the default read) hides exactly the rows a pre-compression retry must still
    find, and the root session hides the rows rotation moved into its child, so the
    idempotency lookup reads the whole lineage from the physical tip. A lineage read of a
    session that is its own tip repeats the root's rows, so rows are deduplicated by id.
    """
    rows = st.messages.read_transcript(
        physical_tip(st, session_id), TranscriptRead(view=TranscriptView.ALL, include_lineage=True))
    seen, unique = set(), []
    for row in rows:
        if row.id in seen:
            continue
        seen.add(row.id)
        unique.append(row)
    return unique


def inserted_prompt_row(st, session_id, key):
    """The dialect's own inserted *user* row for *key* anywhere in the lineage, or ``None``.

    A native ``pre_llm_call`` veto stores a withheld placeholder under the *same* platform
    message id; only a row carrying this prompt's own metadata proves an ACP insertion.
    """
    if not isinstance(key, str) or not key:
        return None
    for row in lineage_rows(st, session_id):
        if row.role != 'user':
            continue
        metadata = row.display_metadata or {}
        if WITHHELD_PROMPT in metadata:  # Hermes' own veto bookkeeping, not an insertion
            continue
        if metadata.get(KEY) == key and isinstance(metadata.get(FINGERPRINT), str):
            return row
    return None


def admission_inserted(st, session_id, admission_id):
    """Whether *admission_id* committed this dialect's user row (live or archived)."""
    if not isinstance(admission_id, str) or not admission_id:
        return False
    for row in lineage_rows(st, session_id):
        if row.role != 'user' or row.platform_message_id != admission_id:
            continue
        metadata = row.display_metadata or {}
        if WITHHELD_PROMPT not in metadata and metadata.get(KEY) and metadata.get(FINGERPRINT):
            return True
    return False
