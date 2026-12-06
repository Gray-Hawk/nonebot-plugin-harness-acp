"""Local ACP input identity backed by the existing NB message log."""
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..message_buffer import BufferedMessage
    from ..storage.message_store import MessageStore


def message_id(
    store: MessageStore | None,
    rows: Sequence[BufferedMessage],
    *,
    adapter: str,
    group_id: str | None,
    owner_user_id: str | None,
) -> str | None:
    """Verify the whole ordered input batch or return no authority.

    The caller supplies trusted ingress/relay fragments, not history or model
    input. Perception registers the primary key after append commits, and relay
    claims it for that event. A human replay may retain that original key. The
    store checks durable scope and authorship; it does not attest event freshness.
    """
    if store is None or not rows:
        return None

    expected: dict[int, str] = {}
    for row in rows:
        mid = row.id
        if type(mid) is not int or mid <= 0 or mid in expected:
            return None
        if row.is_bot or not row.origin.is_pure_human or not row.user_id:
            return None
        expected[mid] = row.user_id

    try:
        committed = store.committed_human_inputs(
            list(expected), adapter=adapter, group_id=group_id, owner_user_id=owner_user_id,
        )
    except sqlite3.Error:
        return None
    if committed != expected:
        return None

    return "m:" + ",".join(str(mid) for mid in expected)
