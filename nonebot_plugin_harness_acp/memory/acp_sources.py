"""Read-only projections into the existing MemoryIngestor, not a transcript ledger."""
from dataclasses import dataclass
from hashlib import sha256
import re
from typing import Callable

from .ingest import IngestError, SummaryPage, SummaryPageItem, structural_filter
from .models import FactSource
from ..core.delivery_ledger import make_scope_key


@dataclass(frozen=True)
class CurrentSource:
    source: object
    current: Callable[[], bool]

    def require_current(self):
        if not self.current():
            raise IngestError('retired_source')
        if inner := getattr(self.source, 'require_current', None):
            inner()

    async def fetch(self, **kwargs):
        self.require_current()
        page = await self.source.fetch(**kwargs)
        self.require_current()
        return page


@dataclass(frozen=True)
class CapturedRows:
    key: str
    rows: tuple[SummaryPageItem, ...]

    async def fetch(self, *, session_key, after_id, limit):
        if session_key != self.key:
            raise IngestError('source_mismatch')
        remaining = [row for row in self.rows if row.row_id > after_id]
        page = tuple(remaining[:limit])
        return SummaryPage(page, len(remaining) > len(page), page[-1].row_id if page else after_id)


def committed_rows(store, key, scope, message_id):
    if store is None or not isinstance(message_id, str) or not re.fullmatch(r'm:[1-9][0-9]{0,18}(?:,[1-9][0-9]{0,18}){0,127}', message_id):
        return None
    ids = sorted(set(map(int, message_id[2:].split(','))))
    if ids[-1] >= 2**63:
        return None
    targets = store.get_message_targets(ids)
    rows = []
    for mid in ids:
        if mid not in targets:
            return None
        adapter, group, user = targets[mid]
        if make_scope_key(adapter, group is None, user, group) != scope:
            return None
        content = store.get_content(mid)
        if content and (body := structural_filter(content).text).strip():
            rows.append(SummaryPageItem(mid, key, f'm:{mid} {body}'))
    return CapturedRows(key, tuple(rows)) if rows else None


def compaction_rows(sid, cid, content):
    # Agent-owned opaque IDs are not numeric cursor positions. Namespace each
    # entity and use a fixed row slot; replay then deduplicates in SQLite.
    identity = sha256(repr((sid, cid)).encode('utf-8', errors='surrogatepass')).hexdigest()
    key = f'acp-v2:{identity}'
    return key, CapturedRows(key, (SummaryPageItem(1, key, content),))


def source_catalog(store, refs, scope):
    """A token printed by the model is not proof that the NB message exists."""
    ids = {int(ref[2:]): ref for ref in refs if re.fullmatch(r'm:[1-9][0-9]{0,18}', ref)}
    ids = {mid: ref for mid, ref in ids.items() if mid < 2**63}
    if store is None or len(ids) > 512:
        return {}
    targets = store.get_message_targets(list(ids))
    catalog = {}
    for mid, (adapter, group, user) in targets.items():
        if make_scope_key(adapter, group is None, user, group) == scope:
            catalog[ids[mid]] = FactSource(message_id=ids[mid], scope=scope)
    return catalog
