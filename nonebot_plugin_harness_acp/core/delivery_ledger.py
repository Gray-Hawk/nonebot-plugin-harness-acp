"""NB-owned delivery intents, generation fences and observed platform receipts.

Only the live chat path can publish a completed plan. Opening the database
never reschedules work and the ledger cannot reconstruct a plan from text.
``run_id`` is retained at the shared outbound call boundary only.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


class StaleGenerationError(RuntimeError):
    """The input predates the scope's clear fence."""


@dataclass(frozen=True)
class ComponentClaim:
    outcome: str
    token: str | None = None


def _domain_scope_key(scope_key: str) -> str:
    from .session import session_domain

    head, sep, rest = str(scope_key or '').partition(':')
    return f'{session_domain(head)}:{rest}' if sep and rest else str(scope_key or '')


def make_scope_key(adapter: str, is_private: bool, user_id: str, group_id: str | None) -> str:
    """Canonical business scope across transports; independent of session generation."""
    route = f'private:{user_id}' if is_private else f'group:{group_id or ""}'
    return _domain_scope_key(f'{adapter}:{route}')


_SCHEMA = '''
CREATE TABLE IF NOT EXISTS delivery_ledger (
    delivery_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    scope_key TEXT NOT NULL,
    session_key TEXT NOT NULL,
    source_event_id TEXT,
    delivery_generation INTEGER NOT NULL,
    transport TEXT NOT NULL CHECK (transport = 'standard'),
    session_id TEXT,
    admission_id TEXT,
    prompt_id TEXT,
    execution_generation INTEGER,
    expected_state TEXT NOT NULL DEFAULT 'observing',
    plan_json TEXT,
    cancel_reason TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_delivery_source ON delivery_ledger(source_event_id, created_at);
CREATE INDEX IF NOT EXISTS idx_delivery_scope ON delivery_ledger(scope_key, delivery_generation);
CREATE TABLE IF NOT EXISTS delivery_sequence (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    last_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS outbound_components (
    delivery_id TEXT NOT NULL REFERENCES delivery_ledger(delivery_id) ON DELETE CASCADE,
    component_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_sha256 TEXT,
    state TEXT NOT NULL DEFAULT 'pending',
    claim_owner TEXT,
    claim_until REAL,
    claim_token TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    msg_ids_json TEXT,
    last_error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (delivery_id, component_id)
);
CREATE TABLE IF NOT EXISTS scope_delivery_fences (
    scope_key TEXT PRIMARY KEY,
    fence_generation INTEGER NOT NULL,
    updated_at REAL NOT NULL
);
'''


class DeliveryLedger:
    """Single-loop SQLite writer; transactions also serialize across connections."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('PRAGMA foreign_keys=ON')
        self._conn.executescript(_SCHEMA)
        with self._transaction():
            # Persist the sequence separately so pruning the newest intent
            # cannot make a later attempt reuse an outbox watermark.
            columns = {row['name'] for row in self._conn.execute('PRAGMA table_info(delivery_ledger)')}
            if 'delivery_seq' not in columns:
                self._conn.execute('ALTER TABLE delivery_ledger ADD COLUMN delivery_seq INTEGER')
                self._conn.execute('UPDATE delivery_ledger SET delivery_seq=rowid')
            self._conn.execute('INSERT OR IGNORE INTO delivery_sequence '
                               'SELECT 1, COALESCE(MAX(delivery_seq), 0) FROM delivery_ledger')
            self._conn.execute('CREATE INDEX IF NOT EXISTS idx_delivery_source_seq '
                               'ON delivery_ledger(source_event_id, delivery_seq)')

    @contextmanager
    def _transaction(self):
        self._conn.execute('BEGIN IMMEDIATE')
        with self._conn:
            yield

    def _fence(self, scope_key):
        row = self._conn.execute('SELECT fence_generation FROM scope_delivery_fences WHERE scope_key=?',
                                 (scope_key,)).fetchone()
        return row[0] if row is not None else 0

    def register_intent(self, *, delivery_id: str, idempotency_key: str, scope_key: str,
                        session_key: str, source_event_id: str | None,
                        delivery_generation: int, transport: str) -> None:
        if transport != 'standard':
            raise ValueError('expected standard ACP transport')
        scope = _domain_scope_key(scope_key)
        now = time.time()
        with self._transaction():
            if delivery_generation < self._fence(scope):
                raise StaleGenerationError('input predates clear fence')
            seq = self._conn.execute('UPDATE delivery_sequence SET last_seq=last_seq+1 '
                                     'WHERE singleton=1 RETURNING last_seq').fetchone()[0]
            self._conn.execute(
                'INSERT INTO delivery_ledger (delivery_id,idempotency_key,scope_key,session_key,source_event_id,'
                'delivery_generation,transport,created_at,updated_at,delivery_seq) VALUES (?,?,?,?,?,?,?,?,?,?)',
                (delivery_id, idempotency_key, scope, session_key, source_event_id, delivery_generation,
                 transport, now, now, seq),
            )

    def append_stream_unit(self, *, delivery_id: str, unit_builder, session_id: str | None = None) -> int:
        """Append one streamed batch unit before turn completion and return its unit index."""
        now = time.time()
        with self._transaction():
            row = self.get_delivery(delivery_id)
            if row is None:
                raise ValueError('no local delivery intent')
            if row['delivery_generation'] < self._fence(row['scope_key']):
                raise StaleGenerationError('delivery fenced while streaming')
            if row['expected_state'] not in ('observing', 'ready'):
                raise ValueError('delivery intent already settled')
            plan = json.loads(row['plan_json']) if row['plan_json'] else {'batch': True, 'units': []}
            if not isinstance(plan, dict) or plan.get('batch') is not True or not isinstance(plan.get('units'), list):
                raise ValueError('existing delivery plan is not a batch plan')
            index = len(plan['units'])
            entry, components = unit_builder(index)
            plan['units'].append(entry)
            self._conn.execute(
                'UPDATE delivery_ledger SET session_id=COALESCE(session_id,?),plan_json=?,'
                'expected_state=\'ready\',updated_at=? WHERE delivery_id=?',
                (session_id, json.dumps(plan, ensure_ascii=False, sort_keys=True), now, delivery_id),
            )
            self._conn.executemany(
                'INSERT INTO outbound_components (delivery_id,component_id,kind,payload_sha256,created_at,updated_at)'
                ' VALUES (?,?,?,?,?,?)',
                ((delivery_id, comp['component_id'], comp['kind'], comp.get('payload_sha256'), now, now)
                 for comp in components),
            )
            return index

    def publish_delivery(self, *, delivery_id: str, session_id: str, admission_id: str | None,
                         prompt_id: str | None, plan: dict | None, components,
                         execution_generation: int | None = None) -> None:
        if not session_id or (plan is None) != (not components):
            raise ValueError('completed observation and matching plan/components required')
        now = time.time()
        with self._transaction():
            row = self.get_delivery(delivery_id)
            if row is None:
                raise ValueError('no local delivery intent')
            if row['delivery_generation'] < self._fence(row['scope_key']):
                raise StaleGenerationError('delivery fenced while observing')
            if row['expected_state'] == 'ready' and row['plan_json']:
                existing = json.loads(row['plan_json'])
                if (not isinstance(existing, dict) or existing.get('batch') is not True
                        or not isinstance(existing.get('units'), list)):
                    raise ValueError('delivery intent already settled')
                existing_units = existing['units']
                if (plan is None or not isinstance(plan, dict) or plan.get('batch') is not True
                        or not isinstance(plan.get('units'), list)
                        or plan['units'][:len(existing_units)] != existing_units):
                    raise ValueError('terminal plan does not extend streamed delivery plan')
                existing_ids = {
                    item['component_id']
                    for item in self._conn.execute(
                        'SELECT component_id FROM outbound_components WHERE delivery_id=?',
                        (delivery_id,),
                    ).fetchall()
                }
                self._conn.execute(
                    'UPDATE delivery_ledger SET session_id=?,admission_id=?,prompt_id=?,execution_generation=?,'
                    'plan_json=?,updated_at=? WHERE delivery_id=?',
                    (session_id, admission_id, prompt_id, execution_generation,
                     json.dumps(plan, ensure_ascii=False, sort_keys=True), now, delivery_id),
                )
                new_components = [comp for comp in components if comp['component_id'] not in existing_ids]
                if new_components:
                    self._conn.executemany(
                        'INSERT INTO outbound_components (delivery_id,component_id,kind,payload_sha256,created_at,updated_at)'
                        ' VALUES (?,?,?,?,?,?)',
                        ((delivery_id, comp['component_id'], comp['kind'], comp.get('payload_sha256'), now, now)
                         for comp in new_components),
                    )
                return
            if row['expected_state'] != 'observing':
                raise ValueError('delivery intent already settled')
            self._conn.execute(
                'UPDATE delivery_ledger SET session_id=?,admission_id=?,prompt_id=?,execution_generation=?,'
                'plan_json=?,expected_state=?,updated_at=? WHERE delivery_id=?',
                (session_id, admission_id, prompt_id, execution_generation,
                 json.dumps(plan, ensure_ascii=False, sort_keys=True) if plan is not None else None,
                 'ready' if plan is not None else 'suppressed', now, delivery_id),
            )
            self._conn.executemany(
                'INSERT INTO outbound_components (delivery_id,component_id,kind,payload_sha256,created_at,updated_at)'
                ' VALUES (?,?,?,?,?,?)',
                ((delivery_id, comp['component_id'], comp['kind'], comp.get('payload_sha256'), now, now)
                 for comp in components),
            )

    def settle_intent(self, delivery_id: str, state: str) -> bool:
        """Settle an observing intent; false if another transition won."""
        if state not in ('unpublished', 'cancelled', 'failed'):
            raise ValueError('invalid unpublished delivery state')
        with self._conn:
            return self._conn.execute('UPDATE delivery_ledger SET expected_state=?,updated_at=?'
                                      ' WHERE delivery_id=? AND expected_state=\'observing\'',
                                      (state, time.time(), delivery_id)).rowcount == 1

    def fence_scope_generation(self, scope_key: str, *, reason='generation_cleared', fence_generation=None):
        scope = _domain_scope_key(scope_key)
        now = time.time()
        with self._transaction():
            if fence_generation is None:
                latest = self._conn.execute('SELECT MAX(delivery_generation) FROM delivery_ledger WHERE scope_key=?',
                                            (scope,)).fetchone()[0]
                fence_generation = max(latest or 0, self._fence(scope)) + 1
            fence = max(self._fence(scope), fence_generation)
            self._conn.execute('INSERT INTO scope_delivery_fences VALUES (?,?,?) ON CONFLICT(scope_key) DO UPDATE'
                               ' SET fence_generation=excluded.fence_generation,updated_at=excluded.updated_at',
                               (scope, fence, now))
            old_ready = ("SELECT delivery_id FROM delivery_ledger WHERE scope_key=? AND delivery_generation<?"
                         " AND expected_state='ready'")
            components = self._conn.execute(
                "UPDATE outbound_components SET state='cancelled',claim_owner=NULL,claim_until=NULL,claim_token=NULL,"
                "last_error=?,updated_at=? WHERE state NOT IN ('sent','not_required','cancelled')"
                f" AND delivery_id IN ({old_ready})", (reason, now, scope, fence),
            ).rowcount
            deliveries = self._conn.execute(
                "UPDATE delivery_ledger SET expected_state='cancelled',cancel_reason=?,updated_at=?"
                " WHERE scope_key=? AND delivery_generation<? AND expected_state IN ('observing','ready')",
                (reason, now, scope, fence),
            ).rowcount
        return {'fence_generation': fence, 'deliveries': deliveries, 'components': components}

    def is_delivery_current(self, run_id: str, *, include_suppressed=False) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM delivery_ledger AS d LEFT JOIN scope_delivery_fences AS f USING(scope_key)"
            " WHERE d.delivery_id=? AND (d.expected_state IN ('ready','terminal')"
            " OR (? AND d.expected_state='suppressed'))"
            " AND d.delivery_generation >= COALESCE(f.fence_generation,0)", (run_id, include_suppressed),
        ).fetchone()
        return row is not None

    @staticmethod
    def _delivery(row):
        return {**dict(row), 'run_id': row['delivery_id']} if row is not None else None

    def get_delivery(self, run_id: str) -> dict | None:
        return self._delivery(self._conn.execute('SELECT * FROM delivery_ledger WHERE delivery_id=?',
                                                 (run_id,)).fetchone())

    def claim_component_attempt(self, *, run_id: str, component_id: str, owner: str, lease_sec=30.0):
        now = time.time()
        with self._transaction():
            row = self.get_component(run_id=run_id, component_id=component_id)
            if row is None:
                raise KeyError(component_id)
            if not self.is_delivery_current(run_id):
                return ComponentClaim('busy')
            if row['state'] in ('sent', 'cancelled', 'not_required'):
                return ComponentClaim('sent')
            if row['state'] == 'failed' and component_id.startswith('primary:'):
                # A primary rejected before platform I/O is settled, not a resend job.
                return ComponentClaim('busy')
            if row['state'] not in ('pending', 'failed'):
                # Even an expired claim could already have reached the platform.
                return ComponentClaim('busy')
            token = uuid4().hex
            self._conn.execute(
                "UPDATE outbound_components SET state='claimed',claim_owner=?,claim_until=?,claim_token=?,"
                'attempt_count=attempt_count+1,updated_at=? WHERE delivery_id=? AND component_id=?',
                (owner, now + max(0.0, lease_sec), token, now, run_id, component_id),
            )
            return ComponentClaim('send', token)

    @staticmethod
    def _component(row) -> dict:
        record = dict(row)
        record['msg_ids'] = json.loads(record.pop('msg_ids_json') or '[]')
        return record

    def get_component(self, *, run_id: str, component_id: str) -> dict | None:
        row = self._conn.execute('SELECT * FROM outbound_components WHERE delivery_id=? AND component_id=?',
                                 (run_id, component_id)).fetchone()
        return self._component(row) if row is not None else None

    def _mark_component(self, run_id, component_id, state, *, msg_ids=None, error=None, token=None):
        sql = ('UPDATE outbound_components SET state=?,msg_ids_json=COALESCE(?,msg_ids_json),last_error=?,'
               'claim_owner=NULL,claim_until=NULL,claim_token=NULL,updated_at=? WHERE delivery_id=? AND component_id=?')
        args = (state, json.dumps(list(msg_ids)) if msg_ids is not None else None,
                str(error)[:300] if error is not None else None, time.time(), run_id, component_id)
        if token is not None:
            sql += " AND state='claimed' AND claim_token=?"
            args += (token,)
        else:
            # History, local validation and explicit suppression are not platform attempts.
            sql += " AND state IN ('pending','failed')"
        with self._conn:
            changed = self._conn.execute(sql, args).rowcount == 1
            if changed and state in ('unknown', 'failed') and component_id.startswith('primary:'):
                history_id = 'history:' + component_id.split(':', 1)[1]
                prefix = 'primary_unconfirmed' if state == 'unknown' else 'primary_failed'
                # No confirmed platform receipt means there is no history entry to write.
                # Settle both in the same transaction, without claiming/retrying either.
                self._conn.execute(
                    "UPDATE outbound_components SET state='not_required',last_error=?,updated_at=?"
                    " WHERE delivery_id=? AND component_id=? AND state='pending'",
                    (f'{prefix}: {str(error)[:300]}', args[3], run_id, history_id),
                )
            return changed

    def mark_component_sent(self, *, run_id, component_id, msg_ids, token=None):
        return self._mark_component(run_id, component_id, 'sent', msg_ids=msg_ids, token=token)

    def mark_component_failed(self, *, run_id, component_id, error, token=None):
        return self._mark_component(run_id, component_id, 'failed', error=error, token=token)

    def mark_component_unknown(self, *, run_id, component_id, error, token=None):
        return self._mark_component(run_id, component_id, 'unknown', error=error, token=token)

    def mark_component_not_required(self, *, run_id, component_id):
        return self._mark_component(run_id, component_id, 'not_required')

    def set_expected_state(self, run_id, expected_state, *, cancel_reason=None):
        with self._transaction():
            changed = self._conn.execute(
                "UPDATE delivery_ledger SET expected_state=?,cancel_reason=?,updated_at=?"
                " WHERE delivery_id=? AND expected_state='ready'",
                (expected_state, cancel_reason, time.time(), run_id),
            ).rowcount == 1
            if changed:
                self._conn.execute(
                    "UPDATE outbound_components SET state='cancelled',claim_owner=NULL,claim_until=NULL,claim_token=NULL,"
                    "last_error=?,updated_at=? WHERE delivery_id=? AND state IN ('pending','failed','claimed')",
                    (cancel_reason, time.time(), run_id),
                )
            return changed

    def mark_delivery_terminal(self, run_id):
        with self._conn:
            self._conn.execute(
                "UPDATE delivery_ledger SET expected_state='terminal',updated_at=? WHERE delivery_id=?"
                " AND expected_state='ready' AND NOT EXISTS (SELECT 1 FROM outbound_components"
                " WHERE delivery_id=? AND state IN ('pending','claimed'))", (time.time(), run_id, run_id),
            )

    def prune_delivery_ledger(self, *, retention_sec, now=None):
        cutoff = (time.time() if now is None else now) - retention_sec
        with self._conn:
            removed = self._conn.execute(
                "DELETE FROM delivery_ledger WHERE updated_at<?"
                " AND expected_state IN ('terminal','silent','suppressed','cancelled','failed','unpublished')"
                " AND NOT EXISTS (SELECT 1 FROM outbound_components AS c WHERE c.delivery_id=delivery_ledger.delivery_id"
                " AND (c.updated_at>=? OR c.state IN ('pending','unknown','claimed')))", (cutoff, cutoff),
            ).rowcount
        return {'deliveries': removed, 'submissions': 0, 'components': 0}

    def close(self) -> None:
        self._conn.close()
