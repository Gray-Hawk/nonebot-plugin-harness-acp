"""Read-only assertions over the persisted delivery schema."""
import json


def list_components(ledger, run_id):
    rows = ledger._conn.execute('SELECT * FROM outbound_components WHERE delivery_id=? ORDER BY rowid', (run_id,))
    return [dict(row) | {'msg_ids': json.loads(row['msg_ids_json'] or '[]')} for row in rows]


def latest_delivery(ledger, source_event_id):
    row = ledger._conn.execute('SELECT delivery_id FROM delivery_ledger WHERE source_event_id=? '
                               'ORDER BY delivery_seq DESC LIMIT 1', (source_event_id,)).fetchone()
    return ledger.get_delivery(row[0]) if row else None
