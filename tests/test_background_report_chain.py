"""Persistent delivery-ledger regressions."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from tests._ledger_assertions import latest_delivery, list_components
from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger

SESSION = 'acp-qqtpc+group+42-g2'


class NativeDeliveryWatermarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'delivery_ledger.db'

    @staticmethod
    def begin(ledger, delivery_id):
        ledger.register_intent(
            delivery_id=delivery_id, idempotency_key=f'local:{delivery_id}',
            scope_key='qqtpc:group:42', session_key=SESSION, source_event_id='event',
            delivery_generation=0, transport='standard',
        )

    def test_latest_uses_registration_order_and_sequence_survives_prune(self):
        ledger = DeliveryLedger(self.path)
        clock = 'nonebot_plugin_harness_acp.core.delivery_ledger.time.time'
        try:
            with patch(clock, return_value=200):
                self.begin(ledger, 'older')
                ledger.settle_intent('older', 'failed')
            with patch(clock, return_value=100):
                self.begin(ledger, 'latest')
                ledger.settle_intent('latest', 'failed')
            latest = latest_delivery(ledger, 'event')
            self.assertEqual(latest['delivery_id'], 'latest')
            self.assertGreater(latest['delivery_seq'], ledger.get_delivery('older')['delivery_seq'])
            ledger.prune_delivery_ledger(retention_sec=0, now=300)
            self.assertIsNone(latest_delivery(ledger, 'event'))
        finally:
            ledger.close()

        reopened = DeliveryLedger(self.path)
        self.addCleanup(reopened.close)
        self.begin(reopened, 'after-restart')
        self.assertGreater(latest_delivery(reopened, 'event')['delivery_seq'],
                           latest['delivery_seq'])

    def test_existing_ledger_migrates_without_losing_platform_receipt(self):
        ledger = DeliveryLedger(self.path)
        try:
            self.begin(ledger, 'existing')
            ledger.publish_delivery(delivery_id='existing', session_id=SESSION, admission_id=None,
                                    prompt_id=None, plan={'cleaned_text': 'fixture'},
                                    components=[{'component_id': 'primary', 'kind': 'primary'}])
            claim = ledger.claim_component_attempt(run_id='existing', component_id='primary', owner='fixture')
            ledger.mark_component_sent(run_id='existing', component_id='primary',
                                       msg_ids=['platform-message'], token=claim.token)
        finally:
            ledger.close()
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('DROP INDEX idx_delivery_source_seq')
            conn.execute('ALTER TABLE delivery_ledger DROP COLUMN delivery_seq')
            conn.execute('DROP TABLE delivery_sequence')

        reopened = DeliveryLedger(self.path)
        self.addCleanup(reopened.close)
        old = latest_delivery(reopened, 'event')
        self.assertEqual(old['delivery_id'], 'existing')
        self.assertGreater(old['delivery_seq'], 0)
        self.assertEqual(list_components(reopened, 'existing')[0]['msg_ids'], ['platform-message'])
        self.begin(reopened, 'new')
        self.assertGreater(latest_delivery(reopened, 'event')['delivery_seq'],
                           old['delivery_seq'])
