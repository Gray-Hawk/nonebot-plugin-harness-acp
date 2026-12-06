"""NB delivery facts survive reopen without any HTTP execution state."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tests._ledger_assertions import list_components
from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger, StaleGenerationError


class NativeDeliveryLedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = Path(self.directory.name) / 'delivery_ledger.db'
        self.ledger = DeliveryLedger(self.db)
        self.addCleanup(self.ledger.close)

    def begin(self, delivery_id='d1', generation=1, transport='standard'):
        self.ledger.register_intent(delivery_id=delivery_id, idempotency_key='key-' + delivery_id,
                                    scope_key='qqtpc:group:1', session_key='nb-key',
                                    source_event_id='m:1', delivery_generation=generation, transport=transport)

    def test_non_acp_backend_cannot_create_a_delivery(self):
        with self.assertRaisesRegex(ValueError, 'expected standard ACP transport'):
            self.begin(transport='unsupported')
        self.assertIsNone(self.ledger.get_delivery('d1'))

    def publish(self, delivery_id='d1', components=None):
        self.ledger.publish_delivery(delivery_id=delivery_id, session_id='sid', admission_id='adm',
                                      prompt_id='m:1', plan={'cleaned_text': 'confirmed'},
                                      components=components if components is not None else [
                                          {'component_id': 'primary', 'kind': 'primary'},
                                      ])

    def test_only_confirmed_plan_and_platform_receipt_persist(self):
        self.begin()
        self.assertIsNone(self.ledger.get_delivery('d1')['plan_json'])
        self.publish()
        claim = self.ledger.claim_component_attempt(run_id='d1', component_id='primary', owner='caller')
        self.assertEqual(claim.outcome, 'send')
        self.assertTrue(self.ledger.mark_component_sent(run_id='d1', component_id='primary',
                                                        msg_ids=[123], token=claim.token))
        self.ledger.mark_delivery_terminal('d1')
        reopened = DeliveryLedger(self.db)
        try:
            self.assertEqual(reopened.get_delivery('d1')['expected_state'], 'terminal')
            self.assertEqual(reopened.get_delivery('d1')['admission_id'], 'adm')
            self.assertEqual(list_components(reopened, 'd1')[0]['msg_ids'], [123])
        finally:
            reopened.close()
        with sqlite3.connect(self.db) as conn:
            schema = ' '.join(r[0] for r in conn.execute('SELECT sql FROM sqlite_master WHERE sql IS NOT NULL'))
        for name in ('request_gzip', 'request_sha256', 'target_fingerprint', 'run_submissions', 'active_runs', 'output'):
            self.assertNotIn(name, schema)

    def test_clear_rejects_old_intent_terminal_and_claim_token(self):
        self.begin()
        self.publish()
        claim = self.ledger.claim_component_attempt(run_id='d1', component_id='primary', owner='caller')
        self.begin('d2')
        self.ledger.fence_scope_generation('milky:group:1', fence_generation=2)
        with self.assertRaises(StaleGenerationError):
            self.begin('d3')
        with self.assertRaises(StaleGenerationError):
            self.publish('d2')
        self.assertFalse(self.ledger.mark_component_sent(run_id='d1', component_id='primary',
                                                         msg_ids=[123], token=claim.token))
        self.assertEqual(list_components(self.ledger, 'd1')[0]['state'], 'cancelled')
        self.begin('d4', 2)
        self.publish('d4')
        self.assertTrue(self.ledger.is_delivery_current('d4'))

    def test_invalid_components_do_not_partially_publish_and_cancel_never_publishes(self):
        self.begin()
        with self.assertRaises(KeyError):
            self.publish(components=[{'component_id': 'primary', 'kind': 'primary'}, {'kind': 'file'}])
        self.assertEqual(list_components(self.ledger, 'd1'), [])
        self.assertIsNone(self.ledger.get_delivery('d1')['plan_json'])
        self.ledger.settle_intent('d1', 'cancelled')
        self.assertEqual(self.ledger.get_delivery('d1')['expected_state'], 'cancelled')
        with self.assertRaises(ValueError):
            self.publish()

    def test_expired_claim_is_not_reissued_and_unknown_receipt_is_not_replayed(self):
        self.begin()
        self.publish()
        claim = self.ledger.claim_component_attempt(run_id='d1', component_id='primary', owner='old', lease_sec=0)
        self.assertEqual(claim.outcome, 'send')
        for owner in ('old', 'new'):
            self.assertEqual(self.ledger.claim_component_attempt(run_id='d1', component_id='primary',
                                                                  owner=owner).outcome, 'busy')
        self.ledger.mark_component_unknown(run_id='d1', component_id='primary', error='lost response', token=claim.token)
        self.assertEqual(self.ledger.claim_component_attempt(run_id='d1', component_id='primary',
                                                              owner='new').outcome, 'busy')
        self.assertEqual(list_components(self.ledger, 'd1')[0]['attempt_count'], 1)
