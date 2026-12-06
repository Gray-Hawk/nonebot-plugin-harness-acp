"""Exercise the real hourly job and reopen its SQLite ledger."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp import mcp
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger, StaleGenerationError
from nonebot_plugin_harness_acp.tasks import storage_vacuum


class VacuumLedgerTests(unittest.IsolatedAsyncioTestCase):
    async def test_hourly_prune_preserves_uncertain_claims_and_the_reopened_fence(self):
        db = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'ledger.db'
        ledger = DeliveryLedger(db)
        scope = 'qqtpc:group:9'

        def register(store, name, generation=2):
            store.register_intent(delivery_id=name, idempotency_key=name, scope_key=scope,
                                  session_key='acp-qqtpc+group+9', source_event_id=None,
                                  delivery_generation=generation, transport='standard')

        try:
            ledger.fence_scope_generation(scope, fence_generation=2)
            old = time.time() - 172800
            with patch('nonebot_plugin_harness_acp.core.delivery_ledger.time.time', return_value=old):
                for name in ('ack', 'claimed', 'unknown'):
                    register(ledger, name)
                    ledger.publish_delivery(delivery_id=name, session_id='native', admission_id=None,
                                            prompt_id=name, plan={}, components=[{'component_id':'body','kind':'primary'}])
                    claim = ledger.claim_component_attempt(run_id=name, component_id='body', owner='test')
                    if name == 'ack':
                        ledger.mark_component_sent(run_id=name, component_id='body', msg_ids=['7'], token=claim.token)
                    elif name == 'unknown':
                        ledger.mark_component_unknown(run_id=name, component_id='body', token=claim.token, error='no ack')
                    ledger.mark_delivery_terminal(name)
            register(ledger, 'fresh')
            with patch.multiple(mcp, delivery_ledger=ledger, message_store=None, image_cache=None), \
                 patch.object(storage_vacuum, 'load_misc_config', return_value=SimpleNamespace(
                     storage_message_retention_days=1, storage_message_max_rows=10)):
                scheduler = storage_vacuum.scheduler
                storage_vacuum.register_storage_vacuum()
                try:
                    await scheduler.get_job('acp_storage_vacuum').func()
                finally:
                    scheduler.remove_job('acp_storage_vacuum')
        finally:
            ledger.close()
        reopened = DeliveryLedger(db)
        try:
            self.assertIsNone(reopened.get_delivery('ack'))
            for name in ('claimed', 'unknown'):
                self.assertEqual(reopened.get_component(run_id=name, component_id='body')['state'], name)
            self.assertIsNotNone(reopened.get_delivery('fresh'))
            with self.assertRaises(StaleGenerationError):
                register(reopened, 'old-generation', generation=1)
        finally:
            reopened.close()
