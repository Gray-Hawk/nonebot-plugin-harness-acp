"""Attempt-token receipt fencing on the NB delivery ledger."""
from pathlib import Path
import tempfile
import unittest

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.delivery_plan import build_batch_plan


def land_run(tracker, *, run_id):
    tracker.register_intent(delivery_id=run_id, idempotency_key=run_id, scope_key='qqtpc:group:991000001',
                            session_key='fixture', source_event_id=None, delivery_generation=0, transport='standard')
    plan, components = build_batch_plan([{'body': 'fixture'}])
    tracker.publish_delivery(delivery_id=run_id, session_id='fixture', admission_id=None, prompt_id=None,
                             plan=plan, components=components)


class AttemptTokenFenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tracker = DeliveryLedger(Path(tmp.name) / 'delivery.db')
        self.addCleanup(self.tracker.close)

    async def test_stale_failed_write_is_rejected_by_token(self):
        land_run(self.tracker, run_id='fixture')
        identity = {'run_id': 'fixture', 'component_id': 'primary:0'}
        claim = self.tracker.claim_component_attempt(**identity, owner='sender')
        self.assertEqual(claim.outcome, 'send')
        self.assertTrue(self.tracker.mark_component_sent(**identity, msg_ids=['ack'], token=claim.token))
        self.assertFalse(self.tracker.mark_component_failed(**identity, error='late', token=claim.token))
        component = self.tracker.get_component(**identity)
        self.assertEqual((component['state'], component['msg_ids']), ('sent', ['ack']))

    def test_settled_component_claim_returns_no_token(self) -> None:
        """已 sent／他人有效租约都不产生新令牌（没有新尝试）。"""
        land_run(self.tracker, run_id="run-settled")
        self.tracker.mark_component_sent(
            run_id="run-settled", component_id="primary:0", msg_ids=["m1"],
        )
        settled = self.tracker.claim_component_attempt(
            run_id="run-settled", component_id="primary:0", owner="owner-x", lease_sec=30,
        )
        self.assertEqual((settled.outcome, settled.token), ("sent", None))

        land_run(self.tracker, run_id="run-busy")
        self.tracker.claim_component_attempt(
            run_id="run-busy", component_id="primary:0", owner="owner-a", lease_sec=30,
        )
        busy = self.tracker.claim_component_attempt(
            run_id="run-busy", component_id="primary:0", owner="owner-b", lease_sec=30,
        )
        self.assertEqual((busy.outcome, busy.token), ("busy", None))


    def test_tokenless_local_failure_cannot_overwrite_sent(self) -> None:
        """平台调用前的本地失败（白名单拒绝等）不得把已 sent 的事实改回 failed。"""
        land_run(self.tracker, run_id="run-local-fail")
        self.assertTrue(self.tracker.mark_component_sent(
            run_id="run-local-fail", component_id="primary:0", msg_ids=[],
        ))
        land_run(self.tracker, run_id="run-local-retry")
        self.assertFalse(self.tracker.mark_component_failed(
            run_id="run-local-fail", component_id="primary:0", error="whitelist rejected",
        ))
        component = self.tracker.get_component(run_id="run-local-fail", component_id="primary:0")
        self.assertEqual(component["state"], "sent")
        # 未结算的组件仍然记 failed（可修复后重试的既有语义）。
        self.assertTrue(self.tracker.mark_component_failed(
            run_id="run-local-retry", component_id="primary:0", error="whitelist rejected",
        ))
        component = self.tracker.get_component(run_id="run-local-retry", component_id="primary:0")
        self.assertEqual(component["state"], "failed")




if __name__ == "__main__":
    unittest.main()
