"""Known local rejects and unconfirmed platform sends settle differently."""
import time
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_acp_host_handlers as host
from tests.test_attempt_token_stale_write import land_run
from nonebot_plugin_harness_acp.core import outbound
from nonebot_plugin_harness_acp.core.session import SessionManager


class LocalDeliveryFailureTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = host.HostHandlerTests.asyncSetUp
    _configure = host.HostHandlerTests._configure
    _run = host.HostHandlerTests._run

    async def _run_sections(self, *bodies, platform_error=False):
        sessions = SessionManager()
        sessions.bind_delivery_ledger(self.tracker)
        send = host.commands.alconna.UniMessage.send
        attempts = []

        async def platform_send(msg, **kwargs):
            attempts.append(str(msg))
            if platform_error and str(msg) == bodies[0]:
                raise RuntimeError('fixture lost platform ACK')
            return await send(msg, **kwargs)

        async def script(ws):
            await host.handshake(ws, capabilities={'session': {'systemPrompt': {}}})
            await host.answer(ws, await ws.receive_json(timeout=2), {'sessionId': 's'})
            await host.answer(ws, await ws.receive_json(timeout=2), {'messageId': 'u'})
            await host.update(ws, 's', 'state_update', state='running')
            await host.update(ws, 's', 'agent_message', messageId='a', content=[
                {'type': 'text', 'text': '\n'.join(f'§\n{body}\n§' for body in bodies)},
            ])
            await host.update(ws, 's', 'state_update', state='idle', stopReason='end_turn')
            await host.closed(ws)

        self.bot.call_api = AsyncMock()
        with patch.object(host.turns, 'session_manager', sessions), \
                patch.object(host.commands.alconna.UniMessage, 'send', platform_send), \
                patch.object(outbound, 'sticker_feature_enabled', return_value=True):
            async with host.peer(script) as url:
                self._configure(url)
                try:
                    result = await self._run(is_private=True)
                finally:
                    await host.client.acp_client.close_acp()
        self.bot.call_api.assert_not_awaited()
        self.http.assert_not_called()
        return result.run_id, attempts

    def _assert_closed_components(self, run_id, *, state, error, attempts, prune):
        ledger = host.DeliveryLedger(self.db)
        try:
            self.assertEqual(ledger.get_delivery(run_id)['expected_state'], 'terminal')
            primary = ledger.get_component(run_id=run_id, component_id='primary:0')
            history = ledger.get_component(run_id=run_id, component_id='history:0')
            self.assertEqual((primary['state'], primary['attempt_count'], primary['msg_ids']), (state, attempts, []))
            self.assertIn(error, primary['last_error'])
            self.assertEqual((history['state'], history['attempt_count'], history['msg_ids']), ('not_required', 0, []))
            prefix = 'primary_failed' if state == 'failed' else 'primary_unconfirmed'
            self.assertEqual(history['last_error'], f"{prefix}: {primary['last_error']}")
            claim = ledger.claim_component_attempt(run_id=run_id, component_id='primary:0', owner='reopen', lease_sec=0)
            self.assertEqual((claim.outcome, claim.token), ('busy', None))
            after = ledger.get_component(run_id=run_id, component_id='primary:0')
            self.assertEqual(after, primary)
            self.assertEqual(ledger.prune_delivery_ledger(retention_sec=0, now=time.time() + 1000)['deliveries'], prune)
        finally:
            ledger.close()

    async def test_bad_inline_image_settles_locally_without_blocking_valid_sibling(self):
        run, calls = await self._run_sections('MEDIA:data:image/png;base64,!!!invalid!!!', 'independent valid section')
        self.assertEqual(calls, ['independent valid section'])
        self.assertEqual(self.sent, [('42', 'independent valid section')])
        self._assert_closed_components(run, state='failed', error='no sendable content', attempts=0, prune=1)

    async def test_missing_sticker_is_failed_without_a_platform_attempt(self):
        run, calls = await self._run_sections('表情=fixture_absent_sticker')
        self.assertEqual(calls, [])
        self.assertEqual(self.sent, [])
        self._assert_closed_components(run, state='failed', error='sticker', attempts=0, prune=1)

    async def test_unsupported_sticker_adapter_is_failed_without_a_platform_attempt(self):
        run = 'unsupported-sticker'
        land_run(self.tracker, run_id=run)
        self.bot.call_api = AsyncMock()
        with patch.object(outbound, 'sticker_feature_enabled', return_value=True):
            result = await outbound.send_text_with_media(
                bot=self.bot, target=host.commands.alconna.Target('42', private=True), adapter_name='qq',
                text='表情=fixture_absent_sticker',
                delivery=outbound.DeliveryContext(self.tracker, run, 'primary:0'),
            )
        self.assertFalse(result)
        self.bot.call_api.assert_not_awaited()
        self.assertEqual(self.sent, [])
        self.tracker.mark_delivery_terminal(run)
        self._assert_closed_components(run, state='failed', error='unsupported sticker adapter', attempts=0, prune=1)

    async def test_platform_ack_loss_remains_unknown_without_retry_or_history(self):
        run, calls = await self._run_sections('uncertain platform output', platform_error=True)
        self.assertEqual(calls, ['uncertain platform output'])
        self.assertEqual(self.sent, [])
        self._assert_closed_components(run, state='unknown', error='fixture lost platform ACK', attempts=1, prune=0)
