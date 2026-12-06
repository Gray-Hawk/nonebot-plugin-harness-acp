"""Real sessions and SQLite share one idle eligibility and one dispatch per tick."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.chat_config import idle_actions_enabled, parse_chat_config
from nonebot_plugin_harness_acp.core.inflight import InflightRegistry, make_inflight_key
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore
from nonebot_plugin_harness_acp.tasks import idle_actions as idle

GROUP = ('qq', False, '', '7')
PRIVATE = ('qq', True, '42', None)


class IdleScannerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.db = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'sessions.db'
        store = SessionKeyStore(self.db)
        self.addCleanup(store.close)
        self.sessions = SessionManager()
        self.sessions.bind_store(store)
        self.inflight = InflightRegistry()
        self.leases = SimpleNamespace(lease_count=lambda *_: 0)
        self.transport = SimpleNamespace(idle_acp=AsyncMock(), clear_acp_session=AsyncMock(return_value=True))
        self.cfg = parse_chat_config(dict(session_idle_reset_sec=100, session_auto_compress_sec=100,
                                          session_cache_keepalive_sec=100))

    def scanner(self):
        self.assertTrue(hasattr(idle.IdleActionScanner, 'register_action'))
        return idle.IdleActionScanner(manager=self.sessions, config_loader=lambda: self.cfg, now=lambda: 200,
                                      inflight=self.inflight, active_sessions=self.leases, client=self.transport)

    def seed(self, route=PRIVATE):
        key = self.sessions.get_session_key(*route)
        self.sessions.mark_activity(*route, now=100)
        internal = 'qq+private+42' if route == PRIVATE else 'qq+group+7'
        return internal, key

    async def test_clear_strict_and_priority(self):
        internal, key = self.seed()
        scanner = self.scanner()
        self.assertEqual([r.action for r in await scanner.sweep(201)], ['clear'])
        self.assertNotEqual(self.sessions.current_session_key(internal), key)
        self.assertFalse(self.sessions.is_idle_armed(internal))
        self.transport.idle_acp.assert_not_awaited()
        self.transport.clear_acp_session.assert_awaited_once_with(key, cancel=False)

    async def test_compress_at_exact_threshold_disarms_after_success(self):
        internal, _ = self.seed()
        scanner = self.scanner()
        self.assertEqual([r.action for r in await scanner.sweep(200)], ['compress'])
        self.assertFalse(self.sessions.is_idle_armed(internal))
        self.assertEqual(self.transport.idle_acp.await_args.kwargs['action'], 'compress')
        self.assertEqual(await scanner.sweep(500), [])

    async def test_pause_and_exempt_only_clear(self):
        for exempt, paused in [(False, True), (True, False)]:
            with self.subTest(exempt=exempt):
                internal, _ = self.seed()
                self.sessions.set_idle_paused(*PRIVATE, paused, now=100)
                self.cfg = parse_chat_config(dict(session_idle_reset_sec=1, session_auto_compress_sec=100,
                    session_cache_keepalive_sec=50, session_idle_reset_exempt=['private:42'] if exempt else []))
                self.assertEqual([r.action for r in await self.scanner().sweep(200)], ['compress'])
                self.assertFalse(self.sessions.is_idle_armed(internal))
                self.seed()
                self.cfg = parse_chat_config(dict(session_idle_reset_sec=1, session_cache_keepalive_sec=50,
                    session_idle_reset_exempt=['private:42'] if exempt else []))
                self.assertEqual([r.action for r in await self.scanner().sweep(200)], ['keepalive'])

    async def test_keepalive_persists_separate_clock_and_is_hot_reloadable(self):
        internal, _ = self.seed()
        self.cfg = parse_chat_config({})
        scanner = self.scanner()
        self.assertEqual(await scanner.sweep(200), [])
        self.cfg = parse_chat_config({'session_cache_keepalive_sec': 100})
        self.assertEqual([r.action for r in await scanner.sweep(200)], ['keepalive'])
        self.assertEqual(await scanner.sweep(299), [])
        self.assertEqual([r.action for r in await scanner.sweep(300)], ['keepalive'])
        reopened = SessionKeyStore(self.db)
        try:
            self.assertEqual(reopened.load_idle_states()[internal], (100, True, 300))
        finally:
            reopened.close()

    async def test_custom_action_shares_priorities_cooldown_and_guards(self):
        private, _ = self.seed()
        group, _ = self.seed(GROUP)
        self.cfg = parse_chat_config(dict(session_cache_keepalive_sec=100, proactive_interval_sec=5))
        scanner = self.scanner()
        calls = []
        parked, release = asyncio.Event(), asyncio.Event()

        async def custom(ctx):
            calls.append(ctx.internal_id)
            if ctx.internal_id == private and calls.count(private) == 1:
                parked.set()
                await release.wait()
                raise RuntimeError('synthetic custom action failure')
            return True

        scanner.register_action(idle.IdleActionSpec('custom', 250, lambda cfg: cfg.proactive_interval_sec,
            lambda ctx: True, custom, lambda ctx: None))
        self.assertTrue(idle_actions_enabled(parse_chat_config({'proactive_interval_sec': 5}), scanner=scanner))
        self.assertEqual([a.name for a in scanner.registered_actions()], ['clear', 'compress', 'custom', 'keepalive'])
        group_key = make_inflight_key(*GROUP)
        self.inflight.try_enter(group_key, SimpleNamespace(delivery_generation=0),
                                is_direct=True, original_msg_id=None, now_ms=100000)
        sweep = asyncio.create_task(scanner.sweep(200))
        try:
            await asyncio.wait_for(parked.wait(), 1)
            self.assertEqual(await scanner.sweep(200), [])
        finally:
            release.set()
        self.assertEqual([r.action for r in await sweep], ['custom'])
        self.inflight.exit(group_key)
        self.leases.lease_count = lambda *_: 1
        self.assertEqual([r.action for r in await scanner.sweep(201)], ['keepalive'])
        self.leases.lease_count = lambda *_: 0
        self.assertEqual([r.action for r in await scanner.sweep(499)], ['keepalive', 'custom'])
        self.assertEqual([r.action for r in await scanner.sweep(500)], ['custom', 'custom'])
        self.assertEqual(calls, [private, group, private, group])

    async def test_keepalive_with_clear_in_flight_cannot_mark_new_key(self):
        internal, old = self.seed()
        self.cfg = parse_chat_config(dict(session_cache_keepalive_sec=100))
        scanner = self.scanner()

        async def clear_during_turn(**kwargs):
            self.sessions.clear_internal(internal, now=200)
            self.sessions.mark_activity(*PRIVATE, now=205)

        self.transport.idle_acp.side_effect = clear_during_turn
        await scanner.sweep(200)
        self.assertNotEqual(self.sessions.current_session_key(internal), old)
        self.assertEqual(self.sessions.keepalive_last(internal), 0)
