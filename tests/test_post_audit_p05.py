"""Idle commands preserve storage boundaries and restore only authorized schedules."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_acp_host_handlers as fixtures
from nonebot_plugin_harness_acp.core.chat_config import ChatConfig
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore

commands = fixtures.commands
SCOPE = ('onebotv11', True, '42', None)


class IdleCommandTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await fixtures.HostHandlerTests.asyncSetUp(self)
        self.sessions = SessionManager()
        self.session_db = Path(self.stack.enter_context(tempfile.TemporaryDirectory())) / 'keys.sqlite'
        self.store_keys = SessionKeyStore(self.session_db)
        self.stack.callback(self.store_keys.close)
        self.sessions.bind_store(self.store_keys)
        self.sessions.bind_delivery_ledger(self.tracker)
        for mod in (commands, fixtures.turns):
            self.stack.enter_context(patch.object(mod, 'session_manager', self.sessions))

    async def _command(self, name, arg=''):
        target = commands.alconna.Target('42', private=True)
        plaintext = f'{commands._display_cmd(name)} {arg}'.strip()
        event = SimpleNamespace(get_user_id=lambda: '42', get_plaintext=lambda: plaintext)
        with patch.object(commands.alconna, 'get_target', return_value=target), \
             patch.object(commands, 'check_isolation', return_value=True), \
             patch.object(commands, 'get_adapter_name', return_value='onebotv11'), \
             patch.object(commands, '_is_admin', return_value=True):
            await getattr(commands, f'handle_{name}')(self.bot, event, None)
        return self.sent[-1][1]

    async def test_idle_flags_cannot_claim_success_or_change_stored_state(self):
        self.sessions.get_session_key(*SCOPE)
        internal = 'qqtpc+private+42'
        self.sessions.mark_activity(*SCOPE, now=123.0)
        activity_before = self.store_keys.load_idle_states()
        cfg = ChatConfig()
        with patch.object(commands, 'load_chat_config', return_value=cfg):
            delay = await self._command('delay')
            reopen = SessionKeyStore(self.session_db)
            try:
                paused_after_delay = reopen.load_idle_paused()
            finally:
                reopen.close()
            # Seed pre-migration pause state; a dead /resume must leave it alone.
            self.sessions.set_idle_paused(*SCOPE, True)
            resume = await self._command('resume')
            help_text = commands.build_help_text(True, False)
        self.assertNotIn(internal, paused_after_delay)
        self.assertTrue(self.sessions.is_idle_paused(internal))
        self.assertIn(internal, self.store_keys.load_idle_paused())
        self.assertEqual(self.store_keys.load_idle_states(), activity_before)
        for receipt in (delay, resume):
            self.assertIn('未运行', receipt)
        for command in ('/delay', '/resume'):
            self.assertNotIn(command, help_text)

    async def test_enabled_delay_and_resume_are_persisted_without_rearming(self):
        self.sessions.get_session_key(*SCOPE)
        internal = 'qqtpc+private+42'
        self.sessions.disarm_idle(*SCOPE, now=123.0)
        with patch.object(commands, 'load_chat_config', return_value=ChatConfig(session_idle_reset_sec=1)):
            self.assertIn('已暂停', await self._command('delay'))
            self.assertIn(internal, self.store_keys.load_idle_paused())
            self.assertFalse(self.sessions.is_idle_armed(internal))
            self.assertIn('已恢复', await self._command('resume'))
            self.assertNotIn(internal, self.store_keys.load_idle_paused())
            self.assertIn('/delay', commands.build_help_text(True, False))
            self.assertNotIn('/delay', commands.build_help_text(False, False))
            self.assertIn('/resume', commands.build_help_text(False, True))
        self.assertFalse(self.sessions.is_idle_armed(internal))

    async def test_exempt_private_route_does_not_change_pause(self):
        self.sessions.get_session_key(*SCOPE)
        cfg = ChatConfig(session_idle_reset_sec=1, session_idle_reset_exempt={'private:42'})
        with patch.object(commands, 'load_chat_config', return_value=cfg):
            self.assertIn('豁免', await self._command('delay'))
        self.assertEqual(self.store_keys.load_idle_paused(), set())

    async def test_delay_checks_isolation_and_group_permission(self):
        route = ('milky', False, '42', '7')
        self.sessions.get_session_key(*route)
        target = commands.alconna.Target('7', private=False)
        event = SimpleNamespace(get_user_id=lambda: '42')
        matcher = Mock()
        cfg = ChatConfig(session_idle_reset_sec=1)
        with patch.object(commands.alconna, 'get_target', return_value=target), \
             patch.object(commands, 'get_adapter_name', return_value='milky'), \
             patch.object(commands, 'load_chat_config', return_value=cfg), \
             patch.object(commands, 'check_isolation', return_value=False) as allowed, \
             patch.object(commands, '_is_admin', return_value=False) as admin:
            await commands.handle_delay(self.bot, event, matcher)
            matcher.skip.assert_called_once_with()
            self.assertEqual(self.sent, [])
            allowed.return_value = True
            await commands.handle_delay(self.bot, event, matcher)
            self.assertIn('只有管理员', self.sent[-1][1])
            self.assertEqual(self.store_keys.load_idle_paused(), set())
            admin.return_value = True
            await commands.handle_delay(self.bot, event, matcher)
            self.assertEqual(self.store_keys.load_idle_paused(), {'qqtpc+group+7'})
