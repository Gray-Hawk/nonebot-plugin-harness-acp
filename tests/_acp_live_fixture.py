"""Shared live handler and reopenable ledger fixture for formal regressions."""
from contextlib import closing
import sqlite3
from unittest.mock import patch

from tests._ledger_assertions import list_components
from tests.test_acp_host_handlers import HostHandlerTests, client
from nonebot_plugin_harness_acp import mcp
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.handlers import commands, message_turns as turns

__all__ = ['LiveFixture', 'CallerScope', 'client', 'commands', 'mcp']


class LiveFixture:
    asyncSetUp = HostHandlerTests.asyncSetUp
    _configure = HostHandlerTests._configure
    _run = HostHandlerTests._run

    async def asyncTearDown(self):
        self.http.assert_not_called()

    def fresh_session(self):
        from nonebot_plugin_harness_acp.core.acp import candidate, host
        s = SessionManager()
        s.bind_delivery_ledger(self.tracker)
        for module in (turns, commands, candidate, host):
            self.stack.enter_context(patch.object(module, 'session_manager', s))
        return s

    def rows(self, run_id):
        with closing(sqlite3.connect(self.db)) as db:
            d = db.execute('SELECT expected_state FROM delivery_ledger WHERE delivery_id=?',(run_id,)).fetchone()
        reopened = DeliveryLedger(self.db)
        try:
            c = {r['component_id']:(r['state'],r['attempt_count'],r['msg_ids']) for r in list_components(reopened, run_id)}
        finally:
            reopened.close()
        return d[0], c
