"""An operator may cancel only the current ACP foreground for this session."""
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.acp.candidate import Candidate, _Turn


class CancelCurrentTest(IsolatedAsyncioTestCase):
    async def test_only_matched_live_turn_is_cancelled(self):
        c = Candidate('ws://127.0.0.1:1/acp', '/', 1, '')
        wire = SimpleNamespace(disconnected=False, cancel=AsyncMock())
        c._client = wire
        c._session_ids.update({'local': 'native', 'unrelated': 'other'})
        turn = _Turn(None, None)
        c._turns['native'] = turn
        self.assertFalse(await c.cancel_current('unrelated'))
        self.assertFalse(await c.cancel_current('local'))
        turn.foreground.active = True
        turn.matched = turn.foreground
        self.assertTrue(await c.cancel_current('local'))
        turn.done.set()
        self.assertFalse(await c.cancel_current('local'))
        wire.cancel.assert_awaited_once_with('native')
