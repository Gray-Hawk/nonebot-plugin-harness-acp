"""Passive ACP terminal outcomes and the fail-closed outbound boundary."""
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from tests.test_acp_terminal_delivery import _PassiveHarness
from nonebot_plugin_harness_acp.core.chat_result import ChatResult
from nonebot_plugin_harness_acp.core.reply_sections import decisions_from_text
from nonebot_plugin_harness_acp.handlers import message_turns as turns


class PassiveTurnTextProtocolTests(_PassiveHarness):
    def result(self, raw, **kwargs):
        return ChatResult(raw_text=raw, terminal_decisions=decisions_from_text(raw), run_id='run-e2-p', **kwargs)

    async def test_protocol_failure_is_fail_closed(self):
        result = ChatResult(raw_text='an invalid body', parse_failed=True, parse_failed_reason='text_body_overflow')
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls['send'], [])
        self.assertEqual(calls['settle'], [('failed', 'text_body_overflow')])

    async def test_unobserved_terminal_does_not_send(self):
        result = self.result('§\n应答\n§')
        result.run_id = None
        calls = await self._run(result, tracker=self._tracker())
        self.assertEqual(calls['send'], [])
        self.assertEqual(calls['settle'], [('failed', 'terminal_plan_failed')])

    async def test_legacy_json_inside_a_complete_section_is_sent_verbatim(self):
        body = '{"body":"旧格式","reply_to":"m:1"}'
        calls = await self._run(self.result(f'§\n{body}\n§'), tracker=self._tracker())
        self.assertEqual([entry['text'] for entry in calls['send']], [body])

    async def test_plain_reply_without_standard_control_cannot_trigger_followup(self):
        result = self.result('§\n收到\n§')
        with patch.object(turns, '_fire_continuation', new_callable=AsyncMock) as resume:
            calls = await self._run(result, tracker=self._tracker())
        self.assertEqual([entry['text'] for entry in calls['send']], ['收到'])
        resume.assert_not_awaited()

    async def test_empty_output_stays_silent(self):
        calls = await self._run(self.result(''), tracker=self._tracker())
        self.assertEqual(calls['send'], [])
        self.assertEqual(calls['settle'], [('silent', 'empty_output')])
