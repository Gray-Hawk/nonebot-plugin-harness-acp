"""ACP-only feedback rules do not start legacy work or lose NB task notes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core import approvals, feedback_rules, task_notes
from nonebot_plugin_harness_acp.core.prompt_builder import build_passive_user_content



class FeedbackRulesTests(unittest.TestCase):
    def test_only_version_two_loads_custom_rules(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(feedback_rules, 'logger') as log:
            root = Path(tmp)
            with patch.multiple(feedback_rules, resolve_custom_dir=lambda: root, _warned=False):
                for header in ('version: 2\n', 'version: 3\n', '', 'version: "2"\n'):
                    (root / 'feedback_rules.yaml').write_text(header +
                        'rules:\n  - {name: custom, action: relay, keywords: [trigger]}\n')
                    names = [rule.name for rule in feedback_rules.load_rules()]
                    self.assertEqual('custom' in names, header == 'version: 2\n')
                self.assertIn('version', str(log.warning.call_args_list))

    def test_retired_actions_are_rejected(self):
        for action in ('confirm', 'bounce'):
            with self.subTest(action=action):
                self.assertIsNone(feedback_rules._parse_rule({
                    'name': action, 'action': action, 'keywords': ['trigger'],
                }))

    def test_envelope_residue_does_not_use_a_chat_parser(self):
        detect = feedback_rules.detect_envelope_residue
        self.assertTrue(detect('... "should_reply": true, "reply_text": "hi"'))
        self.assertFalse(detect('The field "should_reply" is obsolete.'))
        self.assertFalse(detect('```json\n{"should_reply": true}\n```'))


class NoteProjectionTests(unittest.IsolatedAsyncioTestCase):
    def test_anchor_note_gate_does_not_drop_document_notes(self):
        enabled = ('onebotv11', 'group:note-anchor-on')
        disabled = ('onebotv11', 'group:note-anchor-off')
        with patch.multiple(task_notes, _plugin_notes={}, _hint_marks={}):
            for key in (enabled, disabled):
                self.assertTrue(task_notes.push_plugin_note(key, 'anchor-merge-invalid', 'anchor note'))
                self.assertTrue(task_notes.push_plugin_note(key, 'doc-quote', 'document note'))
            self.assertEqual(task_notes.pop_plugin_notes(enabled), ['anchor note', 'document note'])
            self.assertEqual(task_notes.pop_plugin_notes(disabled, drop_kinds=task_notes.ANCHOR_NOTE_KINDS),
                             ['document note'])
            self.assertEqual(task_notes.pop_plugin_notes(disabled), [])

    async def test_doc_quote_feedback_queues_one_note_for_the_next_prompt(self):
        from nonebot_plugin_harness_acp.handlers import message_feedback

        key = ('onebotv11', 'group:acp-note-test')
        other = ('onebotv11', 'group:other-note-test')
        task_notes.pop_plugin_notes(key)
        with patch.object(message_feedback, 'load_rules', feedback_rules._load_builtin):
            for _ in range(2):
                await message_feedback._post_send_feedback(
                    key=key, reply_text='「旧标点」', bot=None, target=None,
                    adapter_name='onebotv11', user_id='1', group_id='acp-note-test',
                    is_private=False, deferred_relay=[],
                )
        self.assertFalse(task_notes.pop_plugin_notes(other))
        notes = task_notes.pop_plugin_notes(key)
        self.assertEqual(len(notes), 1)
        self.assertIn('全角标点', notes[0])
        rendered = build_passive_user_content(
            recent_messages=[], rows=[], current_image_urls=[], plugin_note='\n'.join(notes),
        )
        self.assertIn('全角标点', rendered.context_notices)
        self.assertNotIn('全角标点', rendered.content)
        self.assertFalse(task_notes.pop_plugin_notes(key))

    async def test_only_deferred_feedback_records_a_relay(self):
        from nonebot_plugin_harness_acp.handlers import message_feedback

        rule = feedback_rules.FeedbackRule(
            name='receipt', regex=None, where='reply', action='relay',
            prompt='continue task', keywords=('accepted',),
        )
        args = dict(
            key=('onebotv11', 'group:g1'), reply_text='accepted', bot=None, target=None,
            adapter_name='onebotv11', user_id='1', group_id='g1', is_private=False,
        )
        deferred = []
        with patch.object(message_feedback, 'load_rules', return_value=[rule]), \
                patch.object(message_feedback, '_fire_followup_turn') as fire:
            await message_feedback._post_send_feedback(**args)
            await message_feedback._post_send_feedback(**args, deferred_relay=deferred)
        fire.assert_not_called()
        self.assertEqual(deferred, [('relay:receipt', 'continue task')])


class ApprovalNoticeTests(unittest.TestCase):
    def test_only_valid_exact_tokens_produce_commands(self):
        for run_id, request_id in (('legacy', ''), ('acp-' + '1'*32, 'acp-' + '2'*32)):
            with self.subTest(request_id=request_id):
                entry = approvals.PendingApproval(1, run_id, 'onebotv11', 'chat', 'test', ['once'],
                                                  request_id=request_id)
                self.assertNotIn('allow #', approvals.build_admin_notice(entry))

    def test_retire_removes_exact_token_without_touching_another_request(self):
        with patch.object(approvals, '_pending', {}):
            a, b = ['acp-' + digit * 32 for digit in '12']
            for token in (a, b):
                entry = approvals.add_pending(run_id=token, request_id=token, adapter='onebotv11',
                                              scope_desc='chat', command='test', choices=['once'])
                self.assertIn(f'allow #{entry.approval_id}', approvals.build_admin_notice(entry))
            approvals.settle_permission(run_id=a, request_id=b)
            self.assertIsNotNone(approvals.peek_acp_permission(a))
            approvals.settle_permission(run_id=a, request_id=a)
            self.assertIsNone(approvals.peek_acp_permission(a))
            self.assertIs(approvals.peek_acp_permission(b), entry)
            entry.ts = 0
            self.assertIsNone(approvals.peek_acp_permission(b))
            self.assertEqual(approvals.pending_count(), 0)
