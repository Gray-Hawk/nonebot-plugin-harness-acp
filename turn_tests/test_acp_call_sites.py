"""ACP-only turn boundary checks independent of NoneBot bootstrap."""
import ast
from pathlib import Path
import unittest


class ACPCallSites(unittest.TestCase):
    def test_turn_does_not_pass_http_chat_arguments(self):
        source = Path(__file__).resolve().parents[1] / "nonebot_plugin_harness_acp" / 'handlers' / 'message_turns.py'
        tree = ast.parse(source.read_text())
        keywords = {node.arg for node in ast.walk(tree) if isinstance(node, ast.keyword)}
        self.assertNotIn('structured_tool_name', keywords)
        functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)}
        self.assertFalse(functions & {'_chat_with_overflow_recovery', '_chat_with_persistence_retry',
                                      '_chat_with_report_delivery', '_chat_and_adopt_rotation'})

    def test_no_unnegotiated_feedback_followup(self):
        source = Path(__file__).resolve().parents[1] / "nonebot_plugin_harness_acp" / 'handlers' / 'message_relay.py'
        tree = ast.parse(source.read_text())
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        self.assertNotIn('_allows_synthetic_followup', names)
