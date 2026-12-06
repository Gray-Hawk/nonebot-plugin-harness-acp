"""ACP may share NB reply/delivery policy but not the legacy execution path."""

import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
_RUNS_EXECUTION = {
    'RunTracker', 'TrackedRun', 'SteerBatchClaim', 'RunsEventParser', '_RunsReplyQueue',
    'StreamHttpError', 'bind_submission_and_register', 'list_unbound_submissions',
    'has_active_run_for_target', '_chat_via_runs', '_submit_run_with_replay', '_get_http_client',
    'get_run_status', 'stop_run', '_stop_run_quiet', 'steer_run', 'resume_active_runs',
    'reclaim_pending_submissions', 'reconcile_run_finished', 'recover_run_overwritten_replies',
    'open_stream_delivery', 'record_expected_delivery',
    'record_submission', 'mark_submission_state', 'request_gzip', 'request_sha256',
    'target_fingerprint', 'list_predecessors', 'list_ready_deliveries',
    'reconcile_run', 'reconcile_scope', 'reconcile_pending_deliveries', 'order_gate',
    '_ensure_plan_from_output', '_schedule_reconcile_after_grace',
}
_RUNS_MODULES = {
    'run_tracker', 'run_resume', 'run_reclaim', 'run_delivery_monitor',
    'steer_reconcile', 'steer_presentation', 'reply_recovery',
    'steer_seen', 'delivery_monitor', 'delivery_policy', 'companion_config',
    'companion_delivery', 'companion_runtime', 'run_delivery_ledger',
}


def forbidden_identifiers(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            isinstance(value, ast.Constant) and value.value == 'runs'
            for value in (node.left, *node.comparators)
        ):
            yield node.lineno, 'legacy Runs mode comparison'
        # Cover from/import aliases, direct references, attributes and literal
        # importlib/getattr targets. Do not mistake a wire/prompt literal for a
        # Python identifier (e.g. the negotiated layout 'nb-runs-v1').
        if isinstance(node, ast.ImportFrom):
            names = [node.module or '']
        elif isinstance(node, ast.alias):
            names = [node.name]
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(
            r'\.*\w+(?:\.\w+)*', node.value
        ):
            names = [node.value]
        else:
            continue
        for name in names:
            for part in name.split('.'):
                if part.startswith('runs_') or part in _RUNS_MODULES or part in _RUNS_EXECUTION:
                    yield getattr(node, 'lineno', 0), name


class ACPDependencyBoundaryTests(unittest.TestCase):
    def test_runtime_does_not_ship_legacy_execution_modules(self):
        forbidden = _RUNS_MODULES | {'runs_delivery_ledger', 'runs_text', 'runs_terminal',
                                     'runs_companion', 'runs_delivery_config'}
        paths = [p.relative_to(ROOT).as_posix()
                 for directory in ('core', 'tasks') for p in (ROOT / 'nonebot_plugin_harness_acp' / directory).rglob('*.py')
                 if p.stem in forbidden]
        self.assertEqual(sorted(paths), [])

    def test_acp_selects_reply_contract_without_http_execution_interface(self):
        from unittest.mock import patch

        from tests import _bootstrap  # noqa: F401
        from nonebot_plugin_harness_acp import config
        from nonebot_plugin_harness_acp.core.acp import prompt_blocks

        for backend, options in [('standard', {'agent_acp_url': 'ws://127.0.0.1:1234/acp'}),
                                 ('standard_stdio', {'agent_acp_argv': ['/example/bin/agent', 'acp']})]:
            with self.subTest(backend=backend):
                settings = config.Config(agent_acp_backend=backend, **options)
                self.assertEqual(settings.agent_acp_backend, backend)
                with patch.object(config, 'plugin_config', settings):
                    blocks = prompt_blocks.reactive()
                self.assertEqual(len(blocks), 2)
                self.assertIn('submit_control', blocks[0]['text'])

    def test_acp_does_not_reference_legacy_execution(self):
        violations = []
        for path in sorted([*(ROOT / "nonebot_plugin_harness_acp" / 'core/acp').rglob('*.py'), *(ROOT / "nonebot_plugin_harness_acp" / 'memory').rglob('*.py')]):
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            violations.extend(f'{path.relative_to(ROOT)}:{line}: {name}'
                              for line, name in forbidden_identifiers(tree))
        self.assertEqual(violations, [])

    def test_guard_detects_names_independently_of_import_style(self):
        example = '''
from .. import runs_other as old
from ..run_tracker import make_scope_key
from ..acp_client import RunsEventParser as Parser
import_module('plugin.core.run_resume')
getattr(client, '_chat_via_runs')
client.steer_run()
layout = 'nb-runs-v1'
'''
        self.assertEqual({name for _, name in forbidden_identifiers(ast.parse(example))}, {
            'runs_other', 'run_tracker', 'RunsEventParser', 'plugin.core.run_resume',
            '_chat_via_runs', 'steer_run',
        })
