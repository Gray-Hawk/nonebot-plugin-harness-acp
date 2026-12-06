"""Read-only background task regressions."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.running_tasks import DelegationRunningSource, KanbanRunningSource
from nonebot_plugin_harness_acp.mcp.tools.background_status import (
    GetBackgroundTasksInput,
    get_background_tasks_impl,
)


class BackgroundStatusToolTests(unittest.TestCase):
    SESSION = 'acp-onebotv11+group+g1'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.board = self.root / 'board.db'
        self.registry = self.root / 'background-completion.db'
        with closing(sqlite3.connect(self.board)) as conn, conn:
            conn.execute('CREATE TABLE tasks (id, title, status, assignee, result, session_id)')
        with closing(sqlite3.connect(self.registry)) as conn, conn:
            conn.execute('CREATE TABLE bg_completions '
                         '(delegation_id, origin_session_id, dispatched_at, state, acked, created_at)')
        self._add_board([('t_run', 'running', self.SESSION), ('t_done', 'done', self.SESSION)])
        self._add_delegations([('deleg_run', self.SESSION, 'registered'),
                               ('deleg_done', self.SESSION, 'external_ack')])
        self.sources = [KanbanRunningSource(self.board), DelegationRunningSource(self.registry)]

    def _add_board(self, rows):
        with closing(sqlite3.connect(self.board)) as conn, conn:
            conn.executemany('INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?)',
                             [(task, task, state, 'coder', None, session) for task, state, session in rows])

    def _add_delegations(self, rows):
        with closing(sqlite3.connect(self.registry)) as conn, conn:
            conn.executemany('INSERT INTO bg_completions VALUES (?, ?, ?, ?, ?, ?)',
                             [(task, session, i, state, int(state == 'external_ack'), i)
                              for i, (task, session, state) in enumerate(rows, 10)])

    def _query(self, *, target=None, **overrides):
        return get_background_tasks_impl(
            GetBackgroundTasksInput(adapter='onebotv11', **(target or {'group_id': 'g1'})),
            scope=overrides.pop('scope', CallerScope.dev()),
            **(dict(running_sources=self.sources) | overrides),
        )

    def test_running_sources_include_only_active_tasks(self):
        result = self._query()
        self.assertTrue(result.ok)
        self.assertEqual({item.task_id for item in result.running}, {'deleg_run', 't_run'})
        self.assertEqual(set(result.running_sources), {'delegation', 'kanban'})
        self.assertEqual(result.running_count, 2)
        self.assertFalse(result.running_unknown)

    def test_finished_card_leaves_running_without_creating_a_report(self):
        self.assertIn('t_run', [item.task_id for item in self._query().running])
        with closing(sqlite3.connect(self.board)) as conn, conn:
            conn.execute("UPDATE tasks SET status='done' WHERE id='t_run'")
        result = self._query()
        self.assertEqual([item.task_id for item in result.running], ['deleg_run'])

    def test_readable_sources_with_no_matching_work_are_known_empty(self):
        result = self._query(target={'user_id': 'u1'})
        self.assertTrue(result.ok)
        self.assertFalse(result.running_unknown)
        self.assertEqual(result.running, [])
        self.assertEqual(result.running_count, 0)

    def test_acp_private_lookup_is_bound_to_its_chat(self):
        self._add_board([('private-one', 'running', 'acp-qqtpc+private+u1'),
                         ('private-two', 'running', 'acp-qqtpc+private+u2')])
        sessions = SessionManager()
        for adapter in ('onebotv11', 'milky'):
            route = adapter, True, 'u1', None
            scope = CallerScope('acp-session', sessions.issue_acp_mcp(sessions.get_session_key(*route), route, 0, '99'))
            self.assertEqual([x.task_id for x in self._query(target={'user_id': 'u1'}, scope=scope).running], ['private-one'])
            for target in ({'user_id': 'u2'}, {'group_id': 'g1'}):
                result = self._query(target=target, scope=scope)
                self.assertFalse(result.ok)
                self.assertEqual(result.running, [])

    def test_other_conversations_cannot_crowd_out_local_tasks(self):
        other = 'acp-onebotv11+group+other'
        self._add_board([(f'other{i}', 'running', other) for i in range(100)])
        self._add_delegations([(f'other{i}', other, 'registered') for i in range(100)])
        result = self._query(limit=1)
        self.assertTrue(result.ok)
        self.assertFalse(result.running_unknown)
        self.assertEqual(result.running_count, 1)
        # Each source limits only after scoping; verify the second source separately.
        for source, task_id in zip(self.sources, ('t_run', 'deleg_run'), strict=True):
            result = self._query(running_sources=[source], limit=1)
            self.assertEqual([item.task_id for item in result.running], [task_id])

    def test_scope_accepts_generation_and_transport_variants_not_siblings(self):
        previous = "her" + "mes"
        sessions = {
            'gen2': self.SESSION + '-g2',
            'canonical': 'acp-qqtpc+group+g1',
            'legacy': 'acp-milky+group+g1-g1',
            'prior_generation': f'{previous}-milky+group+g1-g4',
            'prior_other_platform': f'{previous}-qq+group+g1-g4',
            'prior_other_scope': f'{previous}-qqtpc+private+g1-g4',
            'foreign_prefix': 'other-qqtpc+group+g1-g4',
            'sibling': self.SESSION + '0',
            'other_scope': 'acp-qqtpc+private+g1',
            'other_platform': 'acp-qq+group+g1',
        }
        self._add_board([(task, 'running', session) for task, session in sessions.items()])
        self._add_delegations([(task, session, 'registered') for task, session in sessions.items()])
        result = self._query()
        self.assertEqual({(item.source, item.task_id) for item in result.running}, {
            ('kanban', 't_run'), ('delegation', 'deleg_run'),
            ('kanban', 'gen2'), ('delegation', 'gen2'),
            ('kanban', 'canonical'), ('delegation', 'canonical'),
            ('kanban', 'legacy'), ('delegation', 'legacy'),
            ('kanban', 'prior_generation'), ('delegation', 'prior_generation'),
        })
        for source, task_id in zip(self.sources, ('t_run', 'deleg_run'), strict=True):
            with self.subTest(source=source.name):
                direct = source.running(session_prefix=self.SESSION)
                self.assertEqual({item['task_id'] for item in direct}, {task_id, 'gen2'})

    def test_limit_applies_after_session_filter(self):
        self._add_board([(f'mine{i}', 'running', self.SESSION) for i in range(5)])
        found = self.sources[0].running(session_prefix=self.SESSION, limit=3)
        self.assertEqual([item['task_id'] for item in found], ['mine4', 'mine3', 'mine2'])

    def test_no_running_source_is_unknown(self):
        result = self._query(running_sources=[])
        self.assertTrue(result.ok)
        self.assertEqual(result.running, [])
        self.assertTrue(result.running_unknown)
        self.assertEqual(result.running_sources, [])
        self.assertIn('不能证明', result.note)

    def test_source_read_failure_is_unknown(self):
        missing = self.root / 'missing.db'
        result = self._query(running_sources=[KanbanRunningSource(missing)])
        self.assertTrue(result.ok)
        self.assertTrue(result.running_unknown)
        self.assertIn('not found', result.running_source_errors[0])
        self.assertFalse(missing.exists())
