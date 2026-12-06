"""Runtime assembly keeps read-only background status without a report worker."""
import os
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp import mcp

from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.mcp import server
from nonebot_plugin_harness_acp.mcp.tools.background_status import (
    GetBackgroundTasksInput,
    get_background_tasks_impl,
)


class BackgroundRuntimeAssemblyTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_only_advertises_running_sources(self):
        real_factory = server.FastMCP
        instances = []

        def capture(*args, **kwargs):
            instances.append(real_factory(*args, **kwargs))
            return instances[-1]

        with patch.object(server, 'FastMCP', new=capture):
            server.build_mcp_app(
                message_buffer=None, active_sessions=None, bot_registry=None,
                message_store=None, image_cache=None,
            )
        tools = {tool.name: tool for tool in await instances[0].list_tools()}
        status = tools['get_background_tasks']

        fields = status.output_schema['properties']
        self.assertIn('running', fields)
        self.assertNotIn('retired_report_snapshots', fields)
        self.assertNotIn('reports', fields)

    async def test_assembly_opens_only_explicit_read_only_sources(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            board = root / 'board.db'
            registry = root / 'delegation.db'
            session = 'acp-qqtpc+group+42'
            with closing(sqlite3.connect(board)) as conn, conn:
                conn.execute('CREATE TABLE tasks (id, status, session_id)')
                conn.execute('INSERT INTO tasks VALUES (?, ?, ?)', ('card', 'running', session))
            with closing(sqlite3.connect(registry)) as conn, conn:
                conn.execute('CREATE TABLE bg_completions '
                             '(delegation_id, origin_session_id, dispatched_at, state, acked, created_at)')
                conn.execute('INSERT INTO bg_completions VALUES (?, ?, 1, ?, 0, 1)',
                             ('worker', session, 'registered'))
            outbox_path = root / 'background_reports.db'

            source_bytes = [path.read_bytes() for path in (board, registry)]
            stack.enter_context(patch.dict(os.environ, {
                'AGENT_RUNNING_KANBAN_DB': str(board), 'AGENT_RUNNING_DELEGATION_DB': str(registry),
            }))
            stack.enter_context(patch.multiple(
                mcp, message_buffer=None, active_sessions=None, bot_registry=None,
                inflight=None, message_store=None, image_cache=None, image_fetcher=None,
                session_key_store=None, delivery_ledger=None, window_store=None,
                running_sources=[], session_manager=SessionManager(),
                # Inject old settings directly, independent of config validation.
                plugin_config=SimpleNamespace(agent_acp_backend='off',
                                              agent_api_key=''),
            ))
            stack.enter_context(patch.object(
                mcp, 'load_misc_config', return_value=SimpleNamespace(storage_db_path=str(root / 'messages.db')),
            ))
            stack.enter_context(patch.object(mcp, '_default_image_cache_dir', return_value=root / 'images'))
            with patch('httpx.AsyncClient', side_effect=AssertionError('retired background gateway constructed')):
                try:
                    mcp.init_runtime_state()
                    result = get_background_tasks_impl(
                        GetBackgroundTasksInput(adapter='onebotv11', group_id='42'),
                        scope=CallerScope.dev(),
                        running_sources=mcp.running_sources,
                    )
                    self.assertTrue(result.ok, result.error)
                    self.assertEqual({item.task_id for item in result.running}, {'card', 'worker'})
                    self.assertFalse(outbox_path.exists())
                finally:
                    await mcp.stop_storage()
            self.assertEqual([path.read_bytes() for path in (board, registry)], source_bytes)
