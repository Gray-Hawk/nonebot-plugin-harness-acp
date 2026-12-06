"""Check the plugin's retained guards against an isolated pinned Hermes runtime."""
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest

from agent import agent_runtime_helpers, prompt_builder, session_persistence, system_prompt, turn_context
from gateway.config import Platform
from gateway.platforms import api_server_runs
from gateway.run_turn_runner import TurnRunner
from gateway.session_api_turn import api_execution
from gateway.session_authority import SessionAuthority
from gateway.session_contract import SessionRef
from hermes_cli.plugins import PluginManager
from hermes_state import SessionDB

PLUGIN = Path(__file__).resolve().parents[1]


class SteerGuardsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        shutil.copytree(PLUGIN, self.home / 'plugins' / PLUGIN.name,
                        ignore=shutil.ignore_patterns('tests', '__pycache__'))
        (self.home / 'config.yaml').write_text(
            f'plugins:\n  enabled: [{PLUGIN.name}]\n  isolation: in_process\n')
        self.stock = [(api_server_runs, '_handle_steer_run'), (prompt_builder, 'steer_user_row'),
                      (agent_runtime_helpers, 'steer_user_row'), (system_prompt, 'STEER_CHANNEL_NOTE')]
        self.retained = [(SessionAuthority, 'steer_agent'), (session_persistence, '_db_flush_row'),
                         (session_persistence.SessionPersistenceMixin, '_apply_persist_user_message_override'),
                         (turn_context, 'reanchor_current_turn_user_idx'),
                         (TurnRunner, '_native_image_run_message'), (TurnRunner, '_load_turn_history')]
        for owner, name in self.stock + self.retained:
            self.addCleanup(setattr, owner, name, getattr(owner, name))

    def load(self):
        manager = PluginManager(scope_key=str(self.home))
        manager.discover_and_load()
        loaded = manager._plugins[PLUGIN.name]
        self.assertTrue(loaded.enabled, loaded.error)
        factory, name = manager.get_platform_handler_factories('api_server')[0]
        self.assertEqual(name, PLUGIN.name)
        return factory

    def snapshot(self, targets):
        return tuple(getattr(owner, name) for owner, name in targets)

    def test_plugin_load_and_reconnect_leave_http_handler_and_stock_presentation_alone(self):
        stock = self.snapshot(self.stock)
        retained = self.snapshot(self.retained)
        factory = self.load()
        installed = self.snapshot(self.retained)
        self.assertTrue(all(a is not b for a, b in zip(retained, installed, strict=True)))
        factory(None, None)
        factory(None, None)
        self.assertEqual(self.snapshot(self.retained), installed)
        self.assertEqual(self.snapshot(self.stock), stock)
        row = prompt_builder.steer_user_row('native steer')
        self.assertEqual(row['display_kind'], prompt_builder.STEER_DISPLAY_KIND)
        self.assertEqual(row['content'], prompt_builder.format_steer_marker('native steer').lstrip())

    def test_owner_generation_latches_until_adoption_without_reaching_old_agent(self):
        self.load()
        sid = 'fixture-session'
        old, fresh, later = [], [], []
        previous_agent = SimpleNamespace(steer=old.append)
        runner = SimpleNamespace(_running_agents={'route': previous_agent},
                                 _resident_agent_for=lambda route: previous_agent)
        authority = SessionAuthority(runner, profile_id=str(self.home), instance_id='fixture',
                                     db=None, epoch=1)
        lock = threading.RLock()
        authority.sessions[sid] = SimpleNamespace(route='route', event_stream=SimpleNamespace(lock=lock),
                                                  source=SimpleNamespace(platform=Platform.TELEGRAM))
        ref = SessionRef(str(self.home), sid)
        authority.adopt_agent(sid, 1, previous_agent)
        with lock:
            self.assertEqual(authority.steer_agent(ref, 2, 'next turn'), (None, True))
            # Stop resolution still uses upstream's running-slot behavior.
            self.assertEqual(authority.steer_agent(ref, 2, None), (previous_agent, False))
        first = SimpleNamespace(steer=fresh.append)
        authority.adopt_agent(sid, 2, first)
        self.assertEqual(old, [])
        self.assertEqual(fresh, ['next turn'])
        with lock:
            self.assertEqual(authority.steer_agent(ref, 2, 'direct'), (first, False))
            self.assertEqual(authority.steer_agent(ref, 3, 'superseded turn'), (None, True))
        authority.adopt_agent(sid, 4, SimpleNamespace(steer=later.append))
        self.assertEqual(later, [])
        self.assertNotIn(sid, authority.pending_steers)

    def test_compaction_reanchors_to_the_natural_turn_not_the_steer(self):
        self.load()
        steer = prompt_builder.steer_user_row('interjection')
        rows = [{'role': 'user', 'content': 'compacted natural prompt'},
                {'role': 'assistant', 'content': 'work'}, steer]
        self.assertEqual(turn_context.reanchor_current_turn_user_idx(rows, 'raw natural prompt'), 0)
        self.assertEqual(turn_context.reanchor_current_turn_user_idx([steer], 'missing'), -1)

    def test_natural_override_keeps_steer_identity_after_reopening_sqlite(self):
        self.load()
        Agent = session_persistence.SessionPersistenceMixin
        agent = Agent()
        agent.session_id = 'fixture-session'
        agent._session_db_created = True
        agent._persist_user_message_override = 'clean natural prompt'
        agent._persist_user_message_timestamp = 10.0
        agent._persist_user_message_platform_id = 'natural-id'
        agent._persist_user_message_idx = 1  # stale index must not rewrite the steer row
        natural = {'role': 'user', 'content': 'live natural prompt', 'timestamp': 10.0,
                   'platform_message_id': 'natural-id'}
        steer = dict(prompt_builder.steer_user_row('interjection'), timestamp=20.0,
                     platform_message_id='steer-id', api_content='steer wire sidecar')
        rows = [natural, steer]
        original_steer = dict(steer)
        agent._apply_persist_user_message_override(rows)
        self.assertEqual(steer, original_steer)

        path = self.home / 'state.db'
        db = SessionDB(path)
        try:
            agent._session_db = db
            db.create_session(agent.session_id, source='telegram')
            self.assertTrue(agent._flush_messages_to_session_db(rows))
        finally:
            db.close()
        reopened = SessionDB(path)
        try:
            stored_natural, stored_steer = reopened.get_messages(agent.session_id)
        finally:
            reopened.close()
        self.assertEqual(stored_natural['content'], 'live natural prompt')
        for key in ('content', 'timestamp', 'platform_message_id', 'display_kind', 'api_content'):
            self.assertEqual(stored_steer[key], original_steer[key], key)

    def test_recursive_turn_does_not_replay_parent_image_content(self):
        self.load()
        ctx = SimpleNamespace(_interrupt_depth=0, session_key='route', message='follow-up')
        runner = SimpleNamespace(_consume_pending_native_image_paths=lambda key: [])
        turn = SimpleNamespace(_ctx=ctx, _runner=runner)
        parent_input = {'content': [{'type': 'text', 'text': 'parent'}], 'history': None}
        token = api_execution.set(parent_input)
        try:
            self.assertIs(TurnRunner._native_image_run_message(turn), parent_input['content'])
            ctx._interrupt_depth = 1
            self.assertEqual(TurnRunner._native_image_run_message(turn), 'follow-up')
            self.assertIs(api_execution.get(), parent_input)
        finally:
            api_execution.reset(token)
