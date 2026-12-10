"""The hook takes the gateway's adopted agent and fails closed without one (P2-1).

``TurnRunner`` installs the real agent in ``authority.adopted`` synchronously on the turn's
own thread before the model loop, so that table is the authoritative source. ``turn.agent``
is only a fallback. If this prompt's admission is ours and no agent can be identified, the
hook must refuse the turn rather than let the model run without a durable row.
"""
import asyncio
import unittest

from ._plugin import insertion as insertion_module


class Agent:
    def __init__(self, session_id, turn_id):
        self.session_id = session_id
        self._current_turn_id = turn_id
        self.persisted = 0

    def _persist_session(self, messages, history=None):
        self.persisted += 1


class Turn:
    def __init__(self, agent=None):
        self.agent = agent


class State:
    def __init__(self, agent=None):
        self.turn = Turn(agent)


class Runner:
    def __init__(self, state):
        self.state = state

    def _peek_session_state(self, key):
        return self.state


class Authority:
    profile_id = 'profile'

    def __init__(self, adopted, state=None, tip=None):
        self.adopted = adopted
        self.runner = Runner(state)
        self.tip = tip

    def physical_target(self, ref):
        return self.tip or ref.session_id


class AgentIdentity(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.insertions = insertion_module()

    async def test_the_adopted_agent_is_used_without_waiting_for_turn_promotion(self):
        agent = Agent('session-1', 'turn-1')
        authority = Authority({'session-1': (7, agent)}, State(None))
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        found = self.insertions._current_agent(insertion, 'session-1', 'turn-1')
        self.assertIs(found, agent)

    async def test_a_matching_admission_without_an_agent_blocks_the_turn(self):
        authority = Authority({}, State(None))
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        verdict = registry.consume(session_id='session-1', turn_id='turn-1',
                                   conversation_history=[{'role': 'user', 'content': 'prompt',
                                                          'platform_message_id': 'admission-1'}])
        self.assertEqual(verdict, {'action': 'block',
                                   'message': 'acp insertion refused: turn identity mismatch'}, verdict)
        await asyncio.sleep(0)
        self.assertTrue(insertion.waiter.done(), 'the refused prompt was left hanging')
        with self.assertRaises(Exception) as caught:
            insertion.waiter.result()
        self.assertEqual(caught.exception.body['code'], -32603)
        # The entry stays until the turn's own complete event retires it: the reply path may
        # publish first (the refused prompt is answered), and the stop reason still needs it.
        self.assertIs(registry.get('admission-1'), insertion)
        registry.publish(insertion)
        self.assertIs(registry.get('admission-1'), insertion,
                      'the barrier released the entry before the turn settled')
        registry.fail_admission('admission-1', -32603)
        self.assertEqual(registry.pending('session-1'), [])

    async def test_an_agent_for_another_turn_is_refused(self):
        agent = Agent('session-1', 'turn-other')
        authority = Authority({'session-1': (7, agent)}, State(None))
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        self.assertIs(self.insertions._current_agent(insertion, 'session-1', 'turn-1'), False)

    async def test_an_agent_of_another_session_is_refused(self):
        # The hook's own session must be the session the agent would persist with. A crossed
        # hook (or an agent from a sibling session) must not write this session's row.
        agent = Agent('session-other', 'turn-1')
        authority = Authority({'session-1': (7, Agent('session-1', 'turn-9')), 'session-other': (8, agent)},
                              State(None))
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        self.assertIn(self.insertions._current_agent(insertion, 'session-other', 'turn-1'), (False, None),
                      'a crossed hook resolved another session agent')
        # The same table read for the hook's real session still resolves its own agent.
        own = authority.adopted['session-1'][1]
        self.assertIs(self.insertions._current_agent(insertion, 'session-1', 'turn-9'), own)

    async def test_a_hook_for_the_physical_tip_never_gets_the_roots_agent(self):
        # The hook is handed the tip the turn was claimed under; the only agent the table has
        # belongs to the root session. Both are inside this prompt's scope, so an in-scope-only
        # check hands over an agent the hook would persist a *different* session with. The
        # hook must refuse instead (the previous boolean never compared the two session ids).
        root_agent = Agent('session-1', 'turn-1')
        authority = Authority({'session-1': (7, root_agent)}, State(None), tip='session-1-child')
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        self.assertIs(self.insertions._current_agent(insertion, 'session-1-child', 'turn-1'), False)

    async def test_a_rotated_physical_tip_is_a_legal_session(self):
        # A session claimed under the physical tip it rotated into is still this prompt's
        # session: inside the scope check, the identity check compares like with like.
        agent = Agent('session-1-child', 'turn-1')
        authority = Authority({'session-1-child': (7, agent)}, State(None), tip='session-1-child')
        registry = self.insertions.Insertions()
        insertion = registry.open(session_id='session-1', key='key-1', text='prompt', authority=authority)
        registry.attach(insertion, 'admission-1')
        self.assertIs(self.insertions._current_agent(insertion, 'session-1-child', 'turn-1'), agent)


if __name__ == '__main__':
    unittest.main()
