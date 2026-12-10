"""The insertion registry's own lifecycle (P1-2, P0-4).

Four paths can strand a prompt in the registry and make its key permanently busy. These
tests drive the real registry objects directly: no store, no socket, so the assertion is the
registry invariant itself.
"""
import asyncio
import unittest

from ._plugin import insertion as insertion_module


def open_prompt(registry, *, sid='session-1', key='key-1', owner=None, text='prompt text'):
    return registry.open(session_id=sid, key=key, text=text, authority=None, owner=owner)


class RegistryLifecycle(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.insertions = insertion_module()
        self.registry = self.insertions.Insertions()

    async def test_cancel_of_a_started_turn_frees_the_key_when_the_turn_settles(self):
        # 1. started, then cancelled before the hook runs, then the turn settles early.
        insertion = open_prompt(self.registry)
        self.registry.attach(insertion, 'admission-1')
        self.registry.cancel_session('session-1')
        self.assertIsNone(self.registry.pending_for_key('session-1', 'key-1'),
                          'a cancelled key must not look busy to a legal retry')
        await asyncio.sleep(0)
        self.assertTrue(insertion.waiter.done(), 'the cancelled prompt was left hanging')
        self.registry.fail_admission('admission-1', -32800)
        # The entry outlives the settlement by exactly one step: the turn's complete event
        # reads it for the stop reason, and only the prompt's own reply may retire it.
        self.assertIs(self.registry.get('admission-1'), insertion)
        self.assertEqual(insertion.failure.body['code'], -32800)
        self.registry.publish(insertion)  # the prompt's reply frame is on the wire
        self.assertEqual(self.registry.pending('session-1'), [], 'the registry leaked the prompt')
        self.assertIsNone(self.registry.get('admission-1'))
        self.assertIsNone(self.registry.pending_for_key('session-1', 'key-1'))

    async def test_a_cancel_landing_between_submit_and_attach_does_not_strand_the_key(self):
        insertion = open_prompt(self.registry)
        self.registry.cancel_session('session-1')  # admission id not bound yet
        self.registry.attach(insertion, 'admission-2')  # the coroutine resumes afterwards
        self.assertIsNone(self.registry.pending_for_key('session-1', 'key-1'))
        # The hook must still find it by admission so it can block the committed turn.
        self.assertIs(self.registry.get('admission-2'), insertion)
        self.registry.fail_admission('admission-2', -32800)
        self.registry.publish(insertion)
        self.assertEqual(self.registry.pending('session-1'), [])

    async def test_a_prompt_cancelled_before_submit_never_submits(self):
        insertion = open_prompt(self.registry)
        self.registry.cancel_session('session-1')
        refusal = self.insertions.pre_submit_refusal(insertion)
        self.assertIsNotNone(refusal)
        self.assertEqual(refusal.body['code'], -32800)
        self.assertIsNone(insertion.admission_id, 'a cancelled prompt must not create an admission')

    async def test_an_attached_prompt_is_not_cancelled_by_another_sockets_disconnect(self):
        first = open_prompt(self.registry, key='key-a', owner='socket-a', text='a')
        second = open_prompt(self.registry, key='key-b', owner='socket-b', text='b')
        self.registry.attach(first, 'admission-a')
        self.registry.attach(second, 'admission-b')
        self.registry.cancel_session('session-1', owner='socket-a')
        self.assertFalse(second.cancelled, 'another socket cancelled this prompt')
        self.assertTrue(first.cancelled)
        self.assertIsNone(self.registry.pending_for_key('session-1', 'key-a'))
        self.assertIs(self.registry.pending_for_key('session-1', 'key-b'), second)

    async def test_every_waiter_gets_the_same_terminal_outcome(self):
        insertion = open_prompt(self.registry)
        self.registry.attach(insertion, 'admission-3')
        first = asyncio.ensure_future(asyncio.shield(insertion.waiter))
        second = asyncio.ensure_future(asyncio.shield(insertion.waiter))
        await asyncio.sleep(0)
        self.registry.fail_admission('admission-3', -32603)
        results = await asyncio.gather(first, second, return_exceptions=True)
        for result in results:
            self.assertIsInstance(result, Exception, result)
            self.assertEqual(result.body['code'], -32603)
        self.registry.publish(insertion)
        self.assertEqual(self.registry.pending('session-1'), [])

    async def test_the_entry_survives_until_the_reply_path_publishes_it(self):
        # The barrier contract: an inserted prompt stays addressable by its admission id until
        # the prompt's own reply is written, so the turn's events can find and wait on it.
        insertion = open_prompt(self.registry)
        self.registry.attach(insertion, 'admission-4')
        insertion.inserted = True
        insertion.resolve('admission-4')
        self.assertIs(self.registry.get('admission-4'), insertion,
                      'the consuming hook dropped the entry the event barrier still needs')
        self.registry.publish(insertion)
        self.assertIsNone(self.registry.get('admission-4'))
        self.assertIsNone(self.registry.pending_for_key('session-1', 'key-1'))


if __name__ == '__main__':
    unittest.main()
