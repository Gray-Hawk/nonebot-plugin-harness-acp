"""Event publication waits for the prompt's own receipt (P1-3).

``message.start`` may be published immediately; every later event of the same turn waits
until the prompt has published (or definitively failed to publish) its ``user_message``.
The test drives the real ``Preview`` object with a recording transport, so the assertion is
the publication order itself, not a timing race.
"""
import asyncio
import unittest

from ._plugin import insertion as insertion_module
from ._plugin import standard as standard_module


class Recorder:
    def __init__(self):
        self.frames = []
        self.db = None

    async def send(self, frame, current=None):
        self.frames.append(frame)
        return True


def preview_with(insertions, insertion, aid='admission-1', sid='session-1'):
    preview = standard_module().Preview(native=None, transport=Recorder(), prompts=None,
                                        editor_context=None, insertions=insertions)
    preview.running[sid] = aid
    return preview


class EventBarrier(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.insertions = insertion_module()
        self.registry = self.insertions.Insertions()
        self.insertion = self.registry.open(session_id='session-1', key='key-1', text='prompt',
                                            authority=None)
        self.registry.attach(self.insertion, 'admission-1')

    def delta(self):
        return {'type': 'message.delta', 'sessionId': 'session-1', 'admissionId': 'admission-1',
                'payload': {'text': 'chunk'}}

    async def test_a_delta_cannot_overtake_the_prompt_reply(self):
        preview = preview_with(self.registry, self.insertion)
        task = asyncio.ensure_future(preview.event(self.delta()))
        await asyncio.sleep(0.1)
        self.assertEqual(preview.transport.frames, [],
                         'the turn published a delta before the prompt published user_message')
        self.insertion.echo_done()
        await task
        self.assertEqual(preview.transport.frames[0]['params']['update']['sessionUpdate'],
                         'agent_message_chunk')

    async def test_a_failed_prompt_releases_the_barrier(self):
        preview = preview_with(self.registry, self.insertion)
        task = asyncio.ensure_future(preview.event(self.delta()))
        await asyncio.sleep(0.1)
        self.assertEqual(preview.transport.frames, [])
        # The prompt path failed before publishing: its release must still unblock the turn.
        self.insertion.echo_done()
        await asyncio.wait_for(task, 5)
        self.assertEqual(len(preview.transport.frames), 1)


if __name__ == '__main__':
    unittest.main()
