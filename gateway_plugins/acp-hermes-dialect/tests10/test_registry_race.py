"""Every registry key drop happens under the registry lock (N5).

``close()`` and ``attach()`` already held ``Insertions._lock`` while dropping a key; the cancel
sweep did not, so its ``get``-then-``del`` could interleave with a worker thread's ``close()``
and raise ``KeyError`` (or leave a key behind) on a perfectly legal race.

The first test observes the invariant directly, through a dict that records whether the
registry lock was held when a key was deleted; the second hammers the two real callers from
two threads, which is the race the lock exists to remove.
"""
import asyncio
import sys
import threading
import unittest

from ._plugin import insertion as insertion_module


class WatchedKeys(dict):
    def __init__(self, registry, source):
        super().__init__(source)
        self.registry = registry
        self.unlocked = []

    def __delitem__(self, key):
        if not self.registry._lock.locked():
            self.unlocked.append(key)
            raise AssertionError('a registry key was dropped without the registry lock')
        super().__delitem__(key)


class RegistryRace(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.insertions = insertion_module()
        self.registry = self.insertions.Insertions()

    async def test_the_cancel_sweep_drops_the_key_under_the_registry_lock(self):
        insertion = self.registry.open(session_id='session-1', key='key-1', text='prompt', authority=None)
        self.registry.attach(insertion, 'admission-1')
        watched = WatchedKeys(self.registry, self.registry._by_key)
        self.registry._by_key = watched
        self.registry.cancel_session('session-1')
        self.assertEqual(watched.unlocked, [], 'cancel_session dropped a key outside the lock')
        self.assertNotIn(('session-1', 'key-1'), watched)
        self.registry.close(insertion)
        self.assertEqual(watched.unlocked, [], 'close() dropped a key outside the lock')

    async def test_concurrent_cancel_and_close_never_raise(self):
        registry = self.registry
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # preempt inside the get/del window, not only at awaits
        try:
            for round_index in range(40):
                insertion = registry.open(session_id='session-1', key=f'key-{round_index}',
                                          text='prompt', authority=None)
                registry.attach(insertion, f'admission-{round_index}')
                errors = []
                start = threading.Barrier(2)

                def close_side(item=insertion):
                    start.wait()
                    try:
                        registry.close(item)
                    except BaseException as exc:  # the race under test
                        errors.append(exc)

                def cancel_side():
                    start.wait()
                    try:
                        registry.cancel_session('session-1')
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=close_side), threading.Thread(target=cancel_side)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(10)
                self.assertEqual(errors, [], f'round {round_index} raised: {errors}')
                for item in registry.pending('session-1'):
                    registry.close(item)
        finally:
            sys.setswitchinterval(interval)
        await asyncio.sleep(0)


if __name__ == '__main__':
    unittest.main()
