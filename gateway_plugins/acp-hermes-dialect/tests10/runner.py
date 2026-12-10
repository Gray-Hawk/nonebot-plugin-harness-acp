"""Run each targeted test case in its own process and its own disposable profile.

A gateway process loads its plugins once, so plugin-module identity and the insertion
registry are process-scoped. Giving every case a fresh interpreter keeps the fixture
faithful to that; giving every case its own ``HERMES_HOME`` (a fresh SQLite database)
keeps one case's rows from making another case's idempotency look successful.
"""
import os
import subprocess
import sys
import unittest

MODULES = ('tests10.test_standard_insertion', 'tests10.test_idempotency', 'tests10.test_write_failure',
           'tests10.test_precompression', 'tests10.test_turn_context', 'tests10.test_managed_worker',
           'tests10.test_dialect_regression', 'tests10.test_cancel_race', 'tests10.test_retry_after_failure',
           'tests10.test_compaction_retry', 'tests10.test_concurrency', 'tests10.test_withheld_projection',
           'tests10.test_registry_lifecycle', 'tests10.test_event_barrier', 'tests10.test_agent_identity',
           'tests10.test_no_database', 'tests10.test_capabilities', 'tests10.test_event_order',
           'tests10.test_stop_reasons', 'tests10.test_disconnect', 'tests10.test_registry_race',
           'tests10.test_meta_compaction', 'tests10.test_r3_lifecycle', 'tests10.test_session_always',
           'tests10.test_system_prompt_segments', 'tests10.test_commands')


def case_ids(module_name):
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(module_name)

    def walk(item):
        for child in item:
            if isinstance(child, unittest.TestSuite):
                yield from walk(child)
            else:
                yield child.id()

    return list(walk(suite))


def case_home(test_id, index=0):
    """Each case gets its own ``HOME`` and ``HERMES_HOME`` (hence its own state.db)."""
    root = os.environ.get('R27_HOME_ROOT')
    if not root:
        return None
    home = os.path.join(root, f'case{index:02d}')
    hermes = os.path.join(home, 'isolated.r27', 'hermes')
    os.makedirs(hermes, exist_ok=True)
    return home, hermes


def main():
    modules = sys.argv[1:] or list(MODULES)
    failed, ran = [], 0
    for module in modules:
        for test_id in case_ids(module):
            ran += 1
            print(f'\n=== {test_id}', flush=True)
            env = os.environ.copy()
            isolated = case_home(test_id, ran)
            if isolated is not None:
                env['HOME'], env['HERMES_HOME'] = isolated
                env['TMPDIR'] = isolated[0]
            result = subprocess.run([sys.executable, '-S', '-B', '-m', 'unittest', '-v', test_id], env=env)
            if result.returncode:
                failed.append(test_id)
    print(f'\nran {ran} case processes; failed={len(failed)}')
    for test_id in failed:
        print(f'FAILED {test_id}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
