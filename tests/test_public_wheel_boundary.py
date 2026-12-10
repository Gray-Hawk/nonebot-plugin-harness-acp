"""Contract tests for the source → staging → wheel trust boundary."""
from pathlib import Path
import os
import shutil
import tempfile
import unittest
import zipfile

from scripts.pack_wheel import PACKAGE_DIR_NAME, build_wheel, stage_tree

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    '__init__.py', 'cli.py', 'core/acp/host.py', 'core/acp/v2.py',
    'core/acp/adapters/agy_stdio/client.py',
    'core/acp/adapters/standard_stdio.py', 'core/acp/adapters/v1_stdio/__init__.py',
    'core/acp_client.py', 'core/mcp_tools.py',
    'handlers/message.py', 'core/delivery_ledger.py', 'memory/service.py',
    'memory/recall.py', 'skill/SKILL.md', 'mcp/server.py',
}
NOISE = ('.env', 'runtime.log', 'state.db', 'state.db-wal', 'state.sqlite-shm',
         'state.db-journal', '.git/config', 'worktree/.git', '.cache/model.bin',
         'outputs/frame.jsonl', 'EVIDENCE/report.md', '__pycache__/fake.pyc',
         'tests/test_sentinel.py', 'scripts/helper.py', 'gateway_plugins/runtime.py',
         'turn_tests/test_sentinel.py', 'verify.py', 'unreviewed.py',
         'core/acp/adapters/unreviewed/__init__.py', 'core/acp/push_projection.py')


class PublicWheelBoundaryTests(unittest.TestCase):
    def test_noisy_source_yields_only_reviewed_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'src'
            shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns('__pycache__', '.git', '.env', '.venv', 'dist', 'build'))
            for prefix in (source, source / 'core', source / PACKAGE_DIR_NAME):
                for name in NOISE:
                    target = prefix / name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text('SYNTHETIC_RELEASE_SENTINEL', encoding='utf-8')
            stage = base / 'stage'
            wheel = build_wheel(source, base / 'dist', staging=stage,
                                python=os.environ.get('RELEASE_BUILD_PYTHON'))
            self.assertTrue(REQUIRED <= {p.relative_to(stage / PACKAGE_DIR_NAME).as_posix()
                                         for p in (stage / PACKAGE_DIR_NAME).rglob('*') if p.is_file()})
            for name in ('.env.example', 'chat_config.example.yaml', 'README.md', 'LICENSE'):
                self.assertTrue((stage / name).is_file())
            for p in stage.rglob('*'):
                if p.is_file():
                    self.assertNotIn(b'SYNTHETIC_RELEASE_SENTINEL', p.read_bytes(), str(p))
            with zipfile.ZipFile(wheel) as archive:
                names = archive.namelist()
                self.assertTrue({f'{PACKAGE_DIR_NAME}/{p}' for p in REQUIRED} <= set(names))
                self.assertNotIn('agent_memory_cli.py', names)
                for name in names:
                    self.assertNotIn('example.yaml', name)
                    self.assertNotIn(b'SYNTHETIC_RELEASE_SENTINEL', archive.read(name), name)

    def test_missing_required_payload_fails_before_creating_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'src'
            shutil.copytree(ROOT, source)
            (source / PACKAGE_DIR_NAME / 'core/acp/host.py').unlink()
            stage = base / 'stage'
            with self.assertRaisesRegex(ValueError, 'core/acp/host.py'):
                stage_tree(source, stage)
            self.assertFalse(stage.exists())

    def test_dirty_stage_is_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / '.git').write_text('synthetic worktree pointer')
            with self.assertRaisesRegex(ValueError, 'empty staging'):
                stage_tree(ROOT, stage)

    def test_allowlisted_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / 'src'
            shutil.copytree(ROOT, source)
            target = source / PACKAGE_DIR_NAME / 'core/acp/host.py'
            target.rename(base / 'outside.py')
            target.symlink_to(base / 'outside.py')
            with self.assertRaisesRegex(ValueError, 'symlink.*core/acp/host.py'):
                stage_tree(source, base / 'stage')
