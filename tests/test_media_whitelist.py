"""The media allowlist is scoped to the bridge, not the agent workspace."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp import config
from nonebot_plugin_harness_acp.core import media_whitelist


class MediaWhitelistTests(unittest.TestCase):
    def test_only_plugin_scratch_is_allowed_without_explicit_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / 'bridge' / 'scratch' / 'image.png'
            peer = root / 'peer' / 'scratch' / 'image.png'
            for path in (local, peer):
                path.parent.mkdir(parents=True)
                path.write_bytes(b'image')
            with patch.object(config.plugin_config, 'agent_custom_dir', str(local.parent.parent)), \
                 patch.object(media_whitelist, 'load_media_config', return_value=SimpleNamespace(media_allow_dirs='')):
                self.assertEqual(media_whitelist.validate_local_file(str(local), max_bytes=10), local)
                self.assertIsNone(media_whitelist.validate_local_file(str(peer), max_bytes=10))

    def test_explicit_roots_do_not_allow_symlinks_to_leave_the_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / 'shared'
            shared.mkdir()
            file = shared / 'image.png'
            outside = root / 'outside.png'
            file.write_bytes(b'image')
            outside.write_bytes(b'image')
            link = shared / 'link.png'
            link.symlink_to(outside)
            with patch.object(media_whitelist, 'load_media_config', return_value=SimpleNamespace(media_allow_dirs=str(shared))):
                self.assertEqual(media_whitelist.validate_local_file(str(file), max_bytes=10), file)
                self.assertIsNone(media_whitelist.validate_local_file(str(link), max_bytes=10))
