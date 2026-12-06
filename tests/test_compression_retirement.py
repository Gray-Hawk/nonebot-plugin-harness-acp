"""Regression at the shipped installer and the actual QQ command entrypoints."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import test_milky_file_transfer as qq


class CompressionRetirement(unittest.IsolatedAsyncioTestCase):
    GROUP = qq.CommandReplayMatrixTests.GROUP
    parse_wire = qq.CommandReplayMatrixTests.parse_wire

    def setUp(self):
        qq.CommandReplayMatrixTests.setUp(self)
        # Retain the real startup registrations rather than a subset missing the old matcher.
        self.enterContext(patch.object(qq.nb_message, 'matchers', self.real_matchers))

    async def test_old_preview_has_no_nb_receipt_or_http_request_on_either_qq_adapter(self):
        self.lists.admin_users.update(f'{adapter}:{qq.PEER}' for adapter in self.bots)
        client = qq.commands.acp_client
        from nonebot_plugin_harness_acp.core import acp_client as client_module

        replies = []

        async def send(message, **kwargs):
            replies.append(str(message))

        with patch.object(client_module, '_get_http_client', create=True) as http, \
             patch.object(qq.UniMessage, 'send', send):
            for i, adapter in enumerate(self.bots):
                with self.subTest(adapter=adapter):
                    replies.clear()
                    text = f'{qq.commands._display_cmd("compress")} preview'
                    payload = qq.CommandReplayMatrixTests.wire(self, adapter, True, text, seq=880 + i)
                    target = qq.commands.alconna.Target(str(qq.PEER), private=True, adapter=adapter)
                    with patch.object(qq.commands.alconna, 'get_target', return_value=target):
                        await qq.CommandReplayMatrixTests.deliver_wire(self, self.bots[adapter], payload)
                    self.assertFalse(any('预览' in reply for reply in replies), replies)
                    self.assertIsNone(client._acp_host)
            http.assert_not_called()
        self.dispatch.assert_not_awaited()

    def test_retired_gateway_plugin_has_no_installable_http_payload(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'retired'
            result = subprocess.run([sys.executable, str(root / 'scripts/install_gateway_plugin.py'),
                                     'session-compress', '--dest', str(target)],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertFalse(target.exists())

    def test_documented_gateway_install_paths_and_read_only_check(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / 'README.md').read_text()
        script = str(root / 'scripts/install_gateway_plugin.py')
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / 'plugins'
            name = 'startup-recovery-thin'
            for flag, destination in (('--plugins-dir', parent), ('--dest', parent / name)):
                self.assertIn(f'<plugin-name> {flag} ', readme)
                argv = [sys.executable, '-B', script, name, flag, str(destination)]
                subprocess.run(argv, check=True, capture_output=True, timeout=10)
                subprocess.run([*argv, '--check'], check=True, capture_output=True, timeout=10)
            self.assertEqual((parent / name / '__init__.py').read_bytes(),
                             (root / 'gateway_plugins' / name / '__init__.py').read_bytes())

    real_matchers = qq.nb_message.matchers
