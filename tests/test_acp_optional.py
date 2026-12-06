"""ACP's base installation never needs the transport extra or an adapter."""
import asyncio
import importlib.abc
import socket
import sys
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401


class OptionalACPTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_client_and_acp_contract_import_without_transport_extra(self):
        prefix = 'nonebot_plugin_harness_acp.core.acp'

        def is_protocol_module(name):
            return name == prefix or name.startswith(prefix + '.')

        saved = {k: v for k, v in sys.modules.items()
                 if k == 'aiohttp' or k.startswith('aiohttp.') or is_protocol_module(k)}
        for name in saved:
            del sys.modules[name]
        attempts = []

        class NoOptionalPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'aiohttp' or fullname.startswith(prefix + '.adapters'):
                    attempts.append(fullname)
                    raise ModuleNotFoundError(f'No module named {fullname!r}', name=fullname)

        blocker = NoOptionalPackages()
        sys.meta_path.insert(0, blocker)
        loop = asyncio.get_running_loop()
        try:
            with patch.object(socket, 'socket', side_effect=AssertionError('unexpected socket')), \
                 patch.object(loop, 'create_task', side_effect=AssertionError('unexpected task')):
                from nonebot_plugin_harness_acp.core.acp_client import ACPClient
                client = ACPClient()
                self.assertTrue(callable(client.chat))
                self.assertFalse(any(is_protocol_module(k) for k in sys.modules))
                from nonebot_plugin_harness_acp.core.acp import ACPError, V2Client
                self.assertEqual(attempts, [])
                with self.assertRaisesRegex(ACPError, 'aiohttp, a core runtime dependency'):
                    await V2Client.connect('ws://127.0.0.1:1/acp')
                self.assertEqual(attempts, ['aiohttp'])
        finally:
            sys.meta_path.remove(blocker)
            for name in tuple(sys.modules):
                if name == 'aiohttp' or name.startswith('aiohttp.') or is_protocol_module(name):
                    del sys.modules[name]
            sys.modules.update(saved)
