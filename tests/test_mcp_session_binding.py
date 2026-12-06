"""Legacy Streamable HTTP session ownership on the existing NB MCP endpoint."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager
from nonebot_plugin_harness_acp.core.bot_registry import BotRegistry
from nonebot_plugin_harness_acp.core.message_buffer import MessageBuffer
from nonebot_plugin_harness_acp.core.session import session_manager
from nonebot_plugin_harness_acp.core.storage.image_cache import ImageCache
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.mcp.server import build_mcp_app


class McpSessionBindingTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_transport_does_not_share_sessions_between_acp_attachments(self):
        version = '2025-11-25'
        route = ('onebotv11', False, '48242', '48207')
        key = session_manager.get_session_key(*route)
        other_route = ('milky', False, '48242', '48208')
        credentials = [session_manager.issue_acp_mcp(key, route, 0, '48299'),
                       session_manager.issue_acp_mcp(session_manager.get_session_key(*other_route), other_route, 0, '48299')]
        for number, credential in enumerate(credentials):
            credential.session_id = f'test-peer-{number}'
            self.addCleanup(session_manager.revoke_acp_mcp, credential)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = MessageStore(root/'messages.sqlite')
            self.addCleanup(store.close)
            app = build_mcp_app(message_buffer=MessageBuffer(store=store, fetcher=None),
                                active_sessions=ActiveSessionManager(), bot_registry=BotRegistry(),
                                message_store=store, image_cache=ImageCache(root/'images', 1024))
            # Start the real FastMCP/SDK lifespan without a network listener.
            from contextlib import asynccontextmanager
            import asyncio

            @asynccontextmanager
            async def lifespan():
                inbound, outbound = asyncio.Queue(), asyncio.Queue()
                task = asyncio.create_task(app({'type': 'lifespan', 'asgi': {'version': '3.0'}, 'state': {}}, inbound.get, outbound.put))
                await inbound.put({'type': 'lifespan.startup'})
                self.assertEqual((await asyncio.wait_for(outbound.get(), 3))['type'], 'lifespan.startup.complete')
                try:
                    yield
                finally:
                    await inbound.put({'type': 'lifespan.shutdown'})
                    self.assertEqual((await asyncio.wait_for(outbound.get(), 3))['type'], 'lifespan.shutdown.complete')
                    await task

            async with lifespan(), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1') as client:
                async def send(credential, method, params=None, *, mcp_id=None, rpc_id=1):
                    headers = {'MCP-Protocol-Version': version, 'Accept': 'application/json, text/event-stream'}
                    if credential is not None:
                        headers['Authorization'] = f'Bearer {credential.token}'
                    if mcp_id is not None:
                        headers['Mcp-Session-Id'] = mcp_id
                    frame = {'jsonrpc': '2.0', 'method': method}
                    if rpc_id is not None:
                        frame['id'] = rpc_id
                    if params is not None:
                        frame['params'] = params
                    response = await client.post('/mcp', headers=headers, json=frame)
                    return response

                names = []
                for credential in credentials:
                    response = await send(credential, 'initialize', {'protocolVersion': version, 'capabilities': {},
                                                 'clientInfo': {'name': 'fixture', 'version': '1'}})
                    self.assertEqual(response.status_code, 200)
                    name = response.headers['Mcp-Session-Id']
                    names.append(name)
                    response = await send(credential, 'notifications/initialized', mcp_id=name, rpc_id=None)
                    self.assertEqual(response.status_code, 202)
                self.assertNotEqual(*names)
                for i in (1, 0):
                    crossed = await send(credentials[i], 'tools/list', mcp_id=names[1-i])
                    self.assertEqual(crossed.status_code, 404)
                    own = await send(credentials[i], 'tools/list', mcp_id=names[i])
                    self.assertEqual(own.status_code, 200)
                    self.assertIn('push_message', own.text)
                session_manager.clear_session(*route)
                credentials[0].closing = True
                blocked = await send(credentials[0], 'tools/list', mcp_id=names[0])
                self.assertEqual(blocked.status_code, 401)
                headers = {'MCP-Protocol-Version': version, 'Authorization': f'Bearer {credentials[0].token}'}
                crossed = await client.delete('/mcp', headers={**headers, 'Mcp-Session-Id': names[1]})
                self.assertEqual(crossed.status_code, 404)
                detached = await client.delete('/mcp', headers={**headers, 'Mcp-Session-Id': names[0]})
                self.assertEqual(detached.status_code, 200)
                self.assertIsNone(session_manager.resolve_acp_mcp(credentials[0].token))
                session_manager.revoke_acp_mcp(credentials[0])
                expired = await send(credentials[0], 'tools/list', mcp_id=names[0])
                self.assertEqual(expired.status_code, 401)
                self.assertEqual((await send(None, 'tools/list', mcp_id=names[0])).status_code, 404)
                self.assertEqual((await send(credentials[1], 'tools/list', mcp_id=names[1])).status_code, 200)
