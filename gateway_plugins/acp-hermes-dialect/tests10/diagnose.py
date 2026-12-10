"""Diagnose why the pre_llm_call receipt never resolves for a standard prompt."""
import asyncio
import json
import sys

from ._harness import admissions, call, runtime, socket, user_rows


async def main():
    async with runtime() as (client, authority, requests, _release):
        store = authority.persistence
        async with socket(client) as ws:
            await call(ws, 'initialize', {'protocolVersion': 2, 'info': {'name': 'f', 'version': '1'}, 'capabilities': {}})
            sid = (await call(ws, 'session/new', {'cwd': '/tmp', 'mcpServers': []}))['result']['sessionId']
            reply = await call(ws, 'session/prompt', {'sessionId': sid, 'idempotencyKey': 'diag-1',
                                                      'prompt': [{'type': 'text', 'text': 'diagnose me'}]}, timeout=30)
        print(json.dumps({
            'reply': reply,
            'session': sid,
            'admissions': admissions(store, sid),
            'user_rows': [{'id': row.id, 'platform_message_id': row.platform_message_id,
                           'content': row.content, 'display_metadata': row.display_metadata}
                          for row in user_rows(store, sid)],
            'model_calls': len(requests),
        }, ensure_ascii=False, indent=2, default=str))


asyncio.run(main())
sys.exit(0)
