"""Memory observations use the committed source and the real protocol clients."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from tests.test_acp_v2_wire import handshake, peer, answer, update
from nonebot_plugin_harness_acp.core.acp.v2 import V2Client
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.handlers import message_turns as turns
from nonebot_plugin_harness_acp.memory.ingest import SummaryPage, SummaryPageItem


class MemoryWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_standard_fallback_uses_committed_nb_rows_in_scope_not_rendered_echo(self):
        from types import SimpleNamespace
        from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
        from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
        from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
        from nonebot_plugin_harness_acp.memory.store import MemoryStore
        from nonebot_plugin_harness_acp.memory.ingest import MemoryIngestor
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.subTest(stage='source'):
                messages = MessageStore(root/'messages.sqlite')
                self.addCleanup(messages.close)
                def append(group, content):
                    return messages.append(BufferedMessage(ts=10, adapter='milky', group_id=group,
                                                            user_id='42', nickname='u', content=content,
                                                            origin=MessageOrigin.human()))
                mid = append('7', 'legitimate text')
                foreign = append('8', 'foreign text')
                ledger = DeliveryLedger(root/'delivery.sqlite')
                self.addCleanup(ledger.close)
                ledger.register_intent(delivery_id='d', idempotency_key='k', scope_key='qqtpc:group:7',
                                       session_key='nb', delivery_generation=0, source_event_id=None, transport='standard')
                ledger.publish_delivery(delivery_id='d', plan=None, components=(), session_id='s',
                                        prompt_id=None, admission_id=None, execution_generation=None)
                store = MemoryStore(root/'facts.sqlite')
                self.addCleanup(store.close)
                result = SimpleNamespace(run_id='d', raw_text='untrusted output m:999', acp_memory_sources=())
                service = AsyncMock(started=True)
                async def ingest(key, *, logical_scope, source):
                    return await MemoryIngestor(store, session_id=key, logical_scope=logical_scope, source=source).pull()
                service.ingest_session.side_effect = ingest
                pending = []
                with patch.object(turns, 'plugin_config', SimpleNamespace(agent_memory_enabled=True)), \
                     patch.object(turns, '_memory_service', return_value=service), \
                     patch.object(turns, '_mcp', SimpleNamespace(delivery_ledger=ledger, message_store=messages)), \
                     patch.object(turns, 'spawn_bg_task', side_effect=lambda coro, **_: pending.append(coro)):
                    for msg in (f'm:{foreign}', 'm:999', f'm:{mid}', f'm:{mid}'):
                        turns._schedule_memory_ingest(result=result, natural=True, scope='qqtpc:group:7', message_id=msg)
                self.assertEqual(len(pending), 2)
                for work in pending:
                    await work
                key = 'nb-transcript:nb'
                self.assertEqual(store.get_cursor(key).last_row_id, mid)
                self.assertEqual(store.get_summary(key, mid).content, f'm:{mid} legitimate text')
                self.assertEqual(store.stats().summaries, 1)

    async def test_database_catalog_rejects_quoted_nonexistent_message_id(self):
        from nonebot_plugin_harness_acp.memory.extract import ExtractionPipeline
        from nonebot_plugin_harness_acp.memory.models import FactDraft, FactSource
        from nonebot_plugin_harness_acp.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / 'facts.sqlite')
            self.addCleanup(store.close)
            row = store.record_summary('s', 1, logical_scope='qqtpc:group:7', content='m:7 真相').summary
            extractor = AsyncMock()
            extractor.extract.return_value = {'facts': [{'text': '真相', 'kind': 'preference',
                                                          'confidence': .98, 'sources': ['m:7']}]}
            pipe = ExtractionPipeline(store, extractor, source_resolver=lambda refs, scope: {})
            result = await pipe.process(row)
            self.assertEqual([r.reason for r in result.quarantined], ['unknown_source'])
            self.assertEqual(store.stats().active, 0)
            good = store.add_fact(FactDraft(text='现有事实', kind='preference', scope='qqtpc:group:7',
                                            sources=(FactSource(message_id='m:1', scope='qqtpc:group:7'),))).fact
            extractor.extract.return_value['facts'][0]['relation'] = {'type': 'supersede', 'target_fact_id': good.fact_id}
            second = store.record_summary('s', 2, logical_scope='qqtpc:group:7', content='m:7 伪造替换').summary
            self.assertEqual((await pipe.process(second)).superseded, 0)
            self.assertIsNone(store.get_fact(good.fact_id).superseded_by)

    async def test_completed_compaction_chunks_and_replay_are_exposed_only_after_success(self):
        from nonebot_plugin_harness_acp.core.acp.v2 import _WebSocket
        send0, receive0 = _WebSocket.send, _WebSocket.receive

        async def send(transport, text):
            print('\nTX', json.dumps({'line': text}), flush=True)
            await send0(transport, text)

        async def receive(transport):
            text = await receive0(transport)
            if text is not None:
                print('RX', json.dumps({'line': text}), flush=True)
            return text

        async def script(ws):
            await handshake(ws, capabilities={'session': {}})
            new = await ws.receive_json(timeout=2)
            await answer(ws, new, {'sessionId': 's'})
            replay = await ws.receive_json(timeout=2)
            try:
                self.assertEqual(replay['params']['replayFrom'], {'type': 'start'})
                await update(ws, 's', 'compaction_update', compactionId='opaque', status='in_progress')
                await update(ws, 's', 'compaction_summary_chunk', compactionId='opaque',
                             content={'type': 'text', 'text': 'm:7 real '})
                await update(ws, 's', 'compaction_summary_chunk', compactionId='opaque',
                             content={'type': 'text', 'text': 'fixture'})
                await update(ws, 's', 'compaction_update', compactionId='opaque', status='completed')
                await update(ws, 's', 'compaction_update', compactionId='not-completed', status='failed',
                             summary=[{'type': 'text', 'text': 'never ingest'}])
                await update(ws, 's', 'replay_complete')
                await answer(ws, replay, {})
            except BaseException:
                await ws.close()
                raise

        with patch.object(_WebSocket, 'send', send), patch.object(_WebSocket, 'receive', receive):
            async with peer(script) as url:
                wire = await V2Client.connect(url, timeout=2)
                self.addAsyncCleanup(wire.close)
                sid = await wire.new_session('/fixture')
                await wire.resume_session(sid, '/fixture', replay=True)
                self.assertEqual(wire.completed_compactions(sid), (('opaque', 'm:7 real fixture'),))

    async def test_acp_source_fetch_cannot_write_after_clear(self):

        from nonebot_plugin_harness_acp.memory.ingest import IngestError
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeliveryLedger(Path(tmp)/'delivery.sqlite')
            self.addCleanup(ledger.close)
            ledger.register_intent(delivery_id='d', idempotency_key='k', scope_key='qqtpc:group:7',
                                   session_key='nb', delivery_generation=0, source_event_id=None, transport='standard')
            ledger.publish_delivery(delivery_id='d', plan=None, components=(), session_id='s',
                                    prompt_id='p', admission_id=None, execution_generation=None)
            service = AsyncMock()
            service.started = True
            async def inspect(key, *, logical_scope, source):
                self.assertEqual(logical_scope, 'qqtpc:group:7')
                with self.assertRaises(IngestError):
                    await source.fetch(session_key=key, after_id=0, limit=20)
            service.ingest_session.side_effect = inspect
            async def fetch(*, session_key, after_id, limit):
                ledger.fence_scope_generation('qqtpc:group:7', fence_generation=1)
                body = 'fixture'
                return SummaryPage((SummaryPageItem(1, session_key, body, content_sha256=sha256(body.encode()).hexdigest()),), False, 1)
            from types import SimpleNamespace

            result = SimpleNamespace(run_id='d', acp_memory_sources=(('acp-key', SimpleNamespace(fetch=fetch)),))
            tasks = []
            with patch.object(turns, 'plugin_config', SimpleNamespace(agent_memory_enabled=True)), \
                 patch.object(turns, '_memory_service', return_value=service), \
                 patch.object(turns, '_mcp', SimpleNamespace(delivery_ledger=ledger, message_store=None)), \
                 patch.object(turns, 'spawn_bg_task', side_effect=lambda coro, **_: tasks.append(coro)):
                turns._schedule_memory_ingest(result=result, natural=True, scope='qqtpc:group:7')
                self.assertEqual(len(tasks), 1)
                await tasks[0]
            service.ingest_session.assert_awaited_once()
