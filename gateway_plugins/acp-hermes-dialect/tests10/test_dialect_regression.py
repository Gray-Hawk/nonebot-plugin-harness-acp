"""Private dialect regression on the real 1.0 loader: new, prompt events, resume.

The 0.23 suite asserted against ``hermes_state_runtime``/``authority.db``; this module
keeps the same wire assertions and reads the same facts through the 1.0 store instead.
"""
import asyncio
import unittest

from ._harness import DIALECT_TOKEN, Peer, runtime, socket as standard_socket, user_rows

PROTOCOL = 'hermes-acp-dialect-v1'
PATH = '/acp/hermes-dialect'
DIALECT = {'dialect': 'hermes-acp-dialect', 'dialectVersion': 1}
EXTENSION = 'nousresearch.com/hermesDialect'
INITIALIZE = {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'}, 'capabilities': {},
              '_meta': {EXTENSION: DIALECT}}


def socket(client):
    return client.ws_connect(PATH, protocols=(PROTOCOL,),
                             headers={'Authorization': f'Bearer {DIALECT_TOKEN}'})


def prompt(sid, key, text='same text'):
    return {'sessionId': sid, 'prompt': [{'type': 'text', 'text': text}],
            '_meta': {'nousresearch.com/turn': {'requestId': key}}}


def event_is(frame, kind, key):
    return (frame.get('method') == '_hermes/event' and frame['params']['type'] == kind
            and frame['params']['requestId'] == key)


async def receive_matching(ws, predicate, collected, timeout=20):
    async with asyncio.timeout(timeout):
        while True:
            frame = await ws.receive_json()
            if predicate(frame):
                return frame
            collected.append(frame)


class NativeEvents(unittest.IsolatedAsyncioTestCase):
    async def test_new_reserves_a_session_and_the_prompt_projects_native_events(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                await ws.send_json({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': INITIALIZE})
                init = await ws.receive_json()
                self.assertIn('result', init, init)
                extension = init['result']['capabilities']['_meta'][EXTENSION]
                self.assertTrue(extension['sessionNew'])
                self.assertTrue(extension['nativeEvents'])
                await ws.send_json({'jsonrpc': '2.0', 'id': 2, 'method': 'session/new',
                                    'params': {'cwd': '/tmp'}})
                reply = await receive_matching(ws, lambda f: f.get('id') == 2, [])
                sid = reply['result']['sessionId']
                self.assertRegex(sid, r'^acpd-[a-f0-9]{32}$')
                row = store.sessions.get(sid)
                self.assertIsNotNone(row, 'session/new did not reserve a native session')
                self.assertEqual(row.as_session_row()['source'], 'api_server')
                self.assertEqual(user_rows(store, sid), [])
                frames = []
                await ws.send_json({'jsonrpc': '2.0', 'id': 3, 'method': '_hermes/submit',
                                    'params': prompt(sid, 'demo-request')})
                receipt = await receive_matching(ws, lambda f: f.get('id') == 3, frames)
                self.assertIn('result', receipt, receipt)
                self.assertEqual(receipt['result']['metadata'],
                                 {'receiptKind': 'nativeAdmission', 'standardInsertionReceipt': False})
                self.assertEqual(receipt['result']['status'], 'queued')
                aid = receipt['result']['admissionId']
                release.set()
                done = await receive_matching(ws, lambda f: event_is(f, 'message.complete', 'demo-request'), frames)
                start, = [frame for frame in frames if event_is(frame, 'message.start', 'demo-request')]
                for event in (start, done):
                    self.assertEqual((event['params']['sessionId'], event['params']['admissionId']), (sid, aid))
                    self.assertGreater(event['params']['executionGeneration'], 0)
                self.assertEqual(done['params']['payload']['outcome'], 'completed', done)
                self.assertIn('fixture reply', done['params']['payload']['text'])
                self.assertTrue(requests)
            rows = [(row.platform_message_id, row.content) for row in user_rows(store, sid)]
            self.assertEqual(rows, [(aid, 'same text')])

    async def test_resume_reattaches_real_work_after_disconnect(self):
        async with runtime(hold=True) as (client, authority, requests, release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                sid = (await peer.call('session/new', {'cwd': '/tmp'}))['result']['sessionId']
                got = (await peer.call('_hermes/submit', prompt(sid, 'running')))['result']
                await peer.event('message.start', 'running')
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', INITIALIZE)
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp'})
                self.assertIn('result', resumed, resumed)
                snapshot = resumed['result']['_meta']['nousresearch.com/liveSnapshot']
                self.assertIs(snapshot['eventsReplayed'], False)
                self.assertEqual(snapshot['executionState'], 'running')
                self.assertEqual([(item['admissionId'], item['requestId']) for item in snapshot['pending']],
                                 [(got['admissionId'], 'running')])
                release.set()
                done = await peer.event('message.complete', 'running')
                self.assertEqual(done['admissionId'], got['admissionId'])
            self.assertEqual(len(requests), 1)
            self.assertEqual(store.sessions.get(sid).as_session_row()['source'], 'api_server')


if __name__ == '__main__':
    unittest.main()
