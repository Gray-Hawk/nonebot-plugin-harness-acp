"""Independent behavioral controls; real adapter models, synthetic I/O only."""
import asyncio
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_qqtpc_files as f, test_qqtpc_inbound_media as n
from tests import test_milky_file_transfer as transfer
from tests.test_poke_tool import _real_bot
from tests.test_qqtpc_outbound import land_run
from nonebot.adapters.onebot.v11 import Adapter, Bot, GroupMessageEvent
from nonebot.drivers import HTTPClientMixin, Response
from nonebot_plugin_alconna import Target
from nonebot_plugin_harness_acp import mcp
from nonebot_plugin_harness_acp.core import outbound, prompt_builder
from nonebot_plugin_harness_acp.core.active_session import AnchorRecord, Participant
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.core.delivery_ledger import DeliveryLedger
from nonebot_plugin_harness_acp.core.file_config import FileConfig
from nonebot_plugin_harness_acp.core.inflight import make_inflight_key
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.handlers import message, message_media as media, message_turns

seg = n._seg
GROUP = str(f.GROUP)

def ob_event(mid, *segments, self_id=f.SELF, user=f.PEER, group=f.GROUP):
    return GroupMessageEvent.model_validate(dict(post_type='message', message_type='group',
        sub_type='normal', self_id=self_id, user_id=user, group_id=group, time=1700000000,
        message_id=mid, message=list(segments), original_message=list(segments), raw_message='',
        sender={'user_id':user}, font=0, to_me=True))

def forward_node(tag, *parts, author='A'):
    if tag == 'onebotv11':
        return {'sender': {'nickname': author}, 'content': list(parts)}
    return {'sender_name': author, 'avatar_url': '', 'time': 1700000000, 'segments': list(parts)}

class AttachmentNeighbors(f.FileFixture):
    def record(self, *entries):
        return self.store.append(BufferedMessage(ts=1700000000, adapter='onebotv11',
            group_id=GROUP, user_id=str(f.PEER), nickname='fixture', content='attachments',
            origin=MessageOrigin.human(), qq_message_id=str(f.MSG), file_entries=[dict(
                name=f.NAME, size=len(f.DATA), url=f.EXPIRED, qq_message_id=str(f.MSG),
                kind='file', **{'file_id': name}) for name in entries]))

    def stub_forward(self, *parts):
        no_grant = {('get_group_file_url', (('file_id', file_id), ('group_id', f.GROUP))): {}
                    for file_id in ('file-A','file-B',f.NEW_ID)}
        self.stub('onebotv11', {**no_grant, ('get_msg', (('message_id',f.MSG),)): {
            'message_id':f.MSG,'message_type':'group','group_id':f.GROUP,'sender':{'user_id':f.PEER},
            'message': list(parts)}})

    async def fetch(self, mid, idx=0, scope=f.SCOPE):
        return (await f.get_message_files_impl(f.GetMessageFilesInput(refs=[dict(message_id=mid,idx=idx)]),
            store=self.store, cache=self.cache, downloader=self.downloader,
            bot_resolver=lambda *_:self.bots['onebotv11'], scope=scope)).results[0]

    def row(self, mid, idx=0):
        with closing(f.MessageStore(self.store._db_path)) as reopened:
            return reopened.get_message_files([mid])[mid][idx]

    async def test_legacy_onebot_exact_file_still_recovers(self):
        mid = self.record('file-A')
        db = self.store._db_path
        self.store.close()
        with closing(sqlite3.connect(db)) as c:
            if 'kind' in {row[1] for row in c.execute('PRAGMA table_info(message_files)')}:
                c.execute('ALTER TABLE message_files DROP COLUMN kind')
        self.store = f.MessageStore(db)
        self.addCleanup(self.store.close)
        self.stub_forward(seg('file', file_id='file-A', name=f.NAME, url=f.FRESH))
        result = await self.fetch(mid)
        row = self.row(mid)
        ops = [c.args[0] for c in self.apis['onebotv11'].await_args_list]
        print('legacy (available,kind,id,status) =', (result.available,row.get('kind'),row['file_id'],row['status']), 'RPCs=', ops, flush=True)
        self.assertTrue(result.available, result.error)
        self.assertEqual((row['file_id'],row['sha256'],Path(result.local_path).read_bytes()),
                         ('file-A',sha256(f.DATA).hexdigest(),f.DATA))

    async def test_known_file_id_does_not_take_the_same_name_siblings_url(self):
        mid = self.record('file-B', 'file-A')
        self.stub_forward(seg('file', file_id='file-B', name=f.NAME, url=f.FRESH),
                          seg('file', file_id='file-A', name=f.NAME, url=f.EXPIRED))
        first = await self.fetch(mid, 1)
        cached = await self.fetch(mid, 1)
        denied = await self.fetch(mid, 1, scope=None)
        row = self.row(mid, 1)
        print('original A; returned=', first.available, 'reopened (kind,id,status)=',
            (row.get('kind'),row['file_id'],row['status']), 'cache repeated=', cached.available,
            'denied=', denied.reason, 'sibling fixture bytes=',cached.local_path and Path(cached.local_path).read_bytes(), flush=True)
        self.assertEqual(denied.reason, 'not_found')
        self.assertEqual((first.available,cached.available,row['file_id']), (False,False,'file-A'))

    async def test_failed_file_recovery_does_not_rewrite_authoritative_id(self):
        mid = self.record('file-A')
        self.stub_forward(seg('file', file_id=f.NEW_ID, name=f.NAME, url=f.EXPIRED))
        result = await self.fetch(mid)
        row = self.row(mid)
        print('failed refresh (available, kind, id, url, status)=',
            (result.available,row.get('kind'),row['file_id'],row['url'],row['status']), flush=True)
        self.assertFalse(result.available)
        self.assertEqual(row['file_id'], 'file-A')

    async def test_cached_file_has_the_committed_digest_and_size(self):
        mid = self.record('file-A')
        self.stub_forward(seg('file', file_id='file-A', name=f.NAME, url=f.FRESH))
        result = await self.fetch(mid)
        self.assertTrue(result.available)
        path = Path(result.local_path)
        row = self.row(mid)
        self.assertEqual((row['sha256'],row['actual_size']), (sha256(f.DATA).hexdigest(),len(f.DATA)))
        self.assertEqual(path.read_bytes(),f.DATA)
        path.unlink()
        calls = len(self.http)
        rechecked = await self.fetch(mid)
        actual = Path(rechecked.local_path).read_bytes() if rechecked.available else None
        print('evicted cache (reported, actual size, digest matches, new fetches)=',
              (rechecked.actual_size, len(actual) if actual is not None else None,
               actual is not None and sha256(actual).hexdigest() == rechecked.sha256, len(self.http)-calls),flush=True)
        self.assertTrue(rechecked.available, rechecked.error)
        self.assertEqual((len(actual),sha256(actual).hexdigest()),(rechecked.actual_size,rechecked.sha256))
        self.assertEqual(self.http[calls:], [f.FRESH])

class NativeForwardNeighbors(unittest.IsolatedAsyncioTestCase):
    setUp = n.ForwardTests.setUp
    wire = n.ForwardTests.wire
    extract = n.ForwardTests.extract

    async def test_ordered_broadcast_mention_parity(self):
        bodies = {}
        for tag in ('onebotv11','milky'):
            bot, uni = n._native_forward(tag)
            mention = seg('at', qq='all') if tag == 'onebotv11' else seg('mention_all')
            img = seg('image', file='img', url=n.IMAGE_URL) if tag == 'onebotv11' else seg('image', resource_id='img', temp_url=n.IMAGE_URL)
            self.wire(bot,tag,None,messages=[forward_node(tag,seg('text',text='before '),mention,img,seg('text',text=' after'))])
            bodies[tag] = (await self.extract(tag,bot,uni))[0]
        print('broadcast parity', bodies, flush=True)
        self.assertEqual(bodies['onebotv11'],bodies['milky'])
        self.assertIn('before @all[转发图#3] after',bodies['milky'])

    async def test_char_omitted_node_media_does_not_become_addressable(self):
        for tag in ('onebotv11','milky'):
            with self.subTest(tag=tag):
                bot, uni = n._native_forward(tag)
                image = seg('image', file='img', url=n.IMAGE_URL) if tag == 'onebotv11' else seg('image', resource_id='img', temp_url=n.IMAGE_URL)
                video = seg('video', file='vid', url=n.VIDEO_URL) if tag == 'onebotv11' else seg('video', resource_id='vid', temp_url=n.VIDEO_URL)
                self.wire(bot,tag,None,messages=[forward_node(tag,seg('text',text='shown')),
                    forward_node(tag,seg('text',text='hidden-caption'),image,video)])
                with patch.object(media,'load_chat_config',return_value=parse_chat_config({'forward_extract_max_chars': 12})):
                    block, images, videos = await self.extract(tag,bot,uni)
                print('char truncation',tag,repr(block),'registered',images,[v['url'] for v in videos], flush=True)
                self.assertIn('字符上限截断',block)
                self.assertNotIn('hidden-caption',block)
                self.assertEqual((images,videos),([],[]))

class IngressNeighbors(unittest.IsolatedAsyncioTestCase):
    setUp = transfer.MilkyFileTransferTests.setUp
    ingest = transfer.MilkyFileTransferTests.ingest

    def forward(self, text, url=n.VIDEO_URL):
        return {'messages':[forward_node('milky',seg('text',text=text),seg('video',resource_id='v',temp_url=url))]}

    async def test_failed_perception_forward_retries_display_only_on_same_route(self):
        self.enterContext(patch.object(media,'_forward_full_cache',{}))
        ev = transfer.group_event(seg('text',text='Question'),seg('forward',forward_id=n.FORWARD_ID),seq=815)
        ev.to_me = True
        self.api.side_effect = [RuntimeError('fixture temporary read failure'), self.forward('became readable')]
        await self.ingest(ev)
        payload = self.dispatch.call_args.kwargs
        stored, = self.store.get_recent('milky',GROUP,10)
        rows = self.store.get_message_files([stored.id]).get(stored.id,[])
        print('first read fails then recoverable:',self.api.await_count,repr(payload['msg_text']), 'db attachments=',rows,flush=True)
        self.assertEqual(rows,[])
        self.assertIn('became readable',payload['msg_text'])
        self.assertNotIn('#f',payload['msg_text'])
        self.assertEqual(self.api.await_count,2)

    async def test_hot_reload_cannot_shift_committed_forward_file_indices(self):
        self.enterContext(patch.object(media,'_forward_full_cache',{}))
        ev = transfer.group_event(transfer.milky_file('one'),transfer.milky_file('two'),
                                  seg('forward',forward_id=n.FORWARD_ID),seq=815)
        ev.to_me = True
        self.api.side_effect = [self.forward('forwarded'),self.forward('forwarded')]
        with patch.object(media,'load_file_config',return_value=FileConfig(max_files_per_message=3)):
            await self.ingest(ev,trigger=False)
        with patch.object(media,'load_file_config',return_value=FileConfig(max_files_per_message=1)):
            await self.ingest(ev,perceive=False)
        payload = self.dispatch.call_args.kwargs
        stored, = self.store.get_recent('milky',GROUP,10)
        entries = self.store.get_message_files([stored.id])[stored.id]
        local = payload['fragments'][0].file_entries
        current_file_context = prompt_builder.render_current_rows(payload['fragments'], is_private=False)
        print('hot reload stored=',[(i['idx'],i['file_id'],i['url']) for i in entries], 'fragment=',
              [(j,i['file_id'],i['url']) for j,i in enumerate(local)],'current=',repr(payload['msg_text']),
              'final file context=',current_file_context,flush=True)
        self.assertIn(f'[视频 m:{stored.id}#f2]',current_file_context)
        self.assertNotIn(f'#f1]',current_file_context)
        self.assertEqual([i['url'] for i in local],[i['url'] for i in entries])
        self.assertIn(f'forwarded[视频 m:{stored.id}#f2]',payload['msg_text'])

    async def test_shared_window_and_debounce_do_not_disable_same_route_quote(self):
        group, peer, anchor_mid = f.GROUP,f.PEER,410
        ob, _ = n._native_message('onebotv11',[seg('text',text='setup')])
        await self.ingest(ob_event(anchor_mid,seg('text',text='OneBot anchor')),bot=ob,trigger=False)
        anchor, = self.store.get_recent('onebotv11',GROUP,10)
        session = mcp.active_sessions.trigger('onebotv11',GROUP,str(peer),now_ms=message._now_ms())
        session.anchor_guest = AnchorRecord([Participant(str(peer),'fixture',1)],'anchor',1,m_id=anchor.id,platform_message_id=str(anchor_mid))
        self.assertIs(mcp.active_sessions.get('milky',GROUP),session)
        self.assertEqual(make_inflight_key('onebotv11',False,str(peer),GROUP),make_inflight_key('milky',False,str(peer),GROUP))
        self.assertEqual(message_turns._quote_anchor_starter('onebotv11',GROUP,anchor_mid),str(peer))
        self.assertIsNone(message_turns._quote_anchor_starter('milky',GROUP,anchor_mid))
        from nonebot_plugin_harness_acp.core.approvals import admin_user_ids
        self.assertEqual(admin_user_ids({f'onebotv11:{peer}'},'milky'), [str(peer)])
        payload = dict(adapter_name='onebotv11', bot=ob, replied_msg_id=None, msg_text='first',
                       is_direct=True,addressed_to_bot=True,ephemeral=False,now_ms=1)
        from nonebot_plugin_harness_acp.handlers.message_perception import _merge_fragment_payload
        other = Bot(ob.adapter, str(f.SELF + 1))
        _merge_fragment_payload(payload,dict(payload,bot=other,replied_msg_id=anchor_mid,msg_text='other bot'))
        after_other = payload['replied_msg_id']
        _merge_fragment_payload(payload,dict(payload,replied_msg_id=anchor_mid,msg_text='same route'))
        print('shared scope, same transport: different receiving bot quote=',after_other,'same=',payload['replied_msg_id'],flush=True)
        self.assertIsNone(after_other)
        self.assertEqual(payload['replied_msg_id'],anchor_mid)

class HTTPDriver(HTTPClientMixin):
    def __init__(self, reply):
        import nonebot
        self.config = nonebot.get_driver().config
        self.reply = reply
        self.frames = []
    @property
    def type(self): return 'offline-http'
    def on_shutdown(self, fn): pass
    async def request(self, req):
        self.frames.append((req.method,req.url.path,json.loads(req.content)))
        if isinstance(self.reply,Exception): raise self.reply
        return Response(200, content=json.dumps(self.reply))
    async def stream_request(self, *args, **kwargs): raise AssertionError('unexpected streaming')
    def get_session(self, *args, **kwargs): raise AssertionError('unexpected session')

class AckNeighbors(unittest.IsolatedAsyncioTestCase):
    async def send(self, bot, delivery):
        with patch.object(outbound,'get_bot_nickname',return_value='Fixture'), patch.object(
            outbound,'load_misc_config',return_value=SimpleNamespace(max_length=24)),patch.object(
            outbound,'load_chat_config',return_value=SimpleNamespace(long_reply_forward=True)):
            return await outbound.send_text_with_media(bot=bot,target=Target(GROUP),
                text='@12345 '+'sample '*20, adapter_name='onebotv11',reply_qq_message_id='77',
                reply_at_user_id='99999',media_urls=[n.IMAGE_URL],delivery=delivery)

    async def test_full_forward_ack_matrix(self):
        options = [('accepted',{'status':'ok','retcode':0,'data':{'message_id':321}},True,'sent',['321']),
                   ('no-id',{'status':'ok','retcode':0,'data':None},True,'sent',[]),
                   ('rejected',{'status':'failed','retcode':1200,'data':None},False,'unknown',[]),
                   ('lost',TimeoutError('synthetic lost acknowledgement'),False,'unknown',[])]
        for route in ('ws','http'):
            for label,ack,ok,state,ids in options:
                with self.subTest(route=route,ack=label), TemporaryDirectory() as directory:
                    if route=='ws':
                        bot,socket = _real_bot(ack if isinstance(ack,dict) else {})
                        driver = HTTPDriver({'status':'ok','retcode':0,'data':{'message_id':999}})
                        bot.adapter._driver = driver  # offer a separate HTTP path to catch fallthrough
                        async def fixture_wire(payload):
                            frame = json.loads(payload)
                            socket.frames.append(frame)
                            if isinstance(ack, dict):
                                wire_ack = json.loads(json.dumps({**ack, 'echo': frame['echo']}))
                                asyncio.get_running_loop().call_soon(bot.adapter.json_to_event, wire_ack)
                        socket.send = fixture_wire
                    else:
                        driver = HTTPDriver(ack)
                        bot = Bot(Adapter(driver),str(f.SELF))
                    from nonebot.drivers import URL
                    with patch.object(bot.adapter.onebot_config,'onebot_api_roots',{bot.self_id:URL('http://127.0.0.1:9/fixture/')}), patch.object(driver.config,'api_timeout',.02):
                        db = Path(directory)/'ledger.db'
                        ledger = DeliveryLedger(db)
                        land_run(ledger,run_id='review')
                        ctx = outbound.DeliveryContext(ledger,'review','primary:0')
                        first = await self.send(bot,ctx)
                        again = await self.send(bot,ctx)
                        ledger.close()
                    with closing(DeliveryLedger(db)) as reopened:
                        row = reopened.get_component(run_id='review',component_id='primary:0')
                    if route=='ws':
                        self.assertEqual(driver.frames,[])
                        frame, = socket.frames
                        action, params = frame['action'],frame['params']
                    else:
                        (method,path,params), = driver.frames
                        self.assertEqual((method,path.rsplit('/',1)[0]),('POST','/fixture'))
                        action = path.rsplit('/',1)[1]
                    packed = sha256(json.dumps(params,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                    print('ACK',route,label,'result',first.ok,first.msg_ids,'replay',again.ok,
                          'reopened',row['state'],row['attempt_count'],row['msg_ids'],'params-sha256',packed,flush=True)
                    self.assertEqual(action,'send_group_forward_msg')
                    self.assertEqual(params['group_id'],f.GROUP)
                    self.assertEqual([x['type'] for x in params['messages'][0]['data']['content']][:4],['reply','at','text','at'])
                    self.assertEqual(params['messages'][-1]['data']['content'][-1]['type'],'image')
                    self.assertEqual((first.ok,first.msg_ids,again.ok,row['state'],row['attempt_count'],row['msg_ids']),
                                     (ok,ids,ok,state,1,ids))

    async def test_onebot_calling_api_hook_retained_for_forward(self):
        from nonebot.exception import MockApiException
        bot, sock = _real_bot({'status':'ok','retcode':0,'data':{'message_id':321}})
        seen = []
        async def cancel(bot,api,data):
            if api == 'send_group_forward_msg':
                seen.append(api)
                raise MockApiException({'message_id':654})
        with patch.object(Bot,'_calling_api_hook',{cancel}):
            result = await self.send(bot,None)
        print('forward hook:',seen,'fixture frames:',len(sock.frames),'receipt:',result.msg_ids,flush=True)
        self.assertEqual((seen,len(sock.frames),result.msg_ids),(['send_group_forward_msg'],0,['654']))

if __name__ == '__main__':
    unittest.main()