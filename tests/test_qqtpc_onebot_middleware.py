"""OneBot ACK and NoneBot hooks through the installed SDK with offline I/O."""
import json
import unittest
from unittest.mock import patch

import nonebot
from tests.test_poke_tool import _real_bot
from tests.test_qqtpc_outbound import accepted

from nonebot.adapters.onebot.v11 import Adapter, Bot
from nonebot.adapters.onebot.v11.exception import ActionFailed
from nonebot.drivers import HTTPClientMixin, Response, URL
from nonebot.exception import MockApiException
from nonebot_plugin_alconna import Target
from nonebot_plugin_harness_acp.core.qqtpc_outbound import (
    sticker_receipt,
)

TAG = 'onebotv11'
STICKER = 'send_group_msg'


class FixtureHTTP(HTTPClientMixin):
    def __init__(self, reply):
        self.config = nonebot.get_driver().config
        self.reply = reply
        self.requests = []

    @property
    def type(self):
        return 'fixture-http'

    def on_shutdown(self, fn):
        pass

    async def request(self, req):
        self.requests.append(req)
        return Response(200, content=json.dumps(self.reply))

    async def stream_request(self, *args, **kwargs):
        raise AssertionError('unexpected stream')

    async def get_session(self, *args, **kwargs):
        raise AssertionError('unexpected session')


def sticker(bot):
    return sticker_receipt(bot, adapter_name=TAG, target=Target('54321'), raw=b'fixture')



class OneBotMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_sticker_hooks_mutate_parameters_and_replace_success_result(self):
        driver = FixtureHTTP(accepted({'message_id': 321}))
        bot = Bot(Adapter(driver), '4242')
        calls = []

        async def before(actual, api, data):
            calls.append((actual, api))
            data['group_id'] = 54322
            data['_timeout'] = 3.5

        async def after(actual, error, api, data, result):
            calls.append((actual, error, api, data['group_id'], result))
            raise MockApiException({'message_id': 654})

        with patch.object(bot.adapter.onebot_config, 'onebot_api_roots', {bot.self_id: URL('http://127.0.0.1:9/api/')}), \
             patch.object(Bot, '_calling_api_hook', {before}), patch.object(Bot, '_called_api_hook', {after}):
            result = await sticker(bot)
        self.assertEqual(result, {'message_id': 654})
        self.assertEqual(calls, [(bot, STICKER), (bot, None, STICKER, 54322, {'message_id': 321})])
        req, = driver.requests
        self.assertEqual((req.method, req.url.path, req.timeout), ('POST', '/api/' + STICKER, 3.5))
        self.assertEqual(json.loads(req.content), {'group_id': 54322, '_timeout': 3.5, 'message': [
            {'type': 'image', 'data': {'file': 'base64://Zml4dHVyZQ==', 'sub_type': 1}},
        ]})

    async def test_called_hook_sees_native_explicit_rejection_details(self):
        rejected = {'status': 'failed', 'retcode': 1400, 'wording': 'fixture denial'}
        bot, socket = _real_bot(rejected)
        seen = []

        async def after(actual, error, api, data, result):
            seen.append((actual, error, api, result))

        with patch.object(Bot, '_called_api_hook', {after}):
            with self.assertRaises(ActionFailed) as caught:
                await sticker(bot)
        self.assertEqual(seen, [(bot, caught.exception, STICKER, None)])
        self.assertEqual(caught.exception.info, {**rejected, 'echo': socket.frames[0]['echo']})
        self.assertEqual(len(socket.frames), 1)
