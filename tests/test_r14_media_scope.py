"""Session-bound media references use the committed chat owner on both QQ transports."""
import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.mcp.tools.get_message_files import (
    FileRef, GetMessageFilesInput, get_message_files_impl,
)
from nonebot_plugin_harness_acp.mcp.tools.get_message_images import (
    GetMessageImagesInput, get_message_images_impl,
)


class ScopedMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_media_authority(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = MessageStore(root / 'messages.db')
        self.addCleanup(store.close)
        blob = b'fixture attachment'
        path = root / 'fixture.txt'
        path.write_bytes(blob)
        png_file = BytesIO()
        Image.new('RGB', (2, 2)).save(png_file, 'PNG')
        png = png_file.getvalue()
        sha = hashlib.sha256(blob).hexdigest()
        image_sha = hashlib.sha256(png).hexdigest()

        def put(adapter, user, group, *, bot=False, owner=None, kind='image'):
            mid = store.append(BufferedMessage(
                ts=1, adapter=adapter, group_id=group, user_id=user, nickname='fixture', content='media',
                origin=MessageOrigin.bot_output() if bot else MessageOrigin.human(),
                is_bot=bot, private_owner_id=owner,
                file_entries=[dict(idx=0, name=path.name, size=len(blob), url='')],
                image_urls=['fixture.png'] if kind == 'image' else [],
                sticker_urls=['fixture.png'] if kind == 'sticker' else [],
            ))
            store.update_image_sha(mid, 0, image_sha, 'image/png')
            self.assertTrue(store.update_file_download(mid, 0, sha256=sha, local_path=str(path), actual_size=len(blob)))
            return mid

        session = SessionManager()
        for adapter, other in [('onebotv11', 'milky'), ('milky', 'onebotv11')]:
            rows = [put(other, '42', None), put(other, '99', None, bot=True, owner='42', kind='sticker'),
                    put(other, '43', None), put(other, '99', None, bot=True),
                    put(other, '42', '7'), put(other, '42', '8'), put('qq', '42', None)]
            for private, permitted in [(True, {0, 1}), (False, {4})]:
                route = adapter, private, '42', None if private else '7'
                scope = CallerScope('acp-session', acp=session.issue_acp_mcp(session.get_session_key(*route), route, 0, '99'))
                for pos, mid in enumerate(rows):
                    with self.subTest(adapter=adapter, private=private, pos=pos):
                        file = (await get_message_files_impl(GetMessageFilesInput(refs=[FileRef(message_id=mid, idx=0)]),
                            store=store, cache=None, downloader=None, bot_resolver=None, scope=scope)).results[0]
                        items = await get_message_images_impl(GetMessageImagesInput(message_ids=[mid], adapter=adapter),
                            store=store, cache=SimpleNamespace(get_bytes=lambda _: (png, 'image/png')), scope=scope)
                        image, = json.loads(items[0].text)['results']
                        self.assertEqual((file.available, image['available']), (pos in permitted,) * 2)
                        if pos in permitted:
                            self.assertEqual(file.sha256, sha)
                            self.assertEqual(image['kind'], 'sticker' if pos == 1 else 'image')
                        else:
                            self.assertEqual((file.reason, image['reason']), ('not_found', 'not_found'))
