"""Offline inbound media parity through the real adapters and Alconna."""
from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tests import _bootstrap  # noqa: F401

import nonebot
from nonebot.adapters.milky import Adapter as MilkyAdapter, Bot as MilkyBot
from nonebot.adapters.milky.config import ClientInfo
from nonebot.adapters.milky.event import GroupMessageEvent as MilkyEvent
from nonebot.adapters.onebot.v11 import Adapter as OneBotAdapter, Bot as OneBot
from nonebot.adapters.onebot.v11 import GroupMessageEvent as OneBotEvent
from nonebot.internal.driver import Response
from nonebot_plugin_alconna import Image, Reference, UniMessage

from nonebot_plugin_harness_acp.core import qqtpc_api
from nonebot_plugin_harness_acp.core.chat_config import parse_chat_config
from nonebot_plugin_harness_acp.handlers import message_media as media

SELF = 1000000101
PEER = 1000000111
GROUP = 1000000121
TS = 1700000000
VIDEO_URL = "https://media.example.invalid/clip.mp4"
FILE_URL = "https://media.example.invalid/archive.zip"
IMAGE_URL = "https://media.example.invalid/image.png"
HASH = "a" * 40
FORWARD_ID = "fixture-shared-forward-id"


def _seg(kind, **data):
    return {"type": kind, "data": data}


def _native_message(adapter, segments, *, self_id=SELF):
    driver = nonebot.get_driver()
    if adapter == "milky":
        bot = MilkyBot(MilkyAdapter(driver), str(self_id), ClientInfo())
        event = MilkyEvent.model_validate({
            "self_id": self_id, "time": TS,
            "data": {"message_scene": "group", "peer_id": GROUP, "sender_id": PEER,
                     "message_seq": 713, "time": TS, "segments": segments},
        })
    else:
        bot = OneBot(OneBotAdapter(driver), str(self_id))
        event = OneBotEvent.model_validate({
            "post_type": "message", "message_type": "group", "sub_type": "normal",
            "self_id": self_id, "user_id": PEER, "group_id": GROUP, "time": TS,
            "message_id": 713, "message": segments, "original_message": segments,
            "raw_message": "", "sender": {"user_id": PEER}, "font": 0,
        })
    return bot, UniMessage.generate_without_reply(event=event, bot=bot)


def _entry(kind, file_id, name, url, size=0, **extra):
    return {"kind": kind, "file_id": file_id, "name": name, "size": size,
            "url": url, "qq_message_id": None, **extra}


class AttachmentTests(unittest.TestCase):
    def test_native_file_and_video_keep_entry_shapes_and_share_file_first_budget(self):
        for adapter in ("onebotv11", "milky"):
            for file_hash in (None, HASH):
                if adapter != "milky" and file_hash is not None:
                    continue
                with self.subTest(adapter=adapter, file_hash=file_hash):
                    video = _seg("video", file="opaque-video", url=VIDEO_URL)
                    file = _seg("file", file_id="opaque-file", file_name="archive.zip",
                                file_size=21, url=FILE_URL)
                    extra = {}
                    if adapter == "milky":
                        video = _seg("video", resource_id="opaque-video", temp_url=VIDEO_URL,
                                     width=640, height=360, duration=5)
                        del file["data"]["url"]
                        if file_hash is not None:
                            file["data"]["file_hash"] = f" {file_hash} "
                        extra = {"milky_file_hash": file_hash}
                    _bot, uni = _native_message(adapter, [video, file])
                    expected_file = _entry("file", "opaque-file", "archive.zip",
                                           None if extra else FILE_URL, 21, **extra)
                    expected_video = _entry("video", "opaque-video", "video.mp4", VIDEO_URL)
                    self.assertEqual(qqtpc_api.attachment_from_segment(uni[1]), expected_file)
                    self.assertIsNone(qqtpc_api.attachment_from_segment(uni[0]))
                    self.assertEqual(qqtpc_api.video_attachment(uni[0]), expected_video)
                    self.assertEqual(media._extract_file_entries(uni, cap=2),
                                     [expected_file, expected_video])
                    capped = media._extract_file_entries(uni, cap=1)
                    self.assertEqual(capped, [expected_file])
                    self.assertEqual(media._collect_nontext_placeholders(
                        uni, file_entries=capped, file_message_id=41,
                    ), ["[文件 m:41#f0:archive.zip]", "[视频]"])


def _native_forward(adapter, *, self_id=SELF):
    data = {"forward_id": FORWARD_ID} if adapter == "milky" else {"id": FORWARD_ID}
    return _native_message(adapter, [_seg("forward", **data)], self_id=self_id)


def _forward_messages(adapter, text):
    segments = [_seg("text", text=text)]
    if adapter == "milky":
        segments.extend([
            _seg("image", resource_id="image", temp_url=IMAGE_URL, sub_type="normal"),
            _seg("video", resource_id="hidden-video"),
            _seg("video", resource_id="clip", temp_url=VIDEO_URL, width=640, height=360, duration=5),
            _seg("image", resource_id="same-image", temp_url=IMAGE_URL, sub_type="normal"),
            _seg("file", file_id="file", file_name="archive.zip", file_size=21),
            _seg("mention", user_id=PEER),
        ])
        return [{"sender_name": "Sender", "avatar_url": "", "time": TS, "segments": segments}]
    segments.extend([
        _seg("image", file="image", url=IMAGE_URL),
        _seg("video", file="hidden-video"),
        _seg("video", file="clip.mp4", url=VIDEO_URL),
        _seg("image", file="same-image", url=IMAGE_URL),
        _seg("file", name="archive.zip"),
        _seg("at", qq=str(PEER)),
    ])
    return [{"sender": {"nickname": "Sender"}, "content": segments}]


class ForwardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        media._forward_full_cache.clear()
        self.addCleanup(media._forward_full_cache.clear)

    def wire(self, bot, adapter, text, *, rejected=False, flat=False, messages=None):
        """Fixture below adapter reply decoding; only HTTP/WS I/O is replaced."""
        calls = []
        if messages is None:
            messages = _forward_messages(adapter, text)
        envelope = {"status": "failed" if rejected else "ok", "retcode": 100 if rejected else 0,
                    "data": messages if flat else {"messages": messages}}
        if adapter == "milky":
            async def request(req):
                self.assertEqual(req.method, "POST")
                calls.append((req.url.path.rsplit("/", 1)[-1], json.loads(req.content)))
                return Response(200, content=json.dumps(envelope))

            self.enterContext(patch.object(bot.adapter, "request", request))
        else:
            async def send(payload):
                request = json.loads(payload)
                calls.append((request["action"], request["params"]))
                asyncio.get_running_loop().call_soon(
                    bot.adapter._result_store.add_result, {**envelope, "echo": request["echo"]},
                )

            self.enterContext(patch.dict(bot.adapter.connections, {
                bot.self_id: Mock(send=send),
            }))
        return calls

    async def extract(self, adapter, bot, uni, **overrides):
        options = dict(number_base=3, cap=1, file_message_id=41, file_idx_base=2, file_slots=1)
        return await media._extract_forward_full(uni, bot, adapter_name=adapter, **(options | overrides))

    async def test_forward_render_and_cache_are_namespaced_by_adapter_and_receiving_bot(self):
        for adapter, self_id, text in (
            ("onebotv11", SELF, "onebot"), ("milky", SELF, "milky"),
            ("onebotv11", SELF + 1, "second bot"),
        ):
            with self.subTest(adapter=adapter, self_id=self_id):
                bot, uni = _native_forward(adapter, self_id=self_id)
                calls = self.wire(bot, adapter, text, flat=self_id != SELF)
                expected_row = _entry("video", "" if adapter == "milky" else "clip.mp4",
                                      "video.mp4" if adapter == "milky" else "clip.mp4", VIDEO_URL)
                mention = f"@{PEER}"
                expected = (
                    '<forwarded_messages count="1">\n'
                    f'Sender: {text}[转发图#3][视频][视频 m:41#f2][图片][文件:archive.zip]{mention}\n'
                    '</forwarded_messages>', [IMAGE_URL], [expected_row],
                )
                result = await self.extract(adapter, bot, uni)
                self.assertEqual(result, expected)
                result[1].clear()
                result[2][0]["file_id"] = "must not mutate cache"
                self.assertEqual(await self.extract(bot.adapter.get_name(), bot, uni), expected)
                native_call = (("get_forwarded_messages", {"forward_id": FORWARD_ID}) if adapter == "milky"
                               else ("get_forward_msg", {"id": FORWARD_ID}))
                self.assertEqual(calls, [native_call])

    async def test_rejected_forward_is_not_cached_or_retried_on_another_transport(self):
        for adapter in ("onebotv11", "milky"):
            with self.subTest(adapter=adapter):
                media._forward_full_cache.clear()
                bot, uni = _native_forward(adapter)
                calls = self.wire(bot, adapter, "rejected", rejected=True)
                self.assertEqual(await self.extract(adapter, bot, uni),
                                 ('<forwarded_messages count="?" status="fetch_failed"/>', [], []))
                self.assertEqual(len(calls), 1)
                recovery_calls = self.wire(bot, adapter, "available")
                recovered = await self.extract(adapter, bot, uni)
                self.assertIn("Sender: available", recovered[0])
                self.assertEqual(len(recovery_calls), 1)

    async def test_milky_inline_forward_uses_native_alconna_nodes_without_rpc_or_cache(self):
        for text in ("first", "next"):
            bot, uni = _native_message("milky", [_seg("forward", messages=[{
                "user_id": PEER, "name": "Inline", "segments": [
                    _seg("text", text=text), _seg("mention", user_id=PEER),
                    _seg("image", resource_id="image", temp_url=IMAGE_URL, sub_type="normal"),
                ],
            }])])
            request = self.enterContext(patch.object(bot.adapter, "request", new_callable=AsyncMock))
            self.assertEqual(await self.extract("milky", bot, uni, number_base=None), (
                f'<forwarded_messages count="1">\nInline: {text}@{PEER}[图片]\n</forwarded_messages>',
                [], [],
            ))
            request.assert_not_awaited()

    async def test_unsupported_forward_keeps_placeholder_and_legacy_v12_still_reads(self):
        bot, uni = _native_forward("onebotv11")
        calls = self.wire(bot, "onebotv11", "legacy", flat=True)
        self.assertEqual(await self.extract("unknown", bot, uni),
                         ('<forwarded_messages count="?" status="unsupported"/>', [], []))
        self.assertEqual(await self.extract("onebotv12", bot, UniMessage(Reference())),
                         (None, [], []))
        self.assertEqual(calls, [])
        # Legacy compatibility still uses the connected transport's declared identity.
        with patch.object(bot.adapter, 'get_name', return_value='OneBot V12'):
            block, _, _ = await self.extract("onebotv12", bot, uni)
        self.assertIn("Sender: legacy", block)
        self.assertEqual(calls, [("get_forward_msg", {"id": FORWARD_ID})])

    async def test_node_span_counts_omitted_nodes_without_registering_their_media(self):
        cfg = parse_chat_config({"forward_extract_max_nodes": 1})
        for adapter in ("onebotv11", "milky"):
            with self.subTest(adapter=adapter):
                bot, uni = _native_forward(adapter)
                first, = _forward_messages(adapter, "first")
                first["segments" if adapter == "milky" else "content"] = [_seg("text", text="first")]
                messages = [first, *_forward_messages(adapter, "omitted media")]
                self.wire(bot, adapter, None, messages=messages)
                with patch.object(media, "load_chat_config", return_value=cfg):
                    result = await self.extract(adapter, bot, uni)
                self.assertEqual(result, (
                    '<forwarded_messages count="2">\nSender: first\n[...另有 1 条已省略]\n</forwarded_messages>',
                    [], [],
                ))


class ImageCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_telegram_lookup_is_a_cached_fallback_to_the_alconna_url(self):
        lookup = AsyncMock(return_value=SimpleNamespace(file_path="photos/fixture.png"))
        bot = SimpleNamespace(self_id="telegram-image-fixture", get_file=lookup,
                              bot_config=SimpleNamespace(token="fixture-token"))
        file_id = "fixture-file-id"
        expected = "https://api.telegram.org/file/botfixture-token/photos/fixture.png"
        self.assertEqual(await qqtpc_api.resolve_image_segment_url(
            Image(id=file_id, url=IMAGE_URL), bot, "Telegram",
        ), IMAGE_URL)
        self.assertIsNone(await qqtpc_api.resolve_image_segment_url(
            Image(id=file_id), bot, "Discord",
        ))
        self.assertEqual(await media._extract_image_urls(UniMessage(Image(id=file_id)), bot, "Telegram"),
                         [expected])
        self.assertEqual(await media._extract_sticker_urls(
            UniMessage(Image(id=file_id, sticker=True)), bot, "Telegram",
        ), [expected])
        lookup.assert_awaited_once_with(file_id=file_id)
