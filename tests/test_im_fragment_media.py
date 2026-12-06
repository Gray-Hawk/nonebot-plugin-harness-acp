"""平台 fragment 的图片类型与已登记媒体索引一致。"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401
from tests._regions import is_region, region_rows, wrap_region  # noqa: E402

from nonebot_plugin_harness_acp.core.inflight import (  # noqa: E402
    InflightRegistry,
    PendingEntry,
    make_inflight_key,
)
from nonebot_plugin_harness_acp.core.message_buffer import (  # noqa: E402
    BufferedMessage,
    build_media_address_index,
    iter_message_media,
    media_label,
)
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin  # noqa: E402

ADAPTER = "onebotv11"
GROUP_ID = "g1"
TRIGGER = "u1"
RUN_ID = "run-g"
KEY = make_inflight_key(ADAPTER, False, TRIGGER, GROUP_ID)












class MediaTypingTests(unittest.TestCase):
    """触发 fragment 的 own／quote／forward 分型与感知入库保持同序同 idx。"""

    def _fragment(self):
        from nonebot_plugin_harness_acp.handlers import message as message_mod

        with patch.object(message_mod, "_peek_event_db_id", lambda *a, **k: 501):
            return message_mod._build_current_fragment(
                now_ms=1, adapter_name=ADAPTER, group_id=GROUP_ID, user_id=TRIGGER,
                nickname="小光", msg_text="own 图 + 引用图 + 转发图",
                own_image_urls=["https://example.invalid/own.png"],
                sticker_urls=["https://example.invalid/sticker.png"],
                quote_image_urls=["https://example.invalid/quote.png"],
                forward_image_urls=["https://example.invalid/fwd.png"],
                delivery_generation=None, event_msg_id="evt-1",
            )

    def test_media_enumeration_matches_perception_order(self) -> None:
        fragment = self._fragment()
        self.assertEqual(
            [kind for kind, _u in iter_message_media(fragment)],
            ["image", "sticker", "quote", "forward_image"],
        )
        self.assertEqual(fragment.id, 501)

        line = " ".join(media_label(kind, fragment.id, index)
                        for index, (kind, _) in enumerate(iter_message_media(fragment)))
        self.assertIn("[图 m:501#0]", line)
        self.assertIn("[表情包 m:501#1]", line)
        self.assertIn("[引用图 m:501#2]", line)
        self.assertIn("[转发图 m:501#3]", line)

    def test_media_failure_note_uses_committed_media_index(self) -> None:
        from nonebot_plugin_harness_acp.handlers.message_media import _absent_media_note

        fragment = self._fragment()
        labels = build_media_address_index([fragment])
        own, _, quote, forwarded = [url for _, url in iter_message_media(fragment)]
        note = _absent_media_note(labels, requested=[own, quote, quote, forwarded],
                                  succeeded=[own, forwarded])
        self.assertEqual(note, "(引用#2 加载失败)")

    def test_negative_control_flat_image_urls_shift_quote_index(self) -> None:
        """负对照:引用图并进 image_urls 的旧构造会把它编到 #1,与入库 idx 错位。"""
        old_style = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP_ID, user_id=TRIGGER,
            nickname="小光", content="own 图 + 引用图", origin=MessageOrigin.human(),
            id=501,
            image_urls=["https://example.invalid/own.png", "https://example.invalid/quote.png"],
            sticker_urls=["https://example.invalid/sticker.png"],
        )
        old_labels = [
            media_label(kind, 501, idx)
            for idx, (kind, _u) in enumerate(iter_message_media(old_style))
        ]
        # 旧形态:引用图被当成第二张 own 图 → [图 m:501#1];感知库里的它是 quote#2
        self.assertIn("[图 m:501#1]", old_labels)
        self.assertNotIn("[引用图 m:501#2]", old_labels)

        fixed = self._fragment()
        fixed_labels = [
            media_label(kind, fixed.id, idx)
            for idx, (kind, _u) in enumerate(iter_message_media(fixed))
        ]
        self.assertIn("[引用图 m:501#2]", fixed_labels)








if __name__ == "__main__":
    unittest.main()
