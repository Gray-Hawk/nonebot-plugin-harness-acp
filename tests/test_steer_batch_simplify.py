"""Live IM inflight queue: FIFO, generation and fragment retention."""
from __future__ import annotations

import unittest

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.core.inflight import (
    InflightRegistry,
    make_inflight_key,
)
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin

ADAPTER = "onebotv11"
GROUP_ID = "g1"
TRIGGER = "u1"
KEY = make_inflight_key(ADAPTER, False, TRIGGER, GROUP_ID)


def msg(
    *, user: str = TRIGGER, nickname: str = "小光", content: str = "正文",
    m_id: int | None = 101, group_id: str | None = GROUP_ID,
    images: tuple[str, ...] = (), stickers: tuple[str, ...] = (),
    quote: tuple[str, ...] = (), forward: tuple[str, ...] = (),
    at_user_ids: tuple[str, ...] = (),
    origin: MessageOrigin | None = None,
    ts: int = 1, delivery_generation: int | None = None,
) -> BufferedMessage:
    return BufferedMessage(
        ts=ts, adapter=ADAPTER, group_id=group_id, user_id=user, nickname=nickname,
        content=content, origin=origin or MessageOrigin.human(), id=m_id,
        image_urls=list(images), sticker_urls=list(stickers),
        quote_image_urls=list(quote), forward_image_urls=list(forward),
        at_user_ids=tuple(at_user_ids), delivery_generation=delivery_generation,
    )




class InflightQueueTests(unittest.TestCase):
    def setUp(self):
        self.inflight = InflightRegistry()

    def test_registry_does_not_expose_retired_recovery_methods(self):
        retired = (
            'peek_followup', 'set_reply_batch_busy', 'reply_batch_busy',
            'steer_pending', 'contains_pending', 'settle_pending', 'settle_followup',
            'add_followup', 'add_recovered_followup', 'merge_replay_fragments',
        )
        for name in retired:
            with self.subTest(name=name):
                self.assertFalse(hasattr(self.inflight, name))


    def _enter(self, row, *, commission=False, fragments=None):
        return self.inflight.try_enter(
            KEY, row, is_direct=commission, addressed_to_bot=commission,
            original_msg_id=f'qq-{row.id}', now_ms=row.ts, commission=commission,
            fragments=fragments,
        )

    def test_full_commission_fifo_drops_new_sender_but_keeps_followup(self):
        self.assertEqual(self._enter(msg()), 'entered')
        self.assertEqual(self._enter(msg(m_id=102, ts=2)), 'queued')
        self.assertEqual(self._enter(msg(m_id=103, ts=3), commission=True), 'queued')
        self.assertEqual(self._enter(msg(m_id=104, ts=4, user='u2'), commission=True), 'queued')
        self.assertEqual(self._enter(msg(m_id=105, ts=5, user='u3'), commission=True), 'queue_full')
        self.assertEqual(self._enter(msg(m_id=106, ts=6), commission=True), 'queued')

        first = self.inflight.peek_next_pending(KEY, after_ts=1)
        self.assertIs(first, self.inflight.pop_next_pending(KEY, after_ts=1))
        self.assertEqual([f.id for f in first.fragments], [103, 106])
        self.assertEqual(first.original_msg_id, 'qq-103')
        self.assertEqual(self.inflight.pop_next_pending(KEY, after_ts=1).msg.id, 104)
        self.assertEqual(self.inflight.pop_next_pending(KEY, after_ts=1).msg.id, 102)
        self.assertIsNone(self.inflight.pop_next_pending(KEY, after_ts=1))

    def test_followup_retains_new_generation_fragments_in_arrival_order(self):
        self.assertEqual(self._enter(msg()), 'entered')
        self.assertEqual(self._enter(msg(m_id=102, ts=2, delivery_generation=1)), 'queued')
        first = msg(m_id=103, ts=3, delivery_generation=2, content='first', stickers=('s.png',))
        second = msg(m_id=104, ts=4, delivery_generation=2, content='second', images=('a.png',))
        self.assertEqual(self._enter(first, fragments=[first]), 'queued')
        self.assertEqual(self._enter(second, fragments=[second]), 'queued')
        self.assertEqual(self._enter(msg(m_id=105, ts=5, delivery_generation=1)), 'queued')

        entry = self.inflight.pop_next_pending(KEY, after_ts=1)
        self.assertEqual(entry.msg.delivery_generation, 2)
        self.assertEqual(entry.original_msg_id, 'qq-103')
        self.assertEqual(entry.msg.sticker_urls, [])
        self.assertEqual([(f.id, f.content) for f in entry.fragments], [(103, 'first'), (104, 'second')])
        self.assertEqual(entry.fragments[0].sticker_urls, ['s.png'])
        self.assertEqual(entry.fragments[1].image_urls, ['a.png'])
        self.assertIsNone(self.inflight.pop_next_pending(KEY, after_ts=1))

if __name__ == "__main__":
    unittest.main()
