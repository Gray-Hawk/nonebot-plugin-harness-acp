"""r19 专项回归：去聊天区标记、压缩边界感知精简引用、按 m:id 精准回查。

覆盖四组硬要求：
1. 用户正文不再外包区域标记，也不再带每轮重复的“仅含新消息”提示；静态说明
   移入 system prompt 且未超字符预算；
2. 引用前缀只在“被引消息已确认仍在未压缩活跃上下文”时精简，其余一律回退完整
   引文（带 m:id 当库里有该行）；多图／图＋表情序号与 message_images 的 idx 1:1；
3. 压缩边界状态机：新建／`/clear` 锚定下界、压缩完成推进到下界之上的水位、
   换代后下界作废、失败不推进；
4. `get_recent_messages(message_ids=[...])` 群／私双路精准取回，越权 id 静默缺席，
   不传 message_ids 时原翻页行为不变。
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tests import _bootstrap  # noqa: F401
from tests._acp_scopes import attached_scope
from tests.test_prompt_latest_budget import _render_system

from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage, MessageBuffer
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource
from nonebot_plugin_harness_acp.core.session import SessionManager
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
from nonebot_plugin_harness_acp.core.storage.session_key_store import SessionKeyStore
from nonebot_plugin_harness_acp.mcp.tools.get_recent_messages import (
    GetRecentMessagesInput,
    get_recent_messages_impl,
)

SELF = "99"
ADAPTER = "onebotv11"
GROUP = "7"


def human(
    mid, content, *, group=GROUP, user="42", nick="小光",
    reply_to=None, prefix_len=None, **kwargs,
):
    """一条已入库的真人消息行（m:id = mid）。"""
    return BufferedMessage(
        ts=mid, adapter=ADAPTER, group_id=group, user_id=user, nickname=nick,
        content=content, origin=MessageOrigin.human(), id=mid,
        reply_to_msg_id=reply_to, quote_prefix_len=prefix_len, **kwargs,
    )


def quoted(prefix: str, body: str) -> str:
    """入库 content 的真实形态：引用前缀 + 一个空格 + 正文（正文为空则只有前缀）。"""
    return f"{prefix} {body}" if body else prefix


class ChatBodyWithoutRegionMarkerTests(unittest.TestCase):
    """用户正文里不再有区域标记与每轮提示。"""

    def test_chat_body_has_no_region_wrapper(self) -> None:
        built = pb.build_reactive_user_content(
            addressed_to_bot=False,
            recent_messages=[human(2, "较早"), human(1, "更早")],
            rows=[human(3, "当前")],
            current_image_urls=[],
            self_id=SELF, adapter=ADAPTER,
        )
        for marker in ("<聊天消息区域起始>", "<聊天消息区域结束>", "聊天消息区域",
                       "仅含尚未推送过的新消息"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, built.content)
        # 旧→新，消息块之间空一行，最新一条自然在末位。
        blocks = built.content.split("\n\n")
        self.assertEqual(len(blocks), 3)
        self.assertLess(built.content.index("[m:1]"), built.content.index("[m:2]"))
        self.assertLess(built.content.index("[m:2]"), built.content.index("[m:3]"))

    def test_system_only_turn_keeps_single_placeholder(self) -> None:
        notice = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP, user_id="0", nickname="",
            content="新人入群",
            origin=MessageOrigin.synthetic(MessageSource.NOTICE_JOIN),
        )
        built = pb.build_reactive_user_content(
            addressed_to_bot=False, recent_messages=[], rows=[notice],
            current_image_urls=[], self_id=SELF, adapter=ADAPTER,
        )
        self.assertEqual(built.content, "【系统触发，非真人发言】")
        self.assertNotIn("<聊天消息区域起始>", built.content)

    def test_static_input_note_moved_into_system_prompt_within_budget(self) -> None:
        prompt = _render_system("standard", "group", anchor=True)
        self.assertLessEqual(len(prompt), 4000, len(prompt))
        self.assertIn("每轮仅含未推送新消息（更早见会话历史）", prompt)
        self.assertIn("私聊对方 `[m:<id>]:`、己 `[m:<id>] [我]:`", prompt)
        self.assertNotIn("聊天消息区域", prompt)
        self.assertNotIn("<聊天消息区域起始>", prompt)


class CompactQuoteTests(unittest.TestCase):
    """精简引用前缀的形态与边界。"""

    PREFIX = "(引用 小光(42): 原文)"

    def _row(self, mid=2001, body="看这个", **kw):
        return human(
            3001, quoted(self.PREFIX, body), reply_to=mid,
            prefix_len=len(self.PREFIX), **kw,
        )

    def test_live_text_only_quote_becomes_mid_form(self) -> None:
        row = self._row()
        ctx = pb.QuoteContext(
            floor_msg_id=100, push_watermark=2001, current_msg_ids=frozenset({3001}),
            quoted_media={2001: ""},
        )
        self.assertEqual(pb.rewrite_quote_prefix(row.content, row, ctx), "(引用 m:2001) 看这个")

    def test_live_quote_keeps_all_media_indices(self) -> None:
        row = self._row()
        ctx = pb.QuoteContext(
            floor_msg_id=100, push_watermark=2001, current_msg_ids=frozenset(),
            quoted_media={2001: "图#0 #1"},
        )
        self.assertEqual(
            pb.rewrite_quote_prefix(row.content, row, ctx),
            "(引用 m:2001 图#0 #1) 看这个",
        )
        mixed = pb.QuoteContext(
            floor_msg_id=100, push_watermark=2001, quoted_media={2001: "图#0 #1 表情#2"},
        )
        self.assertEqual(
            pb.rewrite_quote_prefix(row.content, row, mixed),
            "(引用 m:2001 图#0 #1 表情#2) 看这个",
        )
        quoted_file = pb.QuoteContext(
            floor_msg_id=100, push_watermark=2001, quoted_media={2001: "文件#f0"},
        )
        self.assertEqual(
            pb.rewrite_quote_prefix(row.content, row, quoted_file),
            "(引用 m:2001 文件#f0) 看这个",
        )

    def test_quote_before_floor_falls_back_with_mid(self) -> None:
        row = self._row(mid=50)
        ctx = pb.QuoteContext(floor_msg_id=100, push_watermark=500, quoted_media={50: ""})
        self.assertEqual(
            pb.rewrite_quote_prefix(row.content, row, ctx),
            "(引用 m:50 小光(42): 原文) 看这个",
        )

    def test_quote_never_pushed_falls_back_with_mid(self) -> None:
        row = self._row(mid=2001)
        ctx = pb.QuoteContext(floor_msg_id=100, push_watermark=1500, quoted_media={2001: ""})
        self.assertEqual(
            pb.rewrite_quote_prefix(row.content, row, ctx),
            "(引用 m:2001 小光(42): 原文) 看这个",
        )

    def test_unknown_floor_never_compacts(self) -> None:
        row = self._row()
        ctx = pb.QuoteContext(floor_msg_id=None, push_watermark=9999, quoted_media={2001: ""})
        out = pb.rewrite_quote_prefix(row.content, row, ctx)
        self.assertEqual(out, "(引用 m:2001 小光(42): 原文) 看这个")
        self.assertFalse(pb.quote_in_live_context(2001, ctx))

    def test_unresolved_reply_keeps_existing_format(self) -> None:
        row = human(3001, quoted(self.PREFIX, "看这个"), reply_to=None,
                    prefix_len=len(self.PREFIX))
        ctx = pb.QuoteContext(floor_msg_id=0, push_watermark=9999, quoted_media={})
        self.assertEqual(pb.rewrite_quote_prefix(row.content, row, ctx), row.content)

    def test_row_missing_from_store_keeps_full_quote(self) -> None:
        row = self._row()
        ctx = pb.QuoteContext(floor_msg_id=100, push_watermark=9999, quoted_media={})
        self.assertEqual(pb.rewrite_quote_prefix(row.content, row, ctx), row.content)

    def test_user_typed_quote_text_is_never_rewritten(self) -> None:
        typed = human(3002, "(引用 我自己打的字) 别改我", reply_to=2001, prefix_len=None)
        ctx = pb.QuoteContext(floor_msg_id=0, push_watermark=9999, quoted_media={2001: ""})
        self.assertEqual(pb.rewrite_quote_prefix(typed.content, typed, ctx), typed.content)
        # 真实前缀之后的正文里再出现同形文本，也只替换前缀那一段。
        body = "正文里手打 (引用 小光(42): 原文) 不动"
        row = human(3003, quoted(self.PREFIX, body), reply_to=2001,
                    prefix_len=len(self.PREFIX))
        out = pb.rewrite_quote_prefix(row.content, row, ctx)
        self.assertEqual(out, f"(引用 m:2001) {body}")


class QuoteFactsFromStoreTests(unittest.TestCase):
    """被引消息的媒体号必须与 message_images / message_files 的 idx 1:1。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.store = MessageStore(self.root / "messages.db")
        self.addCleanup(self.store.close)
        self.buffer = MessageBuffer(store=self.store, fetcher=_NullFetcher())

    def test_media_marks_match_stored_indices(self) -> None:
        quoted_row = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP, user_id="42", nickname="小光",
            content="两张图一个表情",
            origin=MessageOrigin.human(),
            image_urls=["https://example.invalid/1.png", "https://example.invalid/2.png"],
            sticker_urls=["https://example.invalid/s.png"],
            file_entries=[{"kind": "file", "name": "说明.pdf", "size": 3}],
        )
        self.buffer.append(quoted_row)
        facts = self.store.quoted_media_facts(ADAPTER, GROUP, [quoted_row.id])
        self.assertEqual(facts, {quoted_row.id: "图#0 #1 表情#2 文件#f0"})
        meta = self.store.get_message_images_meta([quoted_row.id])
        self.assertEqual([i["idx"] for i in meta[quoted_row.id]], [0, 1, 2])

    def test_reply_binding_round_trips_through_store(self) -> None:
        quoted_row = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP, user_id="42", nickname="小光",
            content="原文", origin=MessageOrigin.human(), qq_message_id="7001",
        )
        self.buffer.append(quoted_row)
        prefix = "(引用 小光(42): 原文)"
        reply = BufferedMessage(
            ts=2, adapter=ADAPTER, group_id=GROUP, user_id="43", nickname="小暗",
            content=quoted(prefix, "看这个"), origin=MessageOrigin.human(),
            reply_to_msg_id=quoted_row.id, quote_prefix_len=len(prefix),
        )
        self.buffer.append(reply)
        loaded = {m.id: m for m in self.store.get_recent(ADAPTER, GROUP, 10)}
        self.assertEqual(loaded[reply.id].reply_to_msg_id, quoted_row.id)
        self.assertEqual(loaded[reply.id].quote_prefix_len, len(prefix))
        self.assertEqual(loaded[reply.id].content, reply.content)

    def test_legacy_database_gains_both_columns(self) -> None:
        legacy = self.root / "legacy.db"
        with sqlite3.connect(legacy) as conn:
            conn.execute(
                "CREATE TABLE messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, adapter TEXT NOT NULL,"
                " group_id TEXT, user_id TEXT NOT NULL, nickname TEXT NOT NULL,"
                " content TEXT NOT NULL, is_bot INTEGER NOT NULL, reply_to_ts INTEGER)"
            )
            conn.execute(
                "INSERT INTO messages (ts, adapter, group_id, user_id, nickname, content, is_bot)"
                " VALUES (1, 'onebotv11', '7', '42', '小光', '老消息', 0)"
            )
        store = MessageStore(legacy)
        self.addCleanup(store.close)
        with sqlite3.connect(legacy) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        self.assertIn("reply_to_msg_id", cols)
        self.assertIn("quote_prefix_len", cols)
        rows = store.get_recent(ADAPTER, GROUP, 5)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0].reply_to_msg_id)
        self.assertIsNone(rows[0].quote_prefix_len)

    def test_lookup_is_scoped_to_one_chat(self) -> None:
        group_row = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP, user_id="42", nickname="小光",
            content="群里", origin=MessageOrigin.human(), qq_message_id="9001",
        )
        other_row = BufferedMessage(
            ts=2, adapter=ADAPTER, group_id="8", user_id="42", nickname="小光",
            content="别的群", origin=MessageOrigin.human(), qq_message_id="9001",
        )
        self.buffer.append(group_row)
        self.buffer.append(other_row)
        self.assertEqual(
            self.store.local_id_for_qq_message_id(ADAPTER, GROUP, "9001"), group_row.id
        )
        self.assertEqual(
            self.store.local_id_for_qq_message_id(ADAPTER, "8", "9001"), other_row.id
        )
        self.assertIsNone(self.store.local_id_for_qq_message_id(ADAPTER, "9", "9001"))
        self.assertEqual(self.store.quoted_media_facts(ADAPTER, GROUP, [other_row.id]), {})


class _NullFetcher:
    def submit(self, *args, **kwargs) -> None:
        return None


class CompressionBoundaryTests(unittest.TestCase):
    """压缩下界／推送水位状态机（群私通用，与 session key 绑代）。"""

    def test_unknown_floor_without_source(self) -> None:
        manager = SessionManager()
        manager.get_session_key(ADAPTER, False, "42", GROUP)
        self.assertIsNone(manager.get_context_floor(ADAPTER, "42", GROUP))

    def test_new_session_anchors_floor_at_store_max(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 17)
        manager.get_session_key(ADAPTER, False, "42", GROUP)
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 17)

    def test_clear_uses_cutoff_as_new_floor(self) -> None:
        manager = SessionManager()
        manager.get_session_key(ADAPTER, False, "42", GROUP)
        manager.clear_session(ADAPTER, False, "42", GROUP, cutoff_msg_id=100)
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 100)
        self.assertEqual(manager.get_push_watermark(ADAPTER, "42", GROUP), 100)

    def test_compression_advances_floor_to_watermark(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 0)
        key = manager.get_session_key(ADAPTER, False, "42", GROUP)
        manager.advance_push_watermark(ADAPTER, "42", GROUP, 40, expected_key=key)
        self.assertTrue(
            manager.advance_context_floor_to_watermark(ADAPTER, False, "42", GROUP)
        )
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 40)

    def test_compression_without_watermark_keeps_floor(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 0)
        manager.get_session_key(ADAPTER, False, "42", GROUP)
        self.assertFalse(
            manager.advance_context_floor_to_watermark(ADAPTER, False, "42", GROUP)
        )
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 0)

    def test_completed_compaction_once_then_no_double_advance(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 0)
        key = manager.get_session_key(ADAPTER, False, "42", GROUP)
        manager.advance_push_watermark(ADAPTER, "42", GROUP, 40, expected_key=key)
        self.assertTrue(manager.note_completed_compactions(key, ["c1"]))
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 40)
        # 同一份完成态在后续轮次继续可读：不再推进（否则会把压缩后新推的消息吃掉）。
        manager.advance_push_watermark(ADAPTER, "42", GROUP, 55, expected_key=key)
        self.assertFalse(manager.note_completed_compactions(key, ["c1"]))
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 40)
        # 新的完成态才推进。
        self.assertTrue(manager.note_completed_compactions(key, ["c1", "c2"]))
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", GROUP), 55)

    def test_private_session_shares_the_same_state_machine(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 0)
        key = manager.get_session_key(ADAPTER, True, "42", None)
        manager.advance_push_watermark(
            ADAPTER, "42", None, 12, expected_key=key, is_private=True
        )
        self.assertTrue(
            manager.advance_context_floor_to_watermark(ADAPTER, True, "42", None)
        )
        self.assertEqual(manager.get_context_floor(ADAPTER, "42", None, is_private=True), 12)
        self.assertEqual(
            manager.get_push_watermark(ADAPTER, "42", None, is_private=True), 12
        )

    def test_state_survives_rebind_and_key_rotation_invalidates_floor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SessionKeyStore(root / "session_keys.db")
            self.addCleanup(store.close)
            first = SessionManager()
            first.bind_store(store)
            first.bind_context_floor_source(lambda internal_id: 0)
            key = first.get_session_key(ADAPTER, False, "42", GROUP)
            first.advance_push_watermark(ADAPTER, "42", GROUP, 40, expected_key=key)
            first.advance_context_floor_to_watermark(ADAPTER, False, "42", GROUP)

            reopened = SessionManager()
            reopened.bind_store(store)
            reopened.get_session_key(ADAPTER, False, "42", GROUP)
            self.assertEqual(reopened.get_push_watermark(ADAPTER, "42", GROUP), 40)
            self.assertEqual(reopened.get_context_floor(ADAPTER, "42", GROUP), 40)

            # 上游轮换：库里记的仍是旧代 key，读回的边界必须作废（未知 → 保守回退）。
            with sqlite3.connect(root / "session_keys.db") as conn:
                conn.execute("UPDATE session_keys SET session_key='acp-legacy-g9'")
            rotated = SessionManager()
            rotated.bind_store(store)
            rotated.get_session_key(ADAPTER, False, "42", GROUP)
            self.assertIsNone(rotated.get_context_floor(ADAPTER, "42", GROUP))


class QuoteBoundaryRenderingTests(unittest.TestCase):
    """渲染层与边界状态机的组合：清场前回退、压缩后新消息精简。"""

    PREFIX = "(引用 小光(42): 原文)"

    def _row(self, mid, quoted_mid):
        return human(mid, quoted(self.PREFIX, "看这个"), reply_to=quoted_mid,
                     prefix_len=len(self.PREFIX))

    def test_after_clear_old_quote_falls_back_new_quote_compacts(self) -> None:
        manager = SessionManager()
        manager.bind_context_floor_source(lambda internal_id: 0)
        manager.get_session_key(ADAPTER, False, "42", GROUP)
        manager.clear_session(ADAPTER, False, "42", GROUP, cutoff_msg_id=100)
        key = manager.get_session_key(ADAPTER, False, "42", GROUP)
        manager.advance_push_watermark(ADAPTER, "42", GROUP, 120, expected_key=key)
        ctx = pb.QuoteContext(
            floor_msg_id=manager.get_context_floor(ADAPTER, "42", GROUP),
            push_watermark=manager.get_push_watermark(ADAPTER, "42", GROUP),
            current_msg_ids=frozenset(),
            quoted_media={100: "", 120: ""},
        )
        old_row = self._row(200, 100)
        new_row = self._row(201, 120)
        self.assertEqual(
            pb.rewrite_quote_prefix(old_row.content, old_row, ctx),
            "(引用 m:100 小光(42): 原文) 看这个",
        )
        self.assertEqual(
            pb.rewrite_quote_prefix(new_row.content, new_row, ctx), "(引用 m:120) 看这个"
        )


class GetRecentMessagesByIdTests(unittest.TestCase):
    """`message_ids` 精准回查：群/私双路、越权隔离、原翻页零回归。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.store = MessageStore(self.root / "messages.db")
        self.addCleanup(self.store.close)
        self.buffer = MessageBuffer(store=self.store, fetcher=_NullFetcher())
        self.group_ids = []
        for i in range(3):
            row = BufferedMessage(
                ts=100 + i, adapter=ADAPTER, group_id=GROUP, user_id="42", nickname="小光",
                content=f"群{i}", origin=MessageOrigin.human(),
            )
            self.buffer.append(row)
            self.group_ids.append(row.id)
        other = BufferedMessage(
            ts=200, adapter=ADAPTER, group_id="8", user_id="42", nickname="小光",
            content="别的群", origin=MessageOrigin.human(),
        )
        self.buffer.append(other)
        self.other_group_id = other.id
        self.private_ids = []
        for i in range(2):
            row = BufferedMessage(
                ts=300 + i, adapter=ADAPTER, group_id=None, user_id="u1", nickname="对端",
                content=f"私{i}", origin=MessageOrigin.human(),
            )
            self.buffer.append(row)
            self.private_ids.append(row.id)
        stranger = BufferedMessage(
            ts=400, adapter=ADAPTER, group_id=None, user_id="u2", nickname="别人",
            content="别人的私聊", origin=MessageOrigin.human(),
        )
        self.buffer.append(stranger)
        self.stranger_id = stranger.id

    async def _call(self, scope, **kwargs):
        inp = GetRecentMessagesInput(adapter=ADAPTER, **kwargs)
        return await get_recent_messages_impl(
            inp, message_buffer=self.buffer, scope=scope,
        )

    def _run(self, coro):
        import asyncio

        return asyncio.run(coro)

    def test_group_lookup_returns_exact_ids_in_time_order(self) -> None:
        scope = attached_scope(ADAPTER, GROUP, "42")
        result = self._run(self._call(
            scope, group_id=GROUP,
            message_ids=[self.group_ids[2], self.group_ids[0], self.group_ids[2]],
        ))
        self.assertIsNone(result.error)
        self.assertEqual([m.id for m in result.messages], [self.group_ids[0], self.group_ids[2]])
        self.assertEqual([m.content for m in result.messages], ["群0", "群2"])

    def test_cross_group_ids_are_silently_dropped(self) -> None:
        scope = attached_scope(ADAPTER, GROUP, "42")
        result = self._run(self._call(
            scope, group_id=GROUP,
            message_ids=[self.group_ids[1], self.other_group_id, self.stranger_id],
        ))
        self.assertEqual([m.id for m in result.messages], [self.group_ids[1]])
        self.assertIsNone(result.error)

    def test_private_lookup_is_owner_scoped(self) -> None:
        scope = attached_scope(ADAPTER, None, "u1")
        result = self._run(self._call(
            scope, user_id="u1",
            message_ids=[self.private_ids[1], self.private_ids[0], self.stranger_id],
        ))
        self.assertEqual([m.id for m in result.messages], self.private_ids)
        self.assertEqual([m.content for m in result.messages], ["私0", "私1"])

    def test_limit_and_before_ts_behaviour_is_unchanged(self) -> None:
        scope = attached_scope(ADAPTER, GROUP, "42")
        result = self._run(self._call(scope, group_id=GROUP, limit=2))
        self.assertEqual([m.content for m in result.messages], ["群2", "群1"])
        paged = self._run(self._call(scope, group_id=GROUP, limit=5, before_ts=102))
        self.assertEqual([m.content for m in paged.messages], ["群1", "群0"])

    def test_message_ids_reject_empty_and_invalid_values(self) -> None:
        for bad in ([], [0], [-3], ["7"], [True]):
            with self.subTest(value=bad):
                with self.assertRaises(ValidationError):
                    GetRecentMessagesInput(adapter=ADAPTER, group_id=GROUP, message_ids=bad)
        with self.assertRaises(ValidationError):
            GetRecentMessagesInput(
                adapter=ADAPTER, group_id=GROUP, message_ids=list(range(1, 22))
            )

    def test_message_ids_requires_exactly_one_target(self) -> None:
        with self.assertRaises(ValidationError):
            GetRecentMessagesInput(
                adapter=ADAPTER, group_id=GROUP, user_id="u1", message_ids=[1]
            )


if __name__ == "__main__":
    unittest.main()
