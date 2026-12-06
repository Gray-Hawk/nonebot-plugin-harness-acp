"""Committed NB input identity against the production SQLite schema."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource
from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore

_GROUP_SCOPE = {"adapter": "milky", "group_id": "g", "owner_user_id": None}


class InputAuthorityTests(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        db = Path(work.name) / "messages.db"
        self.writer = MessageStore(db)
        self.addCleanup(self.writer.close)
        self.reader = MessageStore(db)
        self.addCleanup(self.reader.close)

    def _append(self, **changes) -> BufferedMessage:
        fields = dict(
            ts=20, adapter="onebotv11", group_id="g", user_id="author",
            nickname="Nick", content="same", origin=MessageOrigin.human(),
        )
        row = BufferedMessage(**(fields | changes))
        self.assertIsNotNone(self.writer.append(row))
        return row

    def test_group_lookup_filters_by_session_domain_and_human_author(self) -> None:
        wanted = self._append()
        same_group_other_author = self._append(adapter="icqq", user_id="other-author")
        bot = self._append(origin=MessageOrigin.bot_output(), is_bot=True)
        wrong_domain = self._append(adapter="qq")
        wrong_group = self._append(group_id="other")
        private = self._append(group_id=None, private_owner_id="g")
        ids = [r.id for r in (wanted, same_group_other_author, bot, wrong_domain, wrong_group, private)]
        self.assertEqual(
            self.reader.committed_human_inputs([*ids, 999], **_GROUP_SCOPE),
            {wanted.id: "author", same_group_other_author.id: "other-author"},
        )

    def test_private_lookup_distinguishes_owner_from_author(self) -> None:
        row = self._append(group_id=None, private_owner_id="owner")
        owner_defaulted = self._append(group_id=None, user_id="owner")
        group = self._append(group_id="owner", user_id="owner")
        wrong_owner = self._append(group_id=None, user_id="owner", private_owner_id="other")
        bot = self._append(group_id=None, private_owner_id="owner", origin=MessageOrigin.bot_output(), is_bot=True)
        ids = [r.id for r in (row, owner_defaulted, group, wrong_owner, bot)]
        scope = {"adapter": "qqtpc", "group_id": None}
        self.assertEqual(
            self.reader.committed_human_inputs(ids, owner_user_id="owner", **scope),
            {row.id: "author", owner_defaulted.id: "owner"},
        )
        for owner in (None, "", "  ", "author"):
            with self.subTest(owner=owner):
                self.assertEqual(self.reader.committed_human_inputs([row.id], owner_user_id=owner, **scope), {})

    def test_uncommitted_row_is_ineligible_until_commit(self) -> None:
        conn = self.writer._conn
        conn.execute("BEGIN")
        row_id = conn.execute(
            "INSERT INTO messages (ts, adapter, group_id, user_id, nickname, content, is_bot) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (20, "onebotv11", "g", "author", "Nick", "same", 0),
        ).lastrowid
        try:
            for store in (self.reader, self.writer):
                self.assertEqual(store.committed_human_inputs([row_id], **_GROUP_SCOPE), {})
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        self.assertEqual(self.reader.committed_human_inputs([row_id], **_GROUP_SCOPE), {row_id: "author"})

    def test_lookup_does_not_coerce_invalid_primary_keys(self) -> None:
        row = self._append()
        for ids in ([], [True], [str(row.id)], [float(row.id)], [None], [0], [-1], [1 << 63]):
            with self.subTest(ids=ids):
                self.assertEqual(self.reader.committed_human_inputs(ids, **_GROUP_SCOPE), {})

    def test_same_event_uses_committed_id_despite_identical_history_and_changed_body(self) -> None:
        from nonebot_plugin_harness_acp import mcp
        from nonebot_plugin_harness_acp.core.acp.authority import message_id
        from nonebot_plugin_harness_acp.core.message_buffer import MessageBuffer
        from nonebot_plugin_harness_acp.handlers import message_perception as perception
        from nonebot_plugin_harness_acp.handlers.message_relay import _handle_passive_path

        alconna = perception.alconna
        target = SimpleNamespace(id="g", private=False)
        bot = SimpleNamespace(self_id="bot")
        event = SimpleNamespace(message_id=501, get_user_id=lambda: "author")
        queued = Mock(return_value="merged")
        self._append(ts=10)
        with (
            patch.object(mcp, "message_buffer", MessageBuffer(store=self.writer, fetcher=Mock())),
            patch.object(mcp, "bot_registry", Mock()),
            patch.object(mcp, "inflight", SimpleNamespace(try_enter=queued)),
            patch.object(perception, "_event_db_id_cache", {}),
            patch.object(perception, "_now_ms", return_value=20),
            patch.object(perception, "get_adapter_name", return_value="onebotv11"),
            patch.object(perception, "sync_buddy_to_group"),
            patch.object(alconna, "get_target", return_value=target),
            patch.object(alconna.UniMessage, "generate_without_reply", return_value=alconna.UniMessage("same")),
        ):
            asyncio.run(perception.handle_perception(bot, event))
            last = self._append(ts=30)
            asyncio.run(_handle_passive_path(
                bot=bot, target=target, adapter_name="onebotv11", user_id="author", group_id="g",
                text="rendered instead of stored body", image_urls=[], is_private=False, now_ms=21,
                event_msg_id=event.message_id, origin=MessageOrigin.human(),
            ))
            # The existing relay claims the event's ID once, not the latest row.
            self.assertIsNone(perception._peek_event_db_id("onebotv11", event.message_id))

        rows = queued.call_args.kwargs["fragments"]
        self.assertEqual(last.id, 3)
        self.assertEqual(message_id(self.reader, rows, **_GROUP_SCOPE), "m:2")

    def test_batch_key_preserves_input_order_including_committed_human_replay(self) -> None:
        from nonebot_plugin_harness_acp.core.acp.authority import message_id

        first = self._append()
        second = self._append(user_id="other-author")
        replay = replace(first, origin=MessageOrigin.human_replay())
        self.assertEqual(message_id(self.reader, [second, replay], **_GROUP_SCOPE), "m:2,1")
        self.assertEqual(message_id(self.reader, [replay, second], **_GROUP_SCOPE), "m:1,2")

    def test_batch_rejects_unverified_fragments_instead_of_returning_a_partial_key(self) -> None:
        from nonebot_plugin_harness_acp.core.acp.authority import message_id

        row = self._append()
        other = self._append()
        wrong_group = self._append(group_id="other")
        wrong_domain = self._append(adapter="qq")
        private = self._append(group_id=None)
        bot = self._append(is_bot=True, origin=MessageOrigin.bot_output())
        synthetic = MessageOrigin.synthetic(MessageSource.NOTICE_POKE)
        mixed = MessageOrigin.merge(MessageOrigin.human(), synthetic)
        invalid = {
            "missing-id": replace(other, id=None, content="m:2"),
            "platform-id-only": replace(other, id=None, qq_message_id=str(other.id)),
            "unknown-id": replace(other, id=999),
            "boolean-id": replace(other, id=True),
            "string-id": replace(other, id=str(other.id)),
            "oversized-id": replace(other, id=1 << 63),
            "duplicate": replace(row, content="different"),
            "wrong-author": replace(other, user_id="other-author"),
            "wrong-group": wrong_group,
            "wrong-domain": wrong_domain,
            "private-row-in-group": private,
            "bot-flag": replace(other, is_bot=True),
            "bot-origin": replace(other, origin=MessageOrigin.bot_output()),
            "stored-bot": replace(bot, origin=MessageOrigin.human(), is_bot=False),
        }
        for name, origin in (("synthetic", synthetic), ("mixed", mixed)):
            # Even a nonhuman fragment incorrectly carrying a real ID is ineligible.
            invalid[name] = replace(other, id=None, origin=origin)
            invalid[name].id = other.id
        for name, bad_row in invalid.items():
            with self.subTest(name=name):
                self.assertIsNone(message_id(self.reader, [row, bad_row], **_GROUP_SCOPE))

    def test_private_authority_uses_owner_scope_from_store(self) -> None:
        from nonebot_plugin_harness_acp.core.acp.authority import message_id

        row = self._append(group_id=None, private_owner_id="owner")
        # Relay constructs this fragment without the persisted owner field.
        fragment = replace(row, private_owner_id=None)
        scope = {"adapter": "milky", "group_id": None}
        self.assertEqual(message_id(self.reader, [fragment], owner_user_id="owner", **scope), "m:1")
        self.assertIsNone(message_id(self.reader, [fragment], owner_user_id="author", **scope))
        self.assertIsNone(message_id(self.reader, [fragment], owner_user_id=None, **scope))

    def test_empty_input_or_unavailable_store_yields_no_authority(self) -> None:
        from nonebot_plugin_harness_acp.core.acp.authority import message_id

        row = self._append()
        self.assertIsNone(message_id(self.reader, [], **_GROUP_SCOPE))
        self.assertIsNone(message_id(None, [row], **_GROUP_SCOPE))
        self.reader.close()
        self.assertIsNone(message_id(self.reader, [row], **_GROUP_SCOPE))
