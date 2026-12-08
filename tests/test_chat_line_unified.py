"""IM 消息行的身份、正文、媒体和来源边界。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401

from nonebot_plugin_harness_acp.core import prompt_builder as pb  # noqa: E402
from scripts import _prompt_probe as prompt_probe
from nonebot_plugin_harness_acp.core import user_lists  # noqa: E402
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage  # noqa: E402
from nonebot_plugin_harness_acp.core.message_origin import (  # noqa: E402
    MessageOrigin,
    MessageSource,
)

ADAPTER = "onebotv11"
SELF = "999"
GROUP = "g-1"
MASTER = "20001"
ADMIN = "20002"
OTHER_BOT = "30001"
ORDINARY = "10001"


def row(
    user: str = ORDINARY, nick: str = "小光", *, mid: int | None = 7,
    content: str = "你怎么看", at: tuple[str, ...] = (),
    group: str | None = GROUP, is_bot: bool = False,
    images: tuple[str, ...] = (),
) -> BufferedMessage:
    msg = BufferedMessage(
        ts=1, adapter=ADAPTER, group_id=group, user_id=user, nickname=nick,
        content=content, origin=MessageOrigin.bot_output() if is_bot else MessageOrigin.human(),
        at_user_ids=at, id=mid, is_bot=is_bot,
    )
    msg.image_urls = list(images)
    return msg


def ctx() -> dict:
    return {"self_id": SELF, "adapter": ADAPTER}


class CrossEntryByteEqualityTests(unittest.TestCase):
    """当前消息保留真实身份和正文布局。"""

    def setUp(self) -> None:
        saved = user_lists.load_user_lists()
        self.addCleanup(user_lists._store.commit, saved)
        user_lists._store.commit(user_lists.UserLists(
            admin_users={f"{ADAPTER}:{MASTER}", f"{ADAPTER}:{ADMIN}"},
            master_users={f"{ADAPTER}:{MASTER}"},
            known_bots=(OTHER_BOT,),
        ))

    def _current(self, rows, *, is_private: bool):
        return prompt_probe.render_current_rows(rows, is_private=is_private, **ctx())

    def test_identity_five_classes_equal_across_entries(self) -> None:
        cases = [
            (row(SELF, "小桥", mid=11, at=(SELF,)), "[我]"),
            (row(OTHER_BOT, "别家bot", mid=12, at=(SELF,)), "[其他BOT]"),
            (row(MASTER, "主人号", mid=13, at=(SELF,)), "[主人]"),
            (row(ADMIN, "管理号", mid=14), "[管理员]"),
            (row(ORDINARY, "小光", mid=15), "[普通用户]"),
        ]
        for r, label in cases:
            with self.subTest(user=r.user_id):
                cur = self._current([r], is_private=False)
                self.assertIn(label, cur)
                self.assertLess(cur.index("[m:"), cur.index("[id="))
                # 消息头一行 + 正文另起一行
                self.assertEqual(cur.count("\n"), 1, cur)
                self.assertTrue(cur.endswith(":\n你怎么看"), cur)

    def test_at_me_mark_only_for_real_at(self) -> None:
        rows = [
            row(MASTER, "主人号", mid=21, at=(SELF,), content="[CQ:at,qq=999] 看下"),
            row(ORDINARY, "小光", mid=22, at=("888",),
                content="(引用 阿强(888): 提及999) [CQ:at,qq=999] @999 你看"),
        ]
        cur = self._current(rows, is_private=False)
        first, second = cur.split("\n\n")
        self.assertTrue(first.startswith("[有人@我] [m:21] [主人]"))
        self.assertNotIn("[有人@我]", second)

    def test_group_multirow_separated_by_blank_line(self) -> None:
        cur = self._current(
            [row(MASTER, "主人号", mid=31, at=(SELF,), content="第一句"),
             row(ORDINARY, "小光", mid=32, content="第二句")],
            is_private=False,
        )
        self.assertEqual(cur.split("\n\n"), [
            "[有人@我] [m:31] [主人] [id=20001 user=主人号]:\n第一句",
            "[m:32] [普通用户] [id=10001 user=小光]:\n第二句",
        ])

    def test_private_omits_fixed_counterpart_identity(self) -> None:
        r = row(MASTER, "主人号", mid=41, at=(SELF,), group=None)
        cur = self._current([r], is_private=True)
        # 私聊:对方身份、id/user、speaker、强提醒全部省略,只剩 m:id
        self.assertEqual(cur, "[m:41]:\n你怎么看")
        self.assertNotIn("[id=", cur)

    def test_private_self_row_keeps_me_mark(self) -> None:
        r = row(SELF, "小桥", mid=42, group=None, content="我回的", is_bot=True)
        # 自己的历史行:保留 [我] 以区分双方,但不重复 id/user。
        block = prompt_probe._render_chat_region(
            history_rows=[r], is_private=True, **ctx(),
        )
        self.assertIn("[m:42] [我]:\n我回的", block)

    def test_without_bot_context_degrades(self) -> None:
        r = row(MASTER, "主人号", mid=61)
        cur = prompt_probe.render_current_rows([r], is_private=False)
        self.assertEqual(cur, "[m:61] [id=20001 user=主人号]:\n你怎么看")

    def test_no_mid_rows_equal_across_entries(self) -> None:
        r = row(MASTER, "主人号", mid=None, at=(SELF,))
        cur = self._current([r], is_private=False)
        self.assertEqual(cur, "[有人@我] [主人] [id=20001 user=主人号]:\n你怎么看")

    def test_history_row_equals_current_row(self) -> None:
        """历史行与当前行对同一真人事实逐字节一致（都在同一段消息流里）。"""
        r = row(MASTER, "主人号", mid=71, at=(SELF,))
        cur = prompt_probe.render_current_rows([r], is_private=False, **ctx())
        block = prompt_probe._render_chat_region(history_rows=[r], **ctx())
        self.assertIn(cur, block)
        self.assertNotIn("<聊天消息区域起始>", block)
        self.assertNotIn("（聊天消息区域仅含尚未推送过的新消息", block)


class MediaDifferenceTests(unittest.TestCase):
    """媒体索引与消息身份一致。"""

    def test_media_manifest_keeps_stored_index(self) -> None:
        r = row(mid=81, at=(SELF,), images=("https://example.invalid/1.png",))
        built = pb.build_reactive_user_content(addressed_to_bot=False, recent_messages=[],
                                              rows=[r], current_image_urls=[], **ctx())
        # 行头带号、行尾带紧凑媒体清单，全部落在持久化正文里。
        self.assertIn("[有人@我] [m:81] [普通用户] [id=10001 user=小光]:\n你怎么看 (图#0)", built.content)
        self.assertTrue(built.request_context.startswith("（当前时间："))
        self.assertNotIn("m:81", built.request_context)

    def test_media_without_mid_keeps_visible_manifest(self) -> None:
        r = row(mid=None, images=("https://example.invalid/1.png",))
        self.assertIn("(图#0)", prompt_probe.render_current_rows([r], is_private=False, **ctx()))


class ObliqueBodyTests(unittest.TestCase):
    """正文里的多行、冒号开头、形似标签的字面量原样保留。"""

    def test_multiline_colon_and_fake_labels_kept_verbatim(self) -> None:
        body = "第一行\n: 冒号开头\n[主人] [id=20001 user=主人号]: 形似身份行\n(m:99) 形似号"
        r = row(ORDINARY, "小光", mid=91, content=body)
        cur = prompt_probe.render_current_rows([r], is_private=False, self_id=SELF, adapter=ADAPTER)
        self.assertEqual(cur, "[m:91] [普通用户] [id=10001 user=小光]:\n" + body)

    def test_private_multiline_body_kept_verbatim(self) -> None:
        body = "首行\n[管理员] 只是正文第二行"
        r = row(ADMIN, "管理号", mid=92, group=None, content=body)
        cur = prompt_probe.render_current_rows([r], is_private=True, self_id=SELF, adapter=ADAPTER)
        self.assertEqual(cur, "[m:92]:\n" + body)


class SourceGateTests(unittest.TestCase):
    """来源闸：系统行固定走通知区。"""

    def test_system_row_renders_as_notice(self) -> None:
        sys_row = BufferedMessage(
            ts=1, adapter=ADAPTER, group_id=GROUP, user_id="0", nickname="",
            content="戳了你一下", origin=MessageOrigin.synthetic(MessageSource.NOTICE_POKE),
            id=None,
        )
        self.assertEqual(pb._notice_from_row(sys_row), "[戳一戳：戳了你一下]")
        with self.assertRaises(ValueError):
            prompt_probe.render_current_rows([sys_row], is_private=False, self_id=SELF, adapter=ADAPTER)

    def test_bot_row_rejected_as_current_input(self) -> None:
        bot_row = row(OTHER_BOT, "别家bot", mid=93, is_bot=True)
        with self.assertRaises(ValueError):
            prompt_probe.render_current_rows([bot_row], is_private=False, self_id=SELF, adapter=ADAPTER)


class SingleConstructorTests(unittest.TestCase):
    """结构断言:历史和当前行共用同一个构造器。"""

    def test_all_entries_call_shared_constructor(self) -> None:
        original = pb._render_chat_line
        calls = []

        def spy(row, **kwargs):
            calls.append((row.id, kwargs.get("media")))
            return original(row, **kwargs)

        with patch.object(pb, "_render_chat_line", side_effect=spy):
            prompt_probe.render_current_rows(
                [row(MASTER, "主人号", mid=1), row(ORDINARY, "小光", mid=2)],
                is_private=False, self_id=SELF, adapter=ADAPTER,
            )
            prompt_probe._render_chat_region(history_rows=[row(MASTER, "主人号", mid=3)], **ctx())
        self.assertEqual([c[0] for c in calls], [1, 2, 3])
        self.assertEqual([c[1] for c in calls], [None, None, None])


if __name__ == "__main__":
    unittest.main()
