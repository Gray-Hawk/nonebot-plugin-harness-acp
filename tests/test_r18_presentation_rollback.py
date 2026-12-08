"""r18 回滚专项：m:id／用户名／用户等级回到持久化 user 正文与多模态 parts。

覆盖：
- 群聊五档身份 + 用户名 + 正主名 + `[有人@我]` + `m:id` 同行头；
- 私聊自己／对方两种行头；
- 行尾紧凑媒体清单、文件／视频带号占位不被洗回无号；
- 多模态帧组带全 `m:id#idx` 标签；
- 跨轮持久化正文保留行头，且不再输出“本轮消息索引”这类临时对表层。
"""

from __future__ import annotations

import unittest

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core import prompt_builder as pb
from nonebot_plugin_harness_acp.core import user_lists
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin

ADAPTER = "onebotv11"
SELF = "999"
GROUP = "7"
MASTER = "20001"
ADMIN = "20002"
OTHER_BOT = "30001"
ORDINARY = "10001"
FRAME = "data:image/png;base64,AAAA"


def row(
    user: str = ORDINARY, nick: str = "小光", *, mid: int | None = 7,
    content: str = "你怎么看", at: tuple[str, ...] = (), group: str | None = GROUP,
    is_bot: bool = False, images: tuple[str, ...] = (), stickers: tuple[str, ...] = (),
    files: tuple[dict, ...] = (),
) -> BufferedMessage:
    msg = BufferedMessage(
        ts=mid or 0, adapter=ADAPTER, group_id=group, user_id=user, nickname=nick,
        content=content,
        origin=MessageOrigin.bot_output() if is_bot else MessageOrigin.human(),
        at_user_ids=at, id=mid, is_bot=is_bot,
    )
    msg.image_urls = list(images)
    msg.sticker_urls = list(stickers)
    msg.file_entries = list(files)
    return msg


class _UserListsCase(unittest.TestCase):
    def setUp(self) -> None:
        saved = user_lists.load_user_lists()
        self.addCleanup(user_lists._store.commit, saved)
        user_lists._store.commit(user_lists.UserLists(
            admin_users={f"{ADAPTER}:{MASTER}", f"{ADAPTER}:{ADMIN}"},
            master_users={f"{ADAPTER}:{MASTER}"},
            known_bots=(OTHER_BOT,),
        ))


class GroupHeaderTests(_UserListsCase):
    def test_five_identity_levels_keep_m_id_and_speaker(self) -> None:
        cases = (
            (SELF, "小桥", "我"),
            (OTHER_BOT, "别家bot", "其他BOT"),
            (MASTER, "主人号", "主人"),
            (ADMIN, "管理号", "管理员"),
            (ORDINARY, "小光", "普通用户"),
        )
        for mid, (uid, nick, label) in enumerate(cases, start=1):
            with self.subTest(label=label):
                line = pb.render_current_rows(
                    [row(uid, nick, mid=mid)], is_private=False,
                    self_id=SELF, adapter=ADAPTER,
                )
                self.assertIn(f"[m:{mid}] [{label}] [id={uid} user={nick}]:\n你怎么看", line)

    def test_at_me_and_canonical_name_share_the_header_line(self) -> None:
        built = pb.build_reactive_user_content(
            addressed_to_bot=True, recent_messages=[], rows=[row(at=(SELF,))],
            current_image_urls=[], self_id=SELF, adapter=ADAPTER,
            name_resolver=lambda uid: "正主名",
        )
        self.assertIn(
            "[有人@我] [m:7] [普通用户] [id=10001 user=小光(正主名)]:\n你怎么看",
            built.content,
        )

    def test_history_rows_and_current_batch_share_one_region(self) -> None:
        built = pb.build_reactive_user_content(
            addressed_to_bot=False,
            recent_messages=[row(ORDINARY, "小光", mid=5, content="先到的"),
                             row(SELF, "小桥", mid=6, content="我回的", is_bot=True)],
            rows=[row(ORDINARY, "小光", mid=7, content="后到的")],
            current_image_urls=[], self_id=SELF, adapter=ADAPTER,
        )
        self.assertIn("[m:5] [普通用户] [id=10001 user=小光]:\n先到的", built.content)
        self.assertIn("[m:6] [我] [id=999 user=小桥]:\n我回的", built.content)
        self.assertIn("[m:7] [普通用户] [id=10001 user=小光]:\n后到的", built.content)
        # 翻轮后按号即可对上发送者与身份，不再需要逐轮索引表。
        self.assertNotIn("索引", built.content)
        self.assertNotIn("索引", built.request_context)

    def test_private_self_and_peer_headers(self) -> None:
        peer = pb.render_current_rows(
            [row(MASTER, "主人号", mid=41, group=None)], is_private=True,
            self_id=SELF, adapter=ADAPTER,
        )
        # 自己发出的行只在上一条历史里（当前输入不可能是 bot 行）。
        myself = pb._render_chat_region(
            history_rows=[row(SELF, "小桥", mid=42, group=None, is_bot=True)],
            is_private=True, self_id=SELF, adapter=ADAPTER,
        )
        self.assertEqual(peer, "[m:41]:\n你怎么看")
        self.assertIn("[m:42] [我]:\n你怎么看", myself)
        self.assertNotIn("[id=", myself)


class MediaAddressTests(unittest.TestCase):
    def test_line_tail_keeps_compact_media_manifest(self) -> None:
        self.assertEqual(
            pb.render_current_rows([row(mid=81, images=(FRAME,))], is_private=False),
            "[m:81] [id=10001 user=小光]:\n你怎么看 (图#0)",
        )
        mixed = row(mid=82, images=(FRAME, FRAME), stickers=(FRAME,))
        self.assertIn("(图#0 #1 表情#2)", pb.render_current_rows([mixed], is_private=False))
        quoted = row(mid=83)
        quoted.quote_image_urls = [FRAME]
        self.assertIn("(引用#0)", pb.render_current_rows([quoted], is_private=False))

    def test_addressed_file_and_video_placeholders_survive_history_render(self) -> None:
        content = "看这两个 [文件 m:7#f0:说明.pdf] [视频 m:7#f1]"
        entry = row(mid=7, content=content, files=(
            {"kind": "file", "name": "说明.pdf"}, {"kind": "video", "name": ""},
        ))
        region = pb._render_chat_region(history_rows=[entry], is_private=False)
        self.assertIn("[文件 m:7#f0:说明.pdf]", region)
        self.assertIn("[视频 m:7#f1]", region)
        # 不再洗回无号占位（无号占位在正文里等于丢掉取文件地址）。
        self.assertNotIn("[文件:说明.pdf]", region)
        self.assertNotIn("[视频]", region.replace("[视频 m:7#f1]", ""))

    def test_inline_parts_use_full_address_labels(self) -> None:
        parts = pb._assemble_media_parts(
            "正文",
            [(('image', 5, 0), [FRAME])],
            [(('sticker', 5, 1), [FRAME, FRAME])],
        )
        texts = [part["text"] for part in parts if part["type"] == "text"]
        self.assertEqual(texts[0], "正文")
        self.assertIn("[图 m:5#0]", texts)
        self.assertIn("[表情包 m:5#1 第1/2帧，同一动图按时间顺序]", texts)
        self.assertIn("[表情包 m:5#1 第2/2帧，同一动图按时间顺序]", texts)
        self.assertEqual(sum(1 for part in parts if part["type"] == "image_url"), 3)

    def test_multi_frame_image_keeps_address_on_every_frame(self) -> None:
        parts = pb._assemble_media_parts("正文", [(('image', 9, 3), [FRAME, FRAME])], [])
        texts = [part["text"] for part in parts if part["type"] == "text"]
        self.assertIn("[动图 m:9#3 第1/2帧，同一动图按时间顺序]", texts)
        self.assertIn("[动图 m:9#3 第2/2帧，同一动图按时间顺序]", texts)

    def test_per_turn_context_carries_only_the_clock(self) -> None:
        built = pb.build_reactive_user_content(
            addressed_to_bot=False, recent_messages=[row(mid=5, content="历史")],
            rows=[row(mid=6, images=(FRAME,))], current_image_urls=[],
            self_id=SELF, adapter=ADAPTER,
        )
        self.assertTrue(built.request_context.startswith("（当前时间："))
        self.assertNotIn("m:", built.request_context)
        self.assertNotIn("媒体", built.request_context)
        self.assertIn("[m:6]", built.content)


if __name__ == "__main__":
    unittest.main()
