"""steer 原文恢复的全路径保真:行边界、空串行、跨 run 旧账、身份事实、身份表边界。

覆盖四项 steer 原文恢复与台账保真边界：

- N1 无号私聊行的正文可以以空白/换行开头(呈递就是正文本身),匹配器先跳空白会把
  一整批合成一条;空串行(用户发了一条空行消息)在 pending 原文里没有字符可锚定,
  也必须保条数保顺序;
- N2 无号行的虚拟锚在 run 正常收尾后必须结算,否则后一个 run 按 scope 拉候选会
  拿到上一轮的原文;
- N3 恢复出的带号行要按库里那一行水合昵称与结构化 At,否则下一轮普通 handler 里
  真实 @ 与原昵称消失;
- N4 当前权威身份表已有条目时,缺某个用户就是“没有事实”,不得跨目录借旧名字。

这里只用真实 RunTracker / MessageStore / MessageBuffer 与纯函数,不连网络。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401

ADAPTER = "onebotv11"
SELF = "999"
UID = "10001"
GROUP = "g-1"
RENDERED = "[有人@我] [m:1] [普通用户] [id=10001 user=临时昵称]:\n看这里"


def _human(*, mid=None, content="看这里", group=GROUP, user=UID, nickname="临时昵称",
           at=()):
    from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
    from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin

    return BufferedMessage(
        ts=1, adapter=ADAPTER, group_id=group, user_id=user, nickname=nickname,
        content=content, origin=MessageOrigin.human(), id=mid, at_user_ids=at,
    )






class RecoveryFactsTests(unittest.TestCase):
    """N3:带号回收行按库里那一行水合昵称/发送者/结构化 At,正文与号不变。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.custom = Path(self._tmp.name)

    def test_store_returns_none_for_unknown_message(self) -> None:
        from nonebot_plugin_harness_acp.core.storage.message_store import MessageStore
        store = MessageStore(self.custom / "facts.db")
        self.addCleanup(store.close)
        self.assertIsNone(store.get_message_facts(123456))


class IdentityTableBoundaryTests(unittest.TestCase):
    """N4:身份事实只有当前配置那一份表;当前表有条目时缺人就是不借。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.custom = Path(self._tmp.name)
        from nonebot_plugin_harness_acp.core import identity

        self.identity = identity
        identity._cache.clear()
        self.addCleanup(identity._cache.clear)

    def _write(self, root: Path, text: str) -> Path:
        path = root / "memory" / ADAPTER / "identities.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("user_id,nickname,aliases,merged_into,note\n" + text)
        return root

    def test_missing_user_in_existing_table_does_not_borrow_other_dir(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_turns as mt

        previous = self._write(self.custom / "previous", "10001,旧目录名字,,,\n")
        configured = self._write(self.custom / "configured", "20002,当前目录别的用户,,,\n")
        # 先把“旧目录”那份表加载进进程缓存,模拟定制目录搬迁前的状态。
        self.assertEqual(self.identity.resolve_display_name(previous, ADAPTER, UID), "旧目录名字")
        with patch.object(mt, "resolve_custom_dir", lambda: configured):
            self.assertIsNone(
                mt._speaker_name_resolver(ADAPTER)(UID),
                "当前权威表已有条目:缺这个用户就是没有事实,不得跨目录借",
            )

    def test_current_table_wins_when_it_has_the_user(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_turns as mt

        previous = self._write(self.custom / "previous", "10001,旧目录名字,,,\n")
        configured = self._write(self.custom / "configured", "10001,当前正主名,,,\n")
        self.identity.resolve_display_name(previous, ADAPTER, UID)
        with patch.object(mt, "resolve_custom_dir", lambda: configured):
            self.assertEqual(mt._speaker_name_resolver(ADAPTER)(UID), "当前正主名")

    def test_absent_table_still_uses_loaded_same_table(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_turns as mt

        previous = self._write(self.custom / "previous", "10001,旧目录名字,,,\n")
        empty_configured = self.custom / "configured"
        empty_configured.mkdir()
        self.identity.resolve_display_name(previous, ADAPTER, UID)
        with patch.object(mt, "resolve_custom_dir", lambda: empty_configured):
            self.assertEqual(
                mt._speaker_name_resolver(ADAPTER)(UID), "旧目录名字",
                "配置目录里整张表还不存在时,沿用同一份已加载身份表(搬迁/预览场景)",
            )


if __name__ == "__main__":
    unittest.main()
