"""已移除字段与清理边界的回归断言。

覆盖已删除的 observable 合同：
- `background_task` 退出决策字段表与各接口 prompt：后台状态改由插件从真实登记
  查询（get_background_tasks），模型不再自报任务便签；
- 旧信封/旧持久化行里残留的未知旧字段按未知字段忽略，不恢复业务状态，也不会
  被重新写成现行或专用兼容字段；
- 离场任务便签的只写不弹登记点（task_notes.set_task_note / pop_task_note /
  message_feedback._record_background_note）已删除，插件提示便签仍然保留。
"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401

from nonebot_plugin_harness_acp.core import prompt_builder  # noqa: E402
from nonebot_plugin_harness_acp.core.acp import prompt_blocks
from nonebot_plugin_harness_acp.core import task_notes  # noqa: E402
from nonebot_plugin_harness_acp.core.active_session import ActiveSessionManager  # noqa: E402
from nonebot_plugin_harness_acp.core.storage.window_store import (  # noqa: E402
    WindowStore,
    session_from_payload,
    session_to_payload,
)
from nonebot_plugin_harness_acp.handlers import message_feedback  # noqa: E402


class RemovedFieldHygieneTests(unittest.TestCase):

    def test_prompts_do_not_offer_background_task(self) -> None:
        from nonebot_plugin_harness_acp.config import plugin_config

        previous = plugin_config.agent_acp_backend
        try:
            for interface in ("standard", "standard_stdio"):
                object.__setattr__(plugin_config, "agent_acp_backend", interface)
                prompts = {
                    "reactive": "\n\n".join(block["text"] for block in prompt_blocks.reactive()),
                    "private": "\n\n".join(block["text"] for block in prompt_blocks.passive(
                        adapter="onebotv11", is_private=True, user_id="u1",
                        group_id=None, private_decision=True,
                    )),
                }
                for path, prompt in prompts.items():
                    with self.subTest(interface=interface, path=path):
                        self.assertNotIn("background_task 便签", prompt)
        finally:
            object.__setattr__(plugin_config, "agent_acp_backend", previous)


    def test_legacy_control_line_is_not_a_body(self) -> None:
        # 旧信封控制行不再有语义，也不再算正文：没有分节符就一条都不发。
        from nonebot_plugin_harness_acp.core.reply_sections import units_from_text

        legacy = '{"legacy_unknown":"收尾"}\n{"body":"正文"}'
        self.assertEqual(units_from_text(legacy), [])
        # 被分节符包住时才是正文，按原文发送、不拆壳。
        self.assertEqual([u["body"] for u in units_from_text(f"§\n{legacy}\n§")], [legacy])

    def test_retired_background_task_field_is_gone_from_control(self) -> None:
        from nonebot_plugin_harness_acp.core import control_intent

        decision = {"background_task": "旧便签", "_control": {"reply_to": "m:1"}}
        effective = control_intent.resolve_control(decision)
        self.assertNotIn("background_task", effective)
        self.assertEqual(effective["reply_to"], "m:1")

    def test_old_window_payload_unknown_field_is_ignored(self) -> None:
        session = session_from_payload(
            "onebotv11",
            "g1",
            {
                "triggered_by": "u1",
                "started_at": 1,
                "last_active_at": 2,
                "expires_at": 3,
                "legacy_unknown": "旧字段",
            },
        )
        self.assertFalse(hasattr(session, "legacy_unknown"))
        self.assertNotIn("legacy_unknown", session_to_payload(session))

    def test_old_window_reply_state_is_not_restored_or_rewritten(self) -> None:
        obsolete = {"last_bot_reply_at": 100, "last_bot_reply_media": 2, "last_bot_reply_text": "old reply"}
        manager = ActiveSessionManager(default_ttl_sec=1)
        with TemporaryDirectory() as tmp:
            store = WindowStore(Path(tmp) / "windows.sqlite")
            try:
                store.upsert("onebotv11", "g1", {
                    "triggered_by": "u1", "started_at": 100, "last_active_at": 100,
                    "expires_at": 1100, "last_strong_activation_at": 100, "generation": 2,
                    **obsolete,
                }, 1100)
                self.assertEqual(manager.bind_store(store, now_ms=101), 1)
                session = manager.get("onebotv11", "g1")
                self.assertEqual((session.triggered_by, session.generation), ("u1", 2))
                self.assertTrue(all(not hasattr(session, name) for name in obsolete))
                _, _, migrated, _ = store.load_all()[0]
                self.assertFalse(migrated.keys() & obsolete.keys())

                self.assertTrue(manager.mark_bot_replied("onebotv11", "g1", now_ms=200,
                                                         media_count=1, text="new reply"))
                _, _, persisted, expires_at = store.load_all()[0]
                self.assertEqual((persisted["last_strong_activation_at"], expires_at), (200, 1200))
                self.assertFalse(persisted.keys() & obsolete.keys())
            finally:
                store.close()

    def test_background_note_dead_write_api_removed(self) -> None:
        self.assertFalse(hasattr(task_notes, "set_task_note"))
        self.assertFalse(hasattr(task_notes, "pop_task_note"))
        self.assertFalse(hasattr(message_feedback, "_record_background_note"))
        # 现行插件提示便签仍读写：清理不得误删真实提示链。
        self.assertTrue(callable(task_notes.push_plugin_note))
        self.assertTrue(callable(task_notes.pop_plugin_notes))


if __name__ == "__main__":
    unittest.main()
