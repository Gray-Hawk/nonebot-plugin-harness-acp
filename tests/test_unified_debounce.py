"""Unified public configuration contract; runtime replay lives in entry tests."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests import _bootstrap  # noqa: F401
from nonebot_plugin_harness_acp.core.chat_config import ChatConfig, parse_chat_config
from nonebot_plugin_harness_acp.core.config_store import ConfigSnapshotStore
from nonebot_plugin_harness_acp.core.config_templates import CHAT_CONFIG_TEMPLATE, load_yaml

OLD_DEBOUNCE_KEYS = (
    "reply_debounce_private_sec",
    "reply_debounce_group_sec",
    "reply_debounce_max_wait_sec",
)


class UnifiedDebounceConfigTests(unittest.TestCase):
    def test_generated_and_example_yaml_expose_only_unified_debounce(self):
        example = Path(__file__).resolve().parents[1] / "chat_config.example.yaml"
        for name, text in (("generated", CHAT_CONFIG_TEMPLATE), ("example", example.read_text(encoding="utf-8"))):
            with self.subTest(source=name):
                doc = load_yaml(text)
                self.assertEqual({k: v for k, v in doc.items() if k.startswith("reply_debounce")},
                                 {"reply_debounce_sec": 3.0})
                for key in OLD_DEBOUNCE_KEYS:
                    self.assertNotIn(key, text)
                self.assertEqual(doc["reply_delay_for_bot_sec"], 0.0)

    def test_only_unified_debounce_field_with_three_second_default(self):
        for cfg in (ChatConfig(), parse_chat_config({})):
            with self.subTest(cfg=cfg):
                fields = asdict(cfg)
                self.assertEqual({k: v for k, v in fields.items() if k.startswith("reply_debounce")},
                                 {"reply_debounce_sec": 3.0})

    def test_yaml_snapshot_readback_and_reload_preserve_bot_delay(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chat_config.yaml"
            path.write_text("reply_debounce_sec: 6.0\nreply_delay_for_bot_sec: 10.0\n", encoding="utf-8")
            store = ConfigSnapshotStore(
                label="chat_config", path_provider=lambda: path,
                parser=parse_chat_config, default_factory=ChatConfig,
            )
            self.assertEqual(store.get().reply_debounce_sec, 6.0)
            for value in (3.0, 0.0):
                with self.subTest(value=value):
                    path.write_text(f"reply_debounce_sec: {value}\nreply_delay_for_bot_sec: 10.0\n", encoding="utf-8")
                    doc = load_yaml(path.read_text(encoding="utf-8"))
                    self.assertTrue(set(OLD_DEBOUNCE_KEYS).isdisjoint(doc))
                    store.reload()
                    self.assertEqual(store.get().reply_debounce_sec, value)
                    self.assertEqual(store.get().reply_delay_for_bot_sec, 10.0)


if __name__ == "__main__":
    unittest.main()
