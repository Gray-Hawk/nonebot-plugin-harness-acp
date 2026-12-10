"""长期记忆启动配置：功能开关与数据目录分离，路径绝不兼作开关。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401 - 插件包名与 mcp 隔离

from nonebot_plugin_harness_acp.config import Config  # noqa: E402
from nonebot_plugin_harness_acp.memory.embedding import (  # noqa: E402
    DEFAULT_MODEL_NAME,
)
from nonebot_plugin_harness_acp.memory.service import (  # noqa: E402
    MemoryServiceConfig,
    config_from_plugin_config,
)


class ExtractRunnerWiringTests(unittest.IsolatedAsyncioTestCase):
    """The factory defaults to the configured standard peer's current model."""

    async def test_default_factory_uses_plugin_acp_configuration(self) -> None:
        await self.assert_factory_options('', {})

    async def test_configured_extract_model_is_sent_verbatim(self) -> None:
        await self.assert_factory_options('internal-extract-1', {'model': 'internal-extract-1'})

    async def assert_factory_options(self, model, options):
        from unittest.mock import AsyncMock, patch
        from nonebot_plugin_harness_acp.config import plugin_config
        from nonebot_plugin_harness_acp.core.acp import internal_task
        from nonebot_plugin_harness_acp.memory.extract import build_extract_runner

        with patch.object(internal_task, 'run_text_task', AsyncMock(return_value='{"facts": []}')) as run:
            self.assertEqual(await build_extract_runner(timeout=4.0, **options)('PROMPT'), '{"facts": []}')
        run.assert_awaited_once()
        config, prompt, timeout = run.call_args.args
        self.assertIs(config, plugin_config)
        self.assertTrue(prompt.endswith('\n\nPROMPT'))
        self.assertEqual(timeout, 4.0)
        self.assertEqual(run.call_args.kwargs, {'model': model})


class ConfigFieldTests(unittest.TestCase):
    def test_memory_settings_exist_with_safe_defaults(self) -> None:
        cfg = Config(agent_acp_backend="standard", agent_acp_url="ws://127.0.0.1:1/acp")
        self.assertFalse(cfg.agent_memory_enabled)
        self.assertEqual(cfg.agent_memory_data_dir, "")
        self.assertEqual(cfg.agent_memory_embedding_model, DEFAULT_MODEL_NAME)
        self.assertEqual(cfg.agent_memory_embedding_cache_dir, "")
        self.assertEqual(cfg.agent_memory_extract_model, "")

    def test_data_dir_alone_never_enables_memory(self) -> None:
        """路径只是定位设置：配了目录但开关关闭，记忆仍不启动。"""
        cfg = Config(agent_acp_backend="standard", agent_acp_url="ws://127.0.0.1:1/acp",
                     agent_memory_data_dir="/tmp/longterm-memory",
                     agent_memory_embedding_cache_dir="/tmp/fastembed-custom")
        service_cfg = config_from_plugin_config(cfg)
        self.assertIsInstance(service_cfg, MemoryServiceConfig)
        self.assertFalse(service_cfg.enabled)
        self.assertEqual(str(service_cfg.data_dir), "/tmp/longterm-memory")
        self.assertEqual(str(service_cfg.embedding_cache_dir), "/tmp/fastembed-custom")

    def test_flag_and_model_settings_are_mapped(self) -> None:
        stub = SimpleNamespace(
            agent_memory_enabled=True,
            agent_memory_data_dir="/tmp/explicit",
            agent_memory_embedding_model="BAAI/bge-m3",
            agent_memory_embedding_cache_dir="/tmp/explicit-cache",
            agent_memory_extract_model="internal-extract-1",
        )
        service_cfg = config_from_plugin_config(stub)
        self.assertTrue(service_cfg.enabled)
        self.assertEqual(str(service_cfg.data_dir), "/tmp/explicit")
        self.assertEqual(service_cfg.model_name, "BAAI/bge-m3")
        self.assertEqual(str(service_cfg.embedding_cache_dir), "/tmp/explicit-cache")
        self.assertEqual(service_cfg.extract_model, "internal-extract-1")
        self.assertTrue(service_cfg.admin_enabled)

    def test_empty_path_falls_back_to_localstore_default(self) -> None:
        stub = SimpleNamespace(
            agent_memory_enabled=True,
            agent_memory_data_dir="",
            agent_memory_embedding_model="",
            agent_memory_embedding_cache_dir="   ",
            agent_memory_extract_model="",
        )
        service_cfg = config_from_plugin_config(stub)
        self.assertIsNone(service_cfg.data_dir)
        self.assertIsNone(service_cfg.embedding_cache_dir)
        self.assertEqual(service_cfg.model_name, DEFAULT_MODEL_NAME)


if __name__ == "__main__":
    unittest.main()
