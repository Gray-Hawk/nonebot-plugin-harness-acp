"""ACP 组包前的召回注入：正文零包装、closing reminder 不变、失败不阻断。

本文件用真实 ``_run_passive_turn`` / ``_run_reactive_turn`` 外壳，只替换外部 I/O；
断言召回块通过 ACP 的记忆字段传递，而不是回写会话正文。摘要经 ACP source 进入同一服务。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401 - 插件包名与 mcp 隔离

from nonebot_plugin_harness_acp.memory.recall import RecallResult  # noqa: E402
from nonebot_plugin_harness_acp.memory.service import logical_scope  # noqa: E402

BLOCK = "【记忆参考】以下为既往记录，仅在相关时参考：\n- 阿明喜欢冰美式（2026-11-20，来源 m:101）"
BASE_CONTEXT = "（当前时间：2026-11-28 13:00）"
CLOSING = "\n\n请直接输出正文。"


class StubMemoryService:
    """记录召回入参的门面替身；可注入失败与空置。"""

    def __init__(self, *, block: str = BLOCK, fail: BaseException | None = None,
                 started: bool = True) -> None:
        self.block = block
        self.fail = fail
        self.started = started
        self.calls: list[dict] = []
        self.ingested: list[dict] = []

    async def recall_block(self, query, *, scope, subject_id=None) -> str:
        self.calls.append({"query": query, "scope": scope, "subject_id": subject_id})
        if self.fail is not None:
            raise self.fail
        return self.block

    async def ingest_session(self, session_key, *, logical_scope, source, **kwargs):
        self.ingested.append({"session_key": session_key, "scope": logical_scope})
        return None


class _ChatReached(Exception):
    """捕获组包参数后立刻中止 turn，避免进入投递链。"""

    def __init__(self, kwargs) -> None:
        super().__init__("chat reached")
        self.kwargs = kwargs


def _cfg() -> MagicMock:
    cfg = MagicMock()
    cfg.group_profile_enabled = False
    cfg.sticker_vision_enabled = False
    cfg.history_message_limit = 5
    cfg.anchor_max_age_sec = 3600
    cfg.task_anchor_enabled = True
    return cfg


class _TurnHarness(unittest.IsolatedAsyncioTestCase):
    def _patches(self, *, capture: list, service, rendered, private: bool) -> dict:
        from nonebot_plugin_harness_acp.core.chat_result import ChatResult

        async def stop_at_chat(**kwargs):
            capture.append(kwargs)
            return ChatResult(raw_text='', is_local_refusal=True)

        cfg = _cfg()
        bot = MagicMock(self_id=1)
        sessions = MagicMock(get_if_trigger_alive=MagicMock(return_value=None))
        return {
            "load_misc_config": MagicMock(return_value=cfg),
            "load_chat_config": MagicMock(return_value=cfg),
            "load_media_config": MagicMock(return_value=cfg),
            "session_manager": MagicMock(get_session_key=MagicMock(return_value="sess")),

            "_current_delivery_generation": MagicMock(return_value=None),
            "_filter_current_rows": MagicMock(return_value=[]),
            "resolve_custom_dir": MagicMock(return_value=None),
            "build_group_profile_block": MagicMock(return_value=""),
            "build_media_address_index": MagicMock(return_value={}),
            "_collect_inline_image_urls": MagicMock(return_value=[]),
            "inline_image_frames": AsyncMock(return_value=[]),
            "inline_gif_frames": AsyncMock(return_value=[]),
            "_absent_media_note": MagicMock(return_value=""),
            "_chat_with_activity": stop_at_chat,
            "_turn_input_kwargs": MagicMock(return_value={"acp_message_id": "m:100"}),
            "_turn_system_kwargs": MagicMock(return_value={"acp_prompt_blocks": [{"type": "text", "text": "sys"}]}),
            "task_notes": MagicMock(push_plugin_note=MagicMock()),
            "get_bot_nickname": AsyncMock(return_value="nano"),
            "_memory_service": lambda: service,
            "build_passive_user_content": MagicMock(return_value=rendered),
            "build_reactive_user_content": MagicMock(return_value=rendered),
            "_mcp": MagicMock(
                message_buffer=MagicMock(get_recent=MagicMock(return_value=[])),
                active_sessions=sessions,
                delivery_ledger=None,
            ),
            "_speaker_name_resolver": MagicMock(return_value=None),
            "split_unpushed_messages": MagicMock(return_value=([], None)),
        }

    async def _run_passive(self, *, service, rendered, text: str = "我想喝点东西",
                           interface: str = "standard", private: bool = True):
        from nonebot_plugin_harness_acp.handlers import message_turns as mt
        from nonebot_plugin_harness_acp.config import plugin_config

        capture: list[dict] = []
        patches = self._patches(
            capture=capture, service=service, rendered=rendered, private=private
        )
        previous = plugin_config.agent_acp_backend
        object.__setattr__(plugin_config, "agent_acp_backend", interface)
        self.addCleanup(object.__setattr__, plugin_config, "agent_acp_backend", previous)
        with patch.multiple(mt, **patches), patch.object(plugin_config, 'agent_memory_enabled', True):
            await mt._run_passive_turn(
                bot=MagicMock(self_id=1), target=object(), adapter_name="onebotv11", user_id="u1",
                group_id=None, text=text, image_urls=[], is_private=private, now_ms=1,
            )
        return capture[0]

    async def _run_reactive(self, *, service, rendered, text: str = "我想喝点东西",
                            interface: str = "standard"):
        from nonebot_plugin_harness_acp.handlers import message_turns as mt
        from nonebot_plugin_harness_acp.config import plugin_config

        capture: list[dict] = []
        patches = self._patches(
            capture=capture, service=service, rendered=rendered, private=False
        )
        previous = plugin_config.agent_acp_backend
        object.__setattr__(plugin_config, "agent_acp_backend", interface)
        self.addCleanup(object.__setattr__, plugin_config, "agent_acp_backend", previous)
        with patch.multiple(mt, **patches), patch.object(plugin_config, 'agent_memory_enabled', True):
            await mt._run_reactive_turn(
                bot=MagicMock(self_id=1), target=object(), adapter_name="onebotv11", user_id="u1",
                group_id="g1", text=text, image_urls=[], is_direct=True, addressed_to_bot=True,
                now_ms=1, recent_override=[], ephemeral=True,
            )
        return capture[0]


def rendered(*, context: str = BASE_CONTEXT, closing: str = CLOSING):
    from nonebot_plugin_harness_acp.core.prompt_builder import RenderedTurnContent

    return RenderedTurnContent(
        content="REAL BODY", recent_references=context
    )


class TurnInjectionTests(_TurnHarness):
    async def test_reactive_request_context_gets_recall_block(self) -> None:
        service = StubMemoryService()
        kwargs = await self._run_reactive(service=service, rendered=rendered())
        self.assertEqual(service.calls[0]["query"], "我想喝点东西")
        self.assertEqual(
            service.calls[0]["scope"],
            logical_scope("onebotv11", is_private=False, user_id="u1", group_id="g1"),
        )
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(kwargs["acp_memory_block"], BLOCK)
        self.assertEqual(kwargs["user_content_override"], "REAL BODY")

    async def test_passive_request_context_gets_recall_block(self) -> None:
        service = StubMemoryService()
        kwargs = await self._run_passive(service=service, rendered=rendered())
        self.assertEqual(service.calls[0]["query"], "我想喝点东西")
        self.assertEqual(
            service.calls[0]["scope"],
            logical_scope("onebotv11", is_private=True, user_id="u1", group_id=None),
        )
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(kwargs["acp_memory_block"], BLOCK)
        self.assertEqual(kwargs["user_content_override"], "REAL BODY")

    async def test_empty_recall_leaves_contract_byte_identical(self) -> None:
        """没有召回：request_context 逐字不变（不多空行、不多块）。"""
        kwargs = await self._run_reactive(
            service=StubMemoryService(block=""), rendered=rendered()
        )
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(kwargs["user_content_override"], "REAL BODY")

    async def test_recall_failure_does_not_block_chat(self) -> None:
        service = StubMemoryService(fail=RuntimeError("memory exploded"))
        kwargs = await self._run_reactive(service=service, rendered=rendered())
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(kwargs["user_content_override"], "REAL BODY")

    async def test_standard_acp_recalls_in_same_scope(self) -> None:
        service = StubMemoryService()
        kwargs = await self._run_reactive(
            service=service, rendered=rendered(), interface="standard"
        )
        self.assertEqual(service.calls[0]["scope"], "qqtpc:group:g1")
        self.assertEqual(service.ingested, [])
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})

class BlankBodyGuardTests(_TurnHarness):
    """空白正文在 ACP 入口直接空置：不召回、不调度回采、组包逐字不变。"""

    async def _assert_blank(self, text: str) -> None:
        from nonebot_plugin_harness_acp.handlers import message_turns as mt

        service = StubMemoryService(started=True)
        scheduled: list[str] = []

        def fake_spawn(coro, *, name=None):
            scheduled.append(str(name))
            coro.close()

        with patch.object(mt, "spawn_bg_task", fake_spawn):
            reactive = await self._run_reactive(
                service=service, rendered=rendered(), text=text
            )
        self.assertEqual(service.calls, [])  # 连 recall_block 都没进
        self.assertEqual(service.ingested, [])
        self.assertEqual(scheduled, [])
        self.assertEqual(reactive["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(reactive["user_content_override"], "REAL BODY")

        service.calls.clear()
        service.ingested.clear()
        with patch.object(mt, "spawn_bg_task", fake_spawn):
            passive = await self._run_passive(
                service=service, rendered=rendered(), text=text
            )
        self.assertEqual(service.calls, [])
        self.assertEqual(service.ingested, [])
        self.assertEqual(passive["acp_turn_context"], {"recentReferences": BASE_CONTEXT})

    async def test_pure_whitespace_body_is_blank(self) -> None:
        await self._assert_blank("   \u3000\n\t ")

    async def test_body_empty_after_bot_mention_strip_is_blank(self) -> None:
        """适配器剥掉 @bot 后的空正文就是空串：同样一次模型/索引都不碰。"""
        await self._assert_blank("")

    async def test_normal_query_is_stripped_and_still_recalls(self) -> None:
        service = StubMemoryService()
        kwargs = await self._run_reactive(
            service=service, rendered=rendered(), text="  我想喝点东西\n"
        )
        self.assertEqual(service.calls[0]["query"], "我想喝点东西")
        self.assertEqual(kwargs["acp_turn_context"], {"recentReferences": BASE_CONTEXT})
        self.assertEqual(kwargs["acp_memory_block"], BLOCK)






if __name__ == "__main__":
    unittest.main()
