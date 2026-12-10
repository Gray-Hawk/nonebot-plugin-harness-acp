"""send_file：本地非图片文件的 MCP 出站工具（复用 send_local_files 原生上传链路）。

生产样本（肥鱼 2026-12-09 私聊）：模型生成了 17.6KB 的 markdown，却只能回
"我这边没有一个 MCP 工具能上传文件"；它唯一能试的 push_message 在轮内被拒
（turn in progress），随后两轮都以"没有上传通道"收场。本文件锁定：

- send_file 是独立 MCP 工具（adapter + file_paths 必填，群/私目标二选一）；
- 私聊 Milky / 群 OneBot 用真实适配器序列化参数（upload_private_file /
  upload_group_file）走同一条原生上传链路，工具结果与协议回执一致；
- 图片仍走图片消息通道（这里拒绝并给出 MEDIA: 提示），不被当成文件上传；
- 路径不存在、白名单外、超体积、平台拒绝都逐项显式失败；部分成功 ok=false，
  绝不假成功。
"""

from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tests import _bootstrap  # noqa: F401
from tests.test_qqtpc_outbound import accepted, wire_peer

from nonebot_plugin_harness_acp import config
from nonebot_plugin_harness_acp.core import media_whitelist, outbound
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.mcp import server
from nonebot_plugin_harness_acp.mcp.tools import push_message as push
from nonebot_plugin_harness_acp.mcp.tools import send_file as sf

PRIVATE_PEER = "1581124503"
GROUP = "462540549"


def _build_app():
    real_factory = server.FastMCP
    holder = {}

    def capture(*args, **kwargs):
        instance = real_factory(*args, **kwargs)
        holder["mcp"] = instance
        return instance

    with patch.object(server, "FastMCP", new=capture):
        server.build_mcp_app(
            message_buffer=None,
            active_sessions=None,
            bot_registry=None,
            message_store=None,
            image_cache=None,
        )
    return holder["mcp"]


class SendFileRegistrationTests(unittest.TestCase):
    def test_send_file_is_registered_with_file_paths_and_single_target(self) -> None:
        mcp = _build_app()
        tool = asyncio.run(mcp.get_tool("send_file"))
        self.assertIsNotNone(tool)
        schema = tool.parameters
        self.assertEqual(set(schema.get("required", [])), {"adapter", "file_paths"})
        properties = schema.get("properties", {})
        self.assertIn("group_id", properties)
        self.assertIn("user_id", properties)
        description = str(tool.description or "")
        self.assertIn("non-image", description)
        self.assertIn("MEDIA:", description)
        self.assertIn("allowlisted", description)


class _Sessions:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    def is_alive_for_trigger(self, adapter: str, group_id: str, now_ms: int) -> bool:
        return self.alive


class _Registry:
    def __init__(self, bot, group_id: str) -> None:
        self.bot = bot
        self.group_id = group_id

    def get(self, adapter: str, scope: str, scope_id: str):
        if scope != "group" or scope_id != self.group_id:
            return None
        return SimpleNamespace(
            bot_self_id=str(self.bot.self_id),
            target=SimpleNamespace(private=False, id=self.group_id),
        )


async def _send(inp, *, bot, alive: bool = True, private_route=None,
                private_allowed: bool = True, registry_group: str = "") -> sf.SendFileResult:
    """只替换平台边界与会话存活判定；目标校验/白名单/上传链路都是真的。"""
    patches = [
        patch.object(push, "get_bot", new=lambda _sid: bot),
        patch(
            "nonebot_plugin_harness_acp.core.user_lists.private_allowed",
            return_value=private_allowed,
        ),
    ]
    if private_route is not None:
        patches.append(patch.object(push, "_resolve_private_push", return_value=private_route))
    for item in patches:
        item.start()
    try:
        return await sf.send_file_impl(
            inp,
            active_sessions=_Sessions(alive),
            bot_registry=_Registry(bot, registry_group),
            scope=CallerScope.dev(),
        )
    finally:
        for item in reversed(patches):
            item.stop()


class SendFileUploadTests(unittest.IsolatedAsyncioTestCase):
    def _use_allowlist(self, root: Path) -> Path:
        """把插件定制目录钉在临时根上；白名单内目录是 <root>/scratch。"""
        (root / "scratch").mkdir(parents=True, exist_ok=True)
        self.enterContext(
            patch.object(config.plugin_config, "agent_custom_dir", str(root))
        )
        self.enterContext(
            patch.object(
                media_whitelist,
                "load_media_config",
                return_value=SimpleNamespace(media_allow_dirs=""),
            )
        )
        self.enterContext(
            patch.object(
                outbound,
                "load_media_config",
                return_value=SimpleNamespace(media_allow_dirs="", local_file_max_mb=50),
            )
        )
        return root / "scratch"

    async def test_milky_private_markdown_matches_production_sample(self) -> None:
        """原失败示例同类文件（私聊 .md，约 18KB）真实走 upload_private_file。"""
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "WARNO打分逻辑拆解.md"
            path.write_text("# 打分逻辑\n" + "公式" * 6000, encoding="utf-8")
            self.assertGreater(path.stat().st_size, 17_000)
            bot, frames = wire_peer("milky", accepted({"file_id": "file-ref"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertTrue(result.ok, result)
            self.assertEqual((result.sent, result.failed), (1, 0))
            self.assertEqual([(f.path, f.ok, f.status) for f in result.files],
                             [(str(path), True, "sent")])
            self.assertEqual(frames, [{
                "action": "upload_private_file",
                "params": {
                    "file_uri": path.as_uri(),
                    "file_name": "WARNO打分逻辑拆解.md",
                    "user_id": int(PRIVATE_PEER),
                },
            }])

    async def test_onebot_group_zip_uploads_with_native_params(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "更新包.zip"
            path.write_bytes(b"PK\x03\x04" + b"x" * 2048)
            bot, frames = wire_peer("onebotv11", accepted({"file_id": "file-ref"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="onebotv11", group_id=GROUP, file_paths=[str(path)]
                ),
                bot=bot,
                registry_group=GROUP,
            )
            self.assertTrue(result.ok, result)
            self.assertEqual((result.sent, result.failed), (1, 0))
            self.assertEqual(frames, [{
                "action": "upload_group_file",
                "params": {
                    "group_id": int(GROUP),
                    "file": str(path),
                    "name": "更新包.zip",
                },
            }])

    async def test_image_path_is_rejected_and_kept_on_image_channel(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "chart.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            bot, frames = wire_peer("milky", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual((result.sent, result.failed), (0, 1))
            self.assertEqual(result.files[0].status, "rejected")
            self.assertIn("MEDIA:", result.files[0].error)
            self.assertIn("image messages", result.files[0].error)
            self.assertEqual(frames, [])

    async def test_path_outside_allowlist_reports_the_allowed_roots(self) -> None:
        with TemporaryDirectory() as allowed_tmp, TemporaryDirectory() as outside_tmp:
            scratch = self._use_allowlist(Path(allowed_tmp))
            path = Path(outside_tmp) / "report.md"
            path.write_text("outside", encoding="utf-8")
            bot, frames = wire_peer("milky", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.files[0].status, "rejected")
            self.assertIn("outside the allowlisted roots", result.files[0].error)
            self.assertIn(str(scratch), result.files[0].error)
            self.assertEqual(frames, [])

    async def test_missing_file_is_rejected_with_reason(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "missing.md"
            bot, frames = wire_peer("milky", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.files[0].status, "rejected")
            self.assertIn("does not exist", result.files[0].error)
            self.assertEqual(frames, [])

    async def test_oversize_file_is_rejected_with_reason(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            self.enterContext(
                patch.object(
                    outbound,
                    "load_media_config",
                    return_value=SimpleNamespace(media_allow_dirs="", local_file_max_mb=0),
                )
            )
            path = scratch / "big.bin"
            path.write_bytes(b"x")
            bot, frames = wire_peer("milky", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.files[0].status, "rejected")
            self.assertIn("0-byte limit", result.files[0].error)
            self.assertEqual(frames, [])

    async def test_in_turn_upload_is_not_blocked_by_push_message_inflight_guard(self) -> None:
        """文件上传不是聊天正文：生产失败发生在轮内，send_file 不得复制 push_message 的轮内拒绝。"""
        from nonebot_plugin_harness_acp import mcp

        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot, frames = wire_peer("milky", accepted({"file_id": "file-ref"}))
            self.enterContext(
                patch.object(mcp, "inflight", SimpleNamespace(is_inflight=lambda key: True))
            )
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertTrue(result.ok, result)
            self.assertEqual(result.sent, 1)
            self.assertEqual(len(frames), 1)

    async def test_platform_rejection_is_failed_not_success(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot, frames = wire_peer(
                "milky", {"status": "failed", "retcode": 1400, "data": None}
            )
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual((result.sent, result.failed), (0, 1))
            self.assertEqual(result.files[0].status, "failed")
            self.assertIn("ActionFailed", result.files[0].error)
            self.assertEqual(len(frames), 1)

    async def test_platform_permission_error_is_failed_not_success(self) -> None:
        """与生产 11-06 EACCES 同类：本地读不了的文件必须显式失败。"""
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot = SimpleNamespace(self_id="3762153200")
            self.enterContext(
                patch.object(
                    outbound.qqtpc_api,
                    "upload_local_file",
                    side_effect=PermissionError("EACCES: permission denied, open 'report.md'"),
                )
            )
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    "3762153200",
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual((result.sent, result.failed), (0, 1))
            self.assertEqual(result.files[0].status, "failed")
            self.assertIn("PermissionError", result.files[0].error)
            self.assertIn("EACCES", result.files[0].error)

    async def test_partial_batch_reports_each_file(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            good = scratch / "good.md"
            good.write_text("ok", encoding="utf-8")
            missing = scratch / "late.md"
            bot, frames = wire_peer("milky", accepted({"file_id": "file-ref"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER,
                    file_paths=[str(good), str(missing)],
                ),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual((result.sent, result.failed), (1, 1))
            self.assertEqual([f.status for f in result.files], ["sent", "rejected"])
            self.assertEqual(len(frames), 1)

    async def test_official_qq_reports_unsupported_without_calling_platform(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot = SimpleNamespace(self_id="999", adapter=SimpleNamespace(get_name=lambda: "QQ"))
            result = await _send(
                sf.SendFileInput(adapter="qq", user_id=PRIVATE_PEER, file_paths=[str(path)]),
                bot=bot,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    "999",
                ),
            )
            self.assertFalse(result.ok)
            self.assertEqual(result.files[0].status, "unsupported")
            self.assertIn("does not support local file upload", result.files[0].error)

    async def test_group_without_active_session_is_refused_before_upload(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot, frames = wire_peer("onebotv11", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="onebotv11", group_id=GROUP, file_paths=[str(path)]
                ),
                bot=bot,
                alive=False,
                registry_group=GROUP,
            )
            self.assertFalse(result.ok)
            self.assertIn("no active reactive session", result.error)
            self.assertTrue(all(f.status == "failed" for f in result.files))
            self.assertEqual(frames, [])

    async def test_private_target_outside_allowlist_is_refused_before_upload(self) -> None:
        with TemporaryDirectory() as tmp:
            scratch = self._use_allowlist(Path(tmp))
            path = scratch / "report.md"
            path.write_text("body", encoding="utf-8")
            bot, frames = wire_peer("milky", accepted({"file_id": "unused"}))
            result = await _send(
                sf.SendFileInput(
                    adapter="milky", user_id=PRIVATE_PEER, file_paths=[str(path)]
                ),
                bot=bot,
                private_allowed=False,
                private_route=(
                    bot,
                    SimpleNamespace(private=True, id=PRIVATE_PEER),
                    str(bot.self_id),
                ),
            )
            self.assertFalse(result.ok)
            self.assertIn("白名单", result.error)
            self.assertEqual(frames, [])


class PushMessageFileHintTests(unittest.IsolatedAsyncioTestCase):
    """push_message 收到本地路径时，把非图片文件明确指向 send_file。"""

    async def _call(self, image_urls):
        from nonebot_plugin_harness_acp import mcp
        from nonebot_plugin_harness_acp.mcp.tools import push_message as push

        bot = SimpleNamespace(self_id="3762153200")
        target = SimpleNamespace(private=True, id=PRIVATE_PEER)
        receipt = SimpleNamespace(msg_ids=["1"], primary_qq_message_id="1")
        inp = push.PushMessageInput(
            adapter="milky", user_id=PRIVATE_PEER, text="文件已生成", image_urls=image_urls
        )
        with patch.object(mcp, "inflight", None), \
             patch(
                 "nonebot_plugin_harness_acp.core.user_lists.private_allowed",
                 return_value=True,
             ), \
             patch.object(
                 push, "_resolve_private_push",
                 return_value=(bot, target, "3762153200"),
             ), \
             patch.object(
                 push, "send_text_with_media", new=AsyncMock(return_value=receipt)
             ):
            return await push.push_message_impl(
                inp, active_sessions=None, bot_registry=None, scope=CallerScope.dev()
            )

    async def test_non_image_local_path_warning_points_to_send_file(self) -> None:
        result = await self._call(["/home/feiyu/.dsh/nb-workspace/warno_unpack/WARNO打分逻辑拆解.md"])
        self.assertTrue(result.ok)
        self.assertEqual(
            result.skipped_images,
            ["/home/feiyu/.dsh/nb-workspace/warno_unpack/WARNO打分逻辑拆解.md"],
        )
        self.assertIn("send_file", result.warning)
        self.assertIn("non-image", result.warning)

    async def test_image_local_path_keeps_image_channel_hint(self) -> None:
        result = await self._call(["/home/feiyu/.dsh/nb-workspace/chart.png"])
        self.assertTrue(result.ok)
        self.assertIn("MEDIA:", result.warning)
        self.assertNotIn("send_file", result.warning)


class PrivateRateLimitTests(unittest.TestCase):
    """文件交付与回复通道同权：不消耗「主动发消息」的令牌桶。"""

    def test_send_file_bypasses_proactive_rate_limit_but_push_message_does_not(self) -> None:
        from nonebot_plugin_harness_acp.handlers import message_relay

        bot = SimpleNamespace(self_id="3762153200")
        target = SimpleNamespace(private=True, id=PRIVATE_PEER)
        with patch.object(message_relay, "_wake_rate_limited", return_value="限频中"), \
             patch.object(message_relay, "_resolve_wake_route", return_value=(bot, target)):
            self.assertEqual(push._resolve_private_push("milky", PRIVATE_PEER), "限频中")
            self.assertEqual(
                push._resolve_private_push("milky", PRIVATE_PEER, rate_limited=False),
                (bot, target, "3762153200"),
            )


if __name__ == "__main__":
    unittest.main()
