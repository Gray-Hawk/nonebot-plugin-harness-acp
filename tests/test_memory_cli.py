"""独立 CLI（``agent-memory``）行为测试。

被测模块：``memory/cli.py``。CLI 只是本机管理接口的客户端：
- 全程走 Unix socket，不直接打开 SQLite/Qdrant，也不加载嵌入模型；
- delete/reindex/backfill --apply 必须显式确认；
- 输出只含必要事实与来源，不泄露凭据；
- NB 未运行时给出明确错误码与提示。

测试用真实的管理接口（``memory/admin.py`` ＋ mock service）跑在独立线程里，
CLI 在主线程同步调用，避免同循环阻塞。
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = ROOT / "nonebot_plugin_harness_acp" / "memory" / "cli.py"
ADMIN_PATH = ROOT / "nonebot_plugin_harness_acp" / "memory" / "admin.py"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cli = _load("nonebot_plugin_harness_acp.memory.cli", CLI_PATH)
admin = _load("nonebot_plugin_harness_acp.memory.admin", ADMIN_PATH)
fakes = _load("tests._memory_admin_fakes", ROOT / "tests" / "_memory_admin_fakes.py")
RecordingMemoryAdminService = fakes.RecordingMemoryAdminService


class ThreadedAdmin:
    """把真实管理接口跑在独立线程的事件循环里。"""

    def __init__(self, service, data_dir: Path) -> None:
        self.service = service
        self.data_dir = data_dir
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._server = None
        self._error: BaseException | None = None

    def _run(self) -> None:
        async def main() -> None:
            self._server = admin.AdminServer(self.service, self.data_dir)
            await self._server.start()
            self._loop = asyncio.get_running_loop()
            self._stop = asyncio.Event()
            self._ready.set()
            await self._stop.wait()
            await self._server.stop()

        try:
            asyncio.run(main())
        except BaseException as exc:  # pragma: no cover - 线程启动失败才走到
            self._error = exc
            self._ready.set()

    def start(self) -> Path:
        self._thread.start()
        if not self._ready.wait(15):
            raise AssertionError("管理接口线程未就绪")
        if self._error is not None:
            raise self._error
        return self._server.path

    def stop(self) -> None:
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None:
            loop.call_soon_threadsafe(stop.set)
        self._thread.join(15)


def run_cli(*argv: str, socket_path: Path | None = None) -> tuple[int, str, str]:
    """在进程内跑 CLI，捕获 stdout/stderr 与返回码。"""
    args = list(argv) if socket_path is None else ["--socket", str(socket_path), *argv]
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.service = RecordingMemoryAdminService()
        self.admin = ThreadedAdmin(self.service, self.tmp / "long_term")
        self.socket = self.admin.start()

    def tearDown(self):
        self.admin.stop()
        self._tmp.cleanup()

    # ---- helpers -----------------------------------------------------
    def run_cli(self, *argv: str):
        return run_cli(*argv, socket_path=self.socket)


class HelpAndLazyImportTests(unittest.TestCase):
    def test_help_lists_all_commands(self):
        code, out, _ = run_cli("--help")
        self.assertEqual(code, 0)
        for command in (
            "status",
            "search",
            "show",
            "correct",
            "retract",
            "delete",
            "reindex",
            "backfill",
        ):
            self.assertIn(command, out)

    def test_cli_does_not_import_models_or_plugin_stack(self):
        """子进程里按文件路径加载 CLI，确认没把模型/插件栈拉进来。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            probe = Path(tmpdir) / "probe_lazy.py"
            probe.write_text(
                "\n".join(
                    [
                        "import importlib.util, sys",
                        "import contextlib, io",
                        f"spec = importlib.util.spec_from_file_location('nbha_cli', {str(CLI_PATH)!r})",
                        "module = importlib.util.module_from_spec(spec)",
                        "spec.loader.exec_module(module)",
                        "with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):",
                        "    code_help = module.main(['--help'])",
                        "    after_help = set(sys.modules)",
                        "    code_status = module.main(['status', '--socket', '/nonexistent/admin.sock'])",
                        "after_status = set(sys.modules)",
                        "banned = ['qdrant_client', 'qdrant', 'fastembed', 'onnxruntime', 'numpy',",
                        "          'nonebot', 'starlette', 'uvicorn', 'nonebot_plugin_harness_acp.memory.index',",
                        "          'nonebot_plugin_harness_acp.memory.embedding', 'nonebot_plugin_harness_acp.memory.service', 'nonebot_plugin_harness_acp.memory.store']",
                        "for name in banned:",
                        "    print(name, name in after_help, name in after_status)",
                        "print('exit', code_help, code_status)",
                    ]
                ),
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(probe)],
                capture_output=True,
                text=True,
                cwd=tmpdir,
                timeout=120,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [line.split() for line in result.stdout.strip().splitlines()]
        exit_line = lines[-1]
        self.assertEqual(exit_line, ["exit", "0", "3"], result.stdout)
        for name, after_help, after_status in lines[:-1]:
            self.assertEqual(after_help, "False", f"--help 后导入了 {name}")
            self.assertEqual(after_status, "False", f"status 后导入了 {name}")


class StatusAndQueryTests(CliTestCase):
    def test_status_prints_core_facts(self):
        code, out, err = self.run_cli("status")
        self.assertEqual(code, 0, err)
        self.assertIn("事实", out)
        self.assertIn("2", out)
        self.assertIn("待处理任务: 1", out)
        self.assertIn("fp-abc", out)
        self.assertIn("ready", out)
        self.assertEqual(self.service.call_names, ["status"])

    def test_status_never_prints_credentials(self):
        self.service._status = {
            "facts": {"total": 1, "active": 1},
            "admin_token": "SECRET-TOKEN-1",
            "index": {"state": "ready"},
        }
        code, out, err = self.run_cli("status")
        self.assertEqual(code, 0, err)
        self.assertNotIn("SECRET-TOKEN-1", out + err)
        code, out, err = self.run_cli("status", "--json")
        self.assertEqual(code, 0, err)
        self.assertNotIn("SECRET-TOKEN-1", out + err)
        json.loads(out)

    def test_status_accepts_flat_store_stats_shape(self):
        """真实 service 可能直接给 store.Stats 的扁平字段，渲染要兼容。"""
        self.service._status = {
            "active": 2,
            "quarantined": 1,
            "retracted": 0,
            "indexed": 2,
            "pending_jobs": 3,
            "summaries": 5,
            "cursors": 1,
            "model_fingerprint": "fp-xyz",
            "index_state": "ready",
            "data_dir": "/tmp/mem",
            "socket": "/tmp/mem/admin.sock",
        }
        code, out, err = self.run_cli("status")
        self.assertEqual(code, 0, err)
        self.assertIn("事实: 3（active 2 / quarantined 1 / retracted 0）", out)
        self.assertIn("待处理任务: 3", out)
        self.assertIn("fp-xyz", out)
        self.assertIn("ready", out)
        self.assertIn("摘要: 5", out)

    def test_json_output_is_valid_json(self):
        code, out, err = self.run_cli("status", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["facts"]["active"], 2)

    def test_unexpected_payload_shape_is_reported(self):
        self.service._status = ["not", "a", "mapping"]
        code, out, err = self.run_cli("status")
        self.assertEqual(code, 1)
        self.assertIn("形状", err)
        self.assertNotIn("Traceback", out + err)

    def test_search_prints_sources(self):
        code, out, err = self.run_cli("search", "冰美式")
        self.assertEqual(code, 0, err)
        self.assertIn("m:12345", out)

    def test_search_forwards_scope_and_limit(self):
        code, out, err = self.run_cli("search", "冰美式", "--scope", "qqtpc:group:1001", "--limit", "3")
        self.assertEqual(code, 0, err)
        self.assertIn("阿明喜欢冰美式", out)
        self.assertIn("m:12345", out)
        name, kwargs = self.service.calls[-1]
        self.assertEqual(name, "search")
        self.assertEqual(kwargs, {"query": "冰美式", "scope": "qqtpc:group:1001", "limit": 3})

    def test_search_empty_result_says_so(self):
        self.service._search = []
        code, out, err = self.run_cli("search", "不存在")
        self.assertEqual(code, 0, err)
        self.assertIn("没有命中", out)

    def test_show_prints_revision_sources_and_index_state(self):
        code, out, err = self.run_cli("show", "f-1")
        self.assertEqual(code, 0, err)
        self.assertIn("revision 2", out)
        self.assertIn("m:12345", out)
        self.assertIn("我一般喝冰美式", out)
        self.assertIn("indexed", out)
        self.assertEqual(self.service.calls[-1], ("show", {"fact_id": "f-1"}))

    def test_show_missing_fact_exits_nonzero_without_traceback(self):
        self.service._show = None
        code, out, err = self.run_cli("show", "f-x")
        self.assertEqual(code, 1)
        self.assertIn("未找到", err)
        self.assertNotIn("Traceback", out + err)


class MutationTests(CliTestCase):
    def test_correct_sends_text_sources_and_note(self):
        code, out, err = self.run_cli(
            "correct", "f-1", "--text", "阿明改喝热美式", "--source", "m:999", "--note", "本人更正"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("revision 3", out)
        name, kwargs = self.service.calls[-1]
        self.assertEqual(name, "correct")
        self.assertEqual(kwargs["fact_id"], "f-1")
        self.assertEqual(kwargs["text"], "阿明改喝热美式")
        self.assertEqual(kwargs["sources"], [{"message_id": "m:999"}])
        self.assertEqual(kwargs["note"], "本人更正")

    def test_correct_requires_source(self):
        code, _, err = self.run_cli("correct", "f-1", "--text", "新文本")
        self.assertEqual(code, 2)
        self.assertIn("--source", err)
        self.assertEqual(self.service.call_names, [])

    def test_retract_passes_reason(self):
        code, out, err = self.run_cli("retract", "f-1", "--reason", "对方否认")
        self.assertEqual(code, 0, err)
        self.assertIn("撤回", out)
        self.assertEqual(
            self.service.calls[-1], ("retract", {"fact_id": "f-1", "reason": "对方否认"})
        )

    def test_delete_needs_yes_in_non_interactive_mode(self):
        code, _, err = self.run_cli("delete", "f-1")
        self.assertEqual(code, 2)
        self.assertIn("--yes", err)
        self.assertEqual(self.service.call_names, [])

    def test_delete_with_yes_deletes(self):
        code, out, err = self.run_cli("delete", "f-1", "--yes")
        self.assertEqual(code, 0, err)
        self.assertIn("已删除", out)
        self.assertEqual(self.service.calls[-1], ("delete", {"fact_id": "f-1"}))

    def test_delete_interactive_confirmation_accepts_yes(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True
        with mock.patch.object(sys, "stdin", fake_stdin), mock.patch("builtins.input", return_value="yes"):
            code, out, err = self.run_cli("delete", "f-1")
        self.assertEqual(code, 0, err + out)
        self.assertEqual(self.service.call_names, ["delete"])

    def test_delete_interactive_refusal_aborts(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True
        with mock.patch.object(sys, "stdin", fake_stdin), mock.patch("builtins.input", return_value="no"):
            code, _, err = self.run_cli("delete", "f-1")
        self.assertEqual(code, 2)
        self.assertIn("已取消", err)
        self.assertEqual(self.service.call_names, [])

    def test_reindex_needs_yes_and_is_a_full_rebuild(self):
        code, _, err = self.run_cli("reindex")
        self.assertEqual(code, 2)
        self.assertIn("--yes", err)
        self.assertEqual(self.service.call_names, [])

        code, out, err = self.run_cli("reindex", "--yes")
        self.assertEqual(code, 0, err)
        self.assertIn("v2", out)
        self.assertIn("v1", out)
        self.assertIn("全量", out)
        self.assertEqual(self.service.calls[-1], ("reindex", {}))

    def test_reindex_rejects_the_removed_scope_flag(self):
        """局部重建入口已删除：旧脚本带 --scope 必须在本地就被拒，不发请求。"""
        code, _, err = self.run_cli("reindex", "--scope", "qqtpc:group:1001", "--yes")
        self.assertEqual(code, 2)
        self.assertIn("--scope", err)
        self.assertEqual(self.service.call_names, [])

    def test_backfill_dry_run_prints_report(self):
        code, out, err = self.run_cli("backfill", "--dry-run")
        self.assertEqual(code, 0, err)
        self.assertIn("dry-run", out)
        self.assertIn("扫描 12", out)
        self.assertIn("可入库 7", out)
        self.assertIn("排除 3", out)
        self.assertIn("隔离 2", out)
        self.assertIn("protocol_wrapper", out)
        self.assertEqual(self.service.calls[-1], ("backfill", {"dry_run": True}))

    def test_backfill_apply_needs_yes(self):
        code, _, err = self.run_cli("backfill", "--apply")
        self.assertEqual(code, 2)
        self.assertIn("--yes", err)
        self.assertEqual(self.service.call_names, [])

    def test_backfill_apply_with_yes(self):
        self.service._backfill = {"dry_run": False, "scanned": 12, "accepted": 7, "excluded": 3, "quarantined": 2}
        code, out, err = self.run_cli("backfill", "--apply", "--yes")
        self.assertEqual(code, 0, err)
        self.assertIn("apply", out)
        self.assertEqual(self.service.calls[-1], ("backfill", {"dry_run": False}))

    def test_backfill_requires_mode(self):
        code, _, err = self.run_cli("backfill")
        self.assertEqual(code, 2)
        self.assertIn("--dry-run", err)
        self.assertEqual(self.service.call_names, [])


class ErrorPathTests(unittest.TestCase):
    def test_missing_server_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            socket_path = Path(tmp) / "missing" / "admin.sock"
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(["status", "--socket", str(socket_path)])
        self.assertEqual(code, 3)
        self.assertIn("未运行", err.getvalue())
        self.assertIn(str(socket_path), err.getvalue())
        self.assertNotIn("Traceback", out.getvalue() + err.getvalue())

    def test_stale_socket_without_listener_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            socket_path = Path(tmp) / "admin.sock"
            stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stale.bind(str(socket_path))
            stale.close()  # 只留文件不监听：模拟上次异常退出
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(["status", "--socket", str(socket_path)])
        self.assertEqual(code, 3)
        self.assertIn("无人监听", err.getvalue())
        self.assertNotIn("Traceback", out.getvalue() + err.getvalue())

    def test_remote_error_is_reported_and_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = RecordingMemoryAdminService(
                errors={"status": admin.MemoryAdminError("unavailable", "长期记忆未启用")}
            )
            server = ThreadedAdmin(service, Path(tmp) / "long_term")
            path = server.start()
            try:
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = cli.main(["status", "--socket", str(path)])
            finally:
                server.stop()
        self.assertEqual(code, 1)
        self.assertIn("长期记忆未启用", err.getvalue())

    def test_unknown_command_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["frobnicate"])
        self.assertEqual(code, 2)


class EnvironmentTests(unittest.TestCase):
    """依赖缺失与 NB 未运行必须给出明确错误，而不是 traceback。"""

    def test_missing_socket_needs_no_http_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            socket_path = Path(tmp) / "missing" / "admin.sock"
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(sys.modules, {"httpx": None}), contextlib.redirect_stdout(
                out
            ), contextlib.redirect_stderr(err):
                code = cli.main(["status", "--socket", str(socket_path)])
        self.assertEqual(code, 3, err.getvalue())
        self.assertIn("未运行", err.getvalue())

    def test_missing_httpx_is_reported_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = ThreadedAdmin(RecordingMemoryAdminService(), Path(tmp) / "long_term")
            path = server.start()
            try:
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.dict(sys.modules, {"httpx": None}), contextlib.redirect_stdout(
                    out
                ), contextlib.redirect_stderr(err):
                    code = cli.main(["status", "--socket", str(path)])
            finally:
                server.stop()
        self.assertEqual(code, 1, err.getvalue())
        self.assertIn("httpx", err.getvalue())
        self.assertNotIn("Traceback", out.getvalue() + err.getvalue())


class LazyModelImportTests(unittest.TestCase):
    """在有 qdrant/fastembed 的环境里证明 CLI 也不会顺手导入它们。"""

    def test_cli_stays_light_even_when_model_libs_are_installed(self):
        python = sys.executable
        availability = subprocess.run(
            [python, "-c", "import qdrant_edge, fastembed, httpx"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if availability.returncode != 0:
            self.skipTest(f"该 venv 缺少模型运行库：{availability.stderr.strip()[:200]}")
        with tempfile.TemporaryDirectory() as tmpdir:
            probe = Path(tmpdir) / "probe_models.py"
            probe.write_text(
                "\n".join(
                    [
                        "import contextlib, importlib.util, io, sys",
                        f"spec = importlib.util.spec_from_file_location('nbha_cli', {str(CLI_PATH)!r})",
                        "module = importlib.util.module_from_spec(spec)",
                        "spec.loader.exec_module(module)",
                        "with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):",
                        "    code = module.main(['status', '--socket', '/nonexistent/admin.sock'])",
                        "print(code)",
                        "for name in ('nonebot', 'qdrant_edge', 'qdrant_client', 'fastembed', 'onnxruntime', 'httpx'):",
                        "    print(name, name in sys.modules)",
                    ]
                ),
                encoding="utf-8",
            )
            result = subprocess.run(
                [str(python), str(probe)],
                capture_output=True,
                text=True,
                cwd=tmpdir,
                timeout=120,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(lines[0], "3", result.stdout)
        for line in lines[1:]:
            name, found = line.split()
            self.assertEqual(found, "False", f"CLI 导入了 {name}")


class SocketResolutionTests(unittest.TestCase):
    def test_default_socket_follows_localstore_xdg_layout(self):
        path = cli.default_socket_path({"XDG_DATA_HOME": "/tmp/xdg", "HOME": "/example/user-home"})
        self.assertEqual(
            path,
            Path("/tmp/xdg/nonebot2/nonebot_plugin_harness_acp/memory/long_term/admin.sock"),
        )

    def test_env_override(self):
        env = {"XDG_DATA_HOME": "/tmp/xdg", "AGENT_MEMORY_SOCKET": "/run/nb/admin.sock"}
        self.assertEqual(cli.resolve_socket_path(None, env), Path("/run/nb/admin.sock"))

    def test_explicit_arg_wins(self):
        env = {"AGENT_MEMORY_SOCKET": "/run/nb/admin.sock"}
        self.assertEqual(cli.resolve_socket_path("/tmp/a.sock", env), Path("/tmp/a.sock"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
