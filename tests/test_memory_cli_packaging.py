"""打包与隔离环境验证：wheel 含入口与运行包，CLI/管理接口可独立运行。

本文件做三件事：

1. 用 ``scripts/pack_wheel.py`` 以精确运行时清单构建 wheel；
2. 核对 wheel 内容：含 ``agent-memory`` 入口、``memory/admin.py``、``memory/cli.py``、
   运行包与 ``skill/*.md``，且不含开发测试与缓存；
3. 建一个干净 venv，用 ``pip install --no-index --no-deps`` 装上 wheel，再实际跑：
   ``agent-memory --help``、NB 未运行时的明确错误、入口不加载 NoneBot，
   以及管理接口错误路径（依赖取自验证过的运行时 venv，代码只从 venv 里的 wheel 加载）。

发布暂存区由同一维护脚本构建，测试不写源码树。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.pack_wheel import PACKAGE_DIR_NAME, build_wheel

ROOT = Path(__file__).resolve().parents[1]
# 管理接口依赖（starlette/uvicorn/httpx）在本机没有可离线安装的 wheel；
# 错误路径验证复用当前测试解释器的运行时依赖，代码仍只从 venv 里的 wheel 加载。
RUNTIME_DEPS_PATH = os.pathsep.join(
    sorted({item for item in sys.path if item and item.endswith("site-packages")})
)


class WheelBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.wheel = build_wheel(ROOT, cls.tmp / "dist", python=os.environ.get("RELEASE_BUILD_PYTHON"))
        cls.venv: Path | None = None
        cls.venv_error = ""
        cls._make_venv()

    @classmethod
    def _make_venv(cls) -> None:
        venv = cls.tmp / "venv"
        created = subprocess.run(
            [sys.executable, "-m", "venv", str(venv)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if created.returncode != 0:
            cls.venv_error = created.stderr[-2000:]
            return
        installed = subprocess.run(
            [
                str(venv / "bin" / "pip"),
                "install",
                "--no-index",
                "--no-deps",
                "--force-reinstall",
                str(cls.wheel),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if installed.returncode != 0:
            cls.venv_error = installed.stdout[-2000:] + installed.stderr[-2000:]
            return
        cls.venv = venv

    def _require_venv(self) -> Path:
        if self.venv is None:
            self.skipTest(f"无法离线创建隔离 venv：{self.venv_error}")
        return self.venv

    def _site_packages(self) -> Path:
        venv = self._require_venv()
        matches = sorted(venv.glob("lib/python*/site-packages"))
        self.assertTrue(matches, f"隔离 venv 没有 site-packages：{venv}")
        return matches[0]

    def _run_isolated(
        self,
        argv: list[str],
        *,
        with_runtime_deps: bool = False,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess:
        workdir = cwd or (self.tmp / "cwd")
        workdir.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.tmp / "home"),
            "PYTHONNOUSERSITE": "1",
            "XDG_DATA_HOME": str(self.tmp / "xdg"),
        }
        if with_runtime_deps:
            env["PYTHONPATH"] = RUNTIME_DEPS_PATH
        return subprocess.run(
            argv, cwd=str(workdir), env=env, capture_output=True, text=True, timeout=300
        )

    def _write_probe(self, name: str, lines: list[str]) -> Path:
        probe = self.tmp / name
        probe.write_text("\n".join(lines), encoding="utf-8")
        return probe

    # ---- 内容核对 -----------------------------------------------------
    def test_wheel_contains_entry_point_and_runtime_package(self):
        with zipfile.ZipFile(self.wheel) as archive:
            names = archive.namelist()
            entry_points = [
                name for name in names if name.endswith(".dist-info/entry_points.txt")
            ]
            self.assertEqual(len(entry_points), 1, names)
            text = archive.read(entry_points[0]).decode("utf-8")
        self.assertIn("agent-memory = nonebot_plugin_harness_acp.cli:main", text)
        for required in (
            f"{PACKAGE_DIR_NAME}/cli.py",
            f"{PACKAGE_DIR_NAME}/memory/admin.py",
            f"{PACKAGE_DIR_NAME}/memory/cli.py",
            f"{PACKAGE_DIR_NAME}/memory/recall.py",
            f"{PACKAGE_DIR_NAME}/__init__.py",
        ):
            self.assertIn(required, names)
        self.assertTrue(
            any(
                name.startswith(f"{PACKAGE_DIR_NAME}/skill/") and name.endswith(".md")
                for name in names
            ),
            "package-data skill/*.md 未打进 wheel",
        )

    def test_wheel_excludes_development_tests(self):
        with zipfile.ZipFile(self.wheel) as archive:
            names = archive.namelist()
        offenders = [
            name
            for name in names
            if name.startswith("tests/")
            or name.startswith("turn_tests/")
            or f"/{PACKAGE_DIR_NAME}/memory/tests/" in name
            or name.startswith(f"{PACKAGE_DIR_NAME}/memory/test_")
            or "__pycache__" in name
            or name.endswith(".pyc")
            or "/.venv" in name
        ]
        self.assertEqual(offenders, [], f"wheel 混入开发文件：{offenders[:10]}")

    # ---- 隔离环境实际运行 ---------------------------------------------
    def test_isolated_venv_has_only_the_wheel(self):
        """隔离 venv 里不该有插件栈/模型库，也不该有仓库树。"""
        venv = self._require_venv()
        probe = self._write_probe(
            "probe_env.py",
            [
                "import importlib.util, pathlib, sys",
                "for name in ('httpx', 'nonebot', 'starlette', 'qdrant_client', 'fastembed'):",
                "    print(name, importlib.util.find_spec(name) is not None)",
                f"print('repo', any(pathlib.Path(item or '.').resolve() == pathlib.Path({str(ROOT)!r}) for item in sys.path))",
                "print('venv', sys.prefix)",
            ],
        )
        result = self._run_isolated([str(venv / "bin" / "python"), str(probe)])
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        for name, found in (line.split() for line in lines[:5]):
            self.assertEqual(found, "False", f"隔离 venv 里不应有 {name}")
        self.assertEqual(lines[5], "repo False", result.stdout)
        self.assertEqual(lines[6].split(" ", 1)[1], str(venv))

    def test_isolated_cli_help_and_missing_server(self):
        venv = self._require_venv()
        cli = venv / "bin" / "agent-memory"
        self.assertTrue(cli.is_file(), f"pip 未生成 console script：{cli}")

        help_result = self._run_isolated([str(cli), "--help"])
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for command in ("status", "search", "show", "correct", "retract", "delete", "reindex", "backfill"):
            self.assertIn(command, help_result.stdout)

        missing = self.tmp / "no-such" / "admin.sock"
        status_result = self._run_isolated([str(cli), "status", "--socket", str(missing)])
        self.assertEqual(status_result.returncode, 3, status_result.stderr)
        self.assertIn("未运行", status_result.stderr)
        self.assertNotIn("Traceback", status_result.stderr)

    def test_isolated_entry_does_not_import_nonebot(self):
        venv = self._require_venv()
        probe = self._write_probe(
            "probe_entry.py",
            [
                "import contextlib, io, sys",
                "from nonebot_plugin_harness_acp import cli",
                "with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):",
                "    code = cli.main(['--help'])",

                "print(code)",
                "print('nonebot' in sys.modules)",
                "print(cli.__file__)",
            ],
        )
        result = self._run_isolated([str(venv / "bin" / "python"), str(probe)])
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(lines[0], "0")
        self.assertEqual(lines[1], "False")
        self.assertTrue(
            lines[2].startswith(str(self._site_packages())),
            f"CLI 不是从 venv 的 wheel 加载的：{lines[2]}",
        )

    def test_isolated_admin_error_path(self):
        venv = self._require_venv()
        admin_path = self._site_packages() / PACKAGE_DIR_NAME / "memory" / "admin.py"
        self.assertTrue(admin_path.is_file(), admin_path)
        probe = self._write_probe(
            "probe_admin.py",
            [
                "import asyncio, importlib.util, sys, tempfile",
                "from pathlib import Path",
                "",
                f"path = Path({str(admin_path)!r})",
                "spec = importlib.util.spec_from_file_location('wheel_admin', path)",
                "admin = importlib.util.module_from_spec(spec)",
                "sys.modules['wheel_admin'] = admin",
                "spec.loader.exec_module(admin)",
                "",
                "class Service:",
                "    async def status(self):",
                "        raise admin.MemoryAdminError('unavailable', '长期记忆未启用')",
                "    async def delete(self, fact_id):",
                "        return {'fact_id': fact_id, 'deleted': True}",
                "    async def show(self, fact_id):",
                "        return None",
                "",
                "async def main():",
                "    import httpx",
                "    tmp = tempfile.TemporaryDirectory()",
                "    server = admin.AdminServer(Service(), Path(tmp.name) / 'long_term')",
                "    socket_path = await server.start()",
                "    try:",
                "        transport = httpx.AsyncHTTPTransport(uds=str(socket_path))",
                "        async with httpx.AsyncClient(transport=transport, base_url='http://agent-memory') as client:",
                "            r = await client.post('/v1/facts/f-1/delete', json={})",
                "            print('delete', r.status_code, r.json()['error']['code'])",
                "            r = await client.get('/v1/status')",
                "            print('status', r.status_code, r.json()['error']['code'])",
                "            r = await client.get('/v1/facts/f-x')",
                "            print('show', r.status_code, r.json()['error']['code'])",
                "    finally:",
                "        await server.stop()",
                "        tmp.cleanup()",
                "",
                "print('module', admin.__file__)",
                "asyncio.run(main())",
            ],
        )
        result = self._run_isolated(
            [str(venv / "bin" / "python"), str(probe)], with_runtime_deps=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        module_lines = [line for line in lines if line.startswith("module ")]
        self.assertEqual(len(module_lines), 1, result.stdout)
        rest = [line for line in lines if not line.startswith("module ")]
        self.assertEqual(rest[0], "delete 400 confirmation_required")
        self.assertEqual(rest[1], "status 503 unavailable")
        self.assertEqual(rest[2], "show 404 not_found")
        module_path = module_lines[0].split(" ", 1)[1]
        self.assertTrue(
            module_path.startswith(str(self._site_packages())),
            f"管理接口代码不是从 venv 的 wheel 加载的：{module_path}",
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
