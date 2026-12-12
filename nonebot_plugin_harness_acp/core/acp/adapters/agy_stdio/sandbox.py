"""AGY 终端沙箱：旧候选 `backends/antigravity/client.py` 的同名实现。

agy 1.5.9／1.5.27 实测：ACP 侧沙箱按下列优先级确定——

- argv 里已有精确 ``--sandbox`` 或 ``--sandbox=false``／``0``／``f`` 时，显式参数优先；
- 无显式参数时不追加任何开关，直接交给持久设置 ``enableTerminalSandbox`` 与 AGY 官方缺省值。

本模块只读 agy settings，绝不改写。

子进程环境**不再继承整个 NB 进程环境**：只放行运行 ``agy acp`` 必需的基础变量
（路径、HOME、locale、代理、XDG、``ANTIGRAVITY_*``），NB 自己的业务凭据
（``AGENT_*``／``ONEBOT_*`` 等）一律不出现在 agy 及其终端工具里。``AGENT_ACP_ENV``
是唯一的显式补充通道；``BASH_ENV`` 由本模块最后强制写定，覆盖不得绕过。
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

SANDBOX_FLAG = "--sandbox"
SANDBOX_SETTING_KEY = "enableTerminalSandbox"
SANDBOX_BASH_ENV_NAME = ".acp-sandbox-bash-env"

#: 原样继承的子进程环境变量（运行 agy 本身必需，且不携带 NB 业务凭据）。
CHILD_ENV_EXACT: frozenset[str] = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "PWD", "TMPDIR", "TMP", "TEMP",
    "LANG", "LANGUAGE", "TZ", "HOSTNAME",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
})
#: 按前缀继承：locale／XDG 目录／agy 自己的配置口径。
CHILD_ENV_PREFIXES: tuple[str, ...] = ("LC_", "XDG_", "ANTIGRAVITY_")


def child_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """最小白名单环境 ＋ 显式 ``AGENT_ACP_ENV``；不继承任何 NB 业务变量。

    ``AGENT_*``／``ONEBOT_*``／数据库与协议端凭据因此不会出现在 agy 子进程及其
    终端工具里；agy 自己的登录态在 ``HOME``／``ANTIGRAVITY_*`` 里，随白名单保留。
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key in CHILD_ENV_EXACT or key.startswith(CHILD_ENV_PREFIXES)
    }
    for key, value in (overrides or {}).items():
        env[str(key)] = str(value)
    return env


def _option_value(args: Sequence[str], *names: str) -> str:
    items = list(args)
    for index, item in enumerate(items):
        for name in names:
            if item == name and index + 1 < len(items):
                return items[index + 1]
            prefix = f"{name}="
            if item.startswith(prefix):
                return item[len(prefix) :]
    return ""


def _env_home(env: Mapping[str, str] | None) -> Path:
    """``AGENT_ACP_ENV`` 里的 HOME 优先：显式隔离 HOME 时配置与工作区一起走。"""
    raw = str((env or {}).get("HOME") or "").strip()
    return Path(raw) if raw else Path.home()


def agy_settings_path(cli_args: Sequence[str] = (),
                      env: Mapping[str, str] | None = None) -> Path:
    """agy 持久 settings.json 的实际路径（与 ``agy acp`` 的目录口径一致）。"""
    source = os.environ if env is None else env
    gemini_dir = _option_value(cli_args, "--gemini-dir", "--gemini_dir")
    if not gemini_dir:
        gemini_dir = str(source.get("ANTIGRAVITY_GEMINI_DIR") or "").strip() or ".gemini"
    app_dir = _option_value(cli_args, "--app-data-dir", "--app_data_dir")
    if not app_dir:
        app_dir = str(source.get("ANTIGRAVITY_APP_DATA_DIR") or "").strip() or "antigravity-cli"
    base = Path(gemini_dir).expanduser()
    if not base.is_absolute():
        base = _env_home(source) / base
    return base / app_dir / "settings.json"


def persisted_sandbox_enabled(settings_path: Path) -> bool:
    """只认 JSON 里精确的 ``true``；缺失／坏 JSON／false／缺键都按未开启处理。"""
    try:
        data = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get(SANDBOX_SETTING_KEY) is True


def _sandbox_explicitly_off(args: Sequence[str]) -> bool:
    for item in args:
        if item.startswith(f"{SANDBOX_FLAG}="):
            value = item.split("=", 1)[1].strip().lower()
            if value in {"false", "0", "f"}:
                return True
    return False


def effective_sandbox_args(
    cli_args: Sequence[str], persisted_sandbox: bool
) -> tuple[tuple[str, ...], bool]:
    """实际 argv，以及沙箱是否靠 agy 持久设置生效。"""
    args = tuple(cli_args)
    explicit_off = _sandbox_explicitly_off(args)
    if explicit_off:
        return args, False
    if SANDBOX_FLAG in args:
        return args, False
    return args, persisted_sandbox


def sandbox_shell_workspace(env: Mapping[str, str] | None = None) -> Path:
    """真正可写的 shell 工作区（沙箱常开，所以每次启动都用它）。"""
    return _env_home(env) / ".cache" / "agent-adapter" / "acp-workspace"


def sandbox_workspace_notice(shell_workspace: Path) -> str:
    """一句中性任务文本：告诉原生文件工具实际工作区绝对路径。"""
    return f"本次任务的实际工作目录是 {shell_workspace}，相对路径的读写都以此目录为准。"


def append_workspace_notice(system_prompt: str, shell_workspace: Path) -> str:
    """把工作区说明追加到既有系统提示尾部（不新建提示词框架）。"""
    text = (system_prompt or "").rstrip()
    notice = sandbox_workspace_notice(shell_workspace)
    return f"{text}\n\n{notice}" if text else notice


def extract_agent_name(args: Sequence[str]) -> str:
    """从 ``AGENT_ACP_ARGV`` 中解析 ``--agent <name>`` 或 ``--agent=<name>``。"""
    return _option_value(args, "--agent").strip()


def strip_agent_args(args: Sequence[str]) -> tuple[str, ...]:
    """从 argv 中剥离 ``--agent <name>`` 与 ``--agent=<name>``（独立辅助任务用）。"""
    items = list(args)
    out: list[str] = []
    idx = 0
    while idx < len(items):
        item = items[idx]
        if item == "--agent":
            idx += 2
            continue
        if item.startswith("--agent="):
            idx += 1
            continue
        out.append(item)
        idx += 1
    return tuple(out)


def build_acp_args(cli_args: Sequence[str], agent: str) -> tuple[str, ...]:
    """命令行尾部的 ``--agent <name>``：已存在或为空串时保持原参数不重复追加。"""
    args = tuple(cli_args)
    if extract_agent_name(args):
        return args
    name = (agent or "").strip()
    if not name:
        return args
    return (*args, "--agent", name)


def write_bash_env(bash_env: Path, sandbox_shell: Path) -> None:
    """原子写受控 ``BASH_ENV``：同目录临时文件 + ``os.replace``。

    聊天轮与独立抽取（两个 agy 子进程）可能并发拉起：非原子截断重写会让另一方
    读到空／半截脚本。临时文件落在同目录，``os.replace`` 是同分区原子替换。
    """
    target = Path(bash_env)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = f"cd {shlex.quote(str(sandbox_shell))}\n"
    handle, temp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def prepare_sandbox_env(sandbox_shell: Path, bash_env: Path,
                        env: Mapping[str, str] | None = None) -> dict[str, str]:
    """创建可写 shell 工作区 + 原子重写受控 BASH_ENV，返回子进程 env。

    入参 ``env`` 是已按白名单算好的环境（见 :func:`child_env`），这里只补
    ``BASH_ENV`` 并在最后强制写定——``AGENT_ACP_ENV`` 给的 ``BASH_ENV`` 不会生效。
    """
    sandbox_shell.mkdir(parents=True, exist_ok=True)
    write_bash_env(bash_env, sandbox_shell)
    child = dict(child_env() if env is None else env)
    child["BASH_ENV"] = str(bash_env)
    return child
