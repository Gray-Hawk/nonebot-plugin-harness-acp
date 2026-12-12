"""AGY（Antigravity CLI）独立 NB 适配器：复用旧候选的执行核心。

来源：``agy-v1-revival-20261210/backends/antigravity/client.py`` 的
``AntigravityACPClient``。本文件保留它的进程生命周期、``_meta.antigravity``
systemPrompt 追加、流式 § 单位、并发 prompt／steer、权限、取消、压缩、沙箱、
session 恢复与 ``session/set_model`` 模型选择；为现行 NB 注入改了三个窄接口：

1. 配置不再读旧 ``plugin_config``，全部由构造参数注入；
2. 会话身份改由 NB 的 ``Candidate`` 拥有：``new_session``／``resume_session``
   接收 NB 的 cwd／systemPrompt，适配器只维持「live sid ↔ NB sid」这一层活状态，
   不落第二份会话历史或索引；
3. 权限通知复用现行 ``Candidate`` 的 ``on_permission``（审批表、超时、IM 通知
   都在宿主），适配器只做 AGY 侧的选项翻译与 MCP 自动放行判定。

与现行 ``V1Client`` 的边界：AGY 只讲 ACP v1，但它的 systemPrompt 走
``_meta.antigravity.systemPrompt.append`` 扩展而不是标准 ``session/systemPrompt``
能力字段。适配器因此实现 ``prompt_to_completion``（Candidate 的 v1 终端路径），
并由 :class:`AgyExtension` 显式声明自己多出来的能力；扩展缺席时（其它后端）
基础用例仍由现有 ``V1Client`` 承担。

AGY 1.5.27 的 steer 边界（真实帧证据：``old-agy-steer-trace-2w1dc9ma``）：旧 RPC
可以先 end_turn，旧正文随后继续；且 1.5.27 已不发送 ``user_message_chunk``。
本适配器不用 RPC 终态或 ``usage_update`` 猜新旧轮边界：边界事件缺席时，正文归
当前流式轮（不伪造事件、不伪造 messageId、不自动补投未知 steer）。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Mapping, Sequence

from nonebot import logger

from ....session import session_manager
from ...content import prompt_blocks as _normalize_blocks
from ...contract import PromptNotSubmitted, permission_result, report_update
from ...rpc import ACPDisconnected, ACPError, ACPRequestError, ACPTimeout
from ...session import Session, require_absolute
from . import sandbox

CLIENT_INFO = {"name": "nonebot-acp-client", "version": "0.1.0"}
DEFAULT_ACP_ARGS: tuple[str, ...] = ("acp", "--process-per-session")
# 旧候选已实测：`available_commands_update` 里有 `compact`，`session/prompt` 发
# `/compact` 可执行；直接 RPC `session/compact` 是 -32601。这里只把「对端当次广告
# 了 compact」的 `/compact` 轮标记为控制轮（正文不进 QQ），不新建命令表。
CONTROL_COMMANDS = frozenset(("compact",))
_STOP_REASONS = frozenset(("end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"))
_MAX_FRAME = 32 * 1024 * 1024
_SLASH_HEAD = re.compile(r"/([\w-]+)")

CAP_STEER = "steer"
CAP_MODEL_SELECT = "model_select"
CAP_NATIVE_COMPACT = "native_compact"
CAP_SYSTEM_PROMPT_APPEND = "system_prompt_append"

# 上下文自动压缩的 usage_update 骤降判定阈值（仅作用于有效正整数 used，忽略初始化 0 帧）：
# 正常工具输出／媒体淘汰回落幅度很小，真实压缩会出现超过一半且数万 token 级断崖下降。
_AUTO_COMPACT_MIN_PEAK = 30_000
_AUTO_COMPACT_MIN_DROP = 20_000
_AUTO_COMPACT_DROP_RATIO = 0.5
# `session/new` 与 `session/resume` 响应后，对端 `available_commands_update` 通常晚 10ms 左右到达；
# 短暂等待可消除首次读命令表的异步竞态，超期即放行不阻塞。
_COMMANDS_WAIT_TIMEOUT = 0.3
# 透明 headless `/compact` 透传参数白名单：只保留对 `agy -r ... -p` 有意义的配置项，
# 过滤 `acp` 子命令及 `--process-per-session` 等 ACP 专属参数。
_HEADLESS_VALUE_FLAGS = frozenset({
    "--gemini-dir", "--gemini_dir", "--app-data-dir", "--app_data_dir",
    "--cloud_code_endpoint", "--add-dir",
})
_HEADLESS_BOOL_FLAGS = frozenset({
    "--dangerously-skip-permissions", "--sandbox",
    "--disable-telemetry", "--disable_telemetry",
})


def system_prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ModelSelectionUnsupported(ACPError):
    """对端没有广告 ``models.availableModels``：无法证明模型名可用，fail-closed。"""

    code = "extract_model_selection_unsupported"


class ModelUnavailable(ACPError):
    """对端广告了模型清单，但里面没有配置的模型。"""

    code = "extract_model_unavailable"


@dataclass
class AgySession(Session):
    """ACP 会话活状态；models 是 AGY ``session/new`` 真实广告的模型清单。"""

    models: list[dict] = field(default_factory=list)
    usage: dict | None = None
    peak_used: int = 0
    auto_compacted: bool = False

    def apply_setup(self, result: dict) -> None:
        # 对端可能**先**发 ``available_commands_update``、**后**才返回 setup 结果
        # （真机与夹具都会把响应与通知放在同一批读缓冲里）。基类实现会无条件把
        # ``availableCommands`` 写成 ``[]``，把刚收到的通知清掉；这里改成「结果里
        # 真的带了该字段才覆盖」，逐字段与基类同一语义。
        if isinstance(result, dict):
            if "configOptions" in result:
                self.config_options = result.get("configOptions") or []
            if "availableCommands" in result:
                self.available_commands = result.get("availableCommands") or []
        models = result.get("models") if isinstance(result, dict) else None
        available = models.get("availableModels") if isinstance(models, dict) else None
        if isinstance(available, list):
            self.models = [item for item in available if isinstance(item, dict)]


@dataclass
class AgyTurn:
    """一次 ``session/prompt`` 的接管状态（旧实现的最小形态，不是第二套交付）。"""

    sid: str
    live: str
    seq: int
    text: list[str] = field(default_factory=list)
    request_id: int | None = None
    future: asyncio.Future | None = None
    superseded: bool = False
    cancelled: bool = False
    # 本轮的 session/prompt 是否已经写出（取消后据此判断是否需要标不确定）。
    prompt_sent: bool = False
    # 本地 /stop 已发 session/cancel：迟到的 end_turn 必须按取消处理。
    cancelling: bool = False
    collect_text: bool = True
    control: bool = False
    stop_reason: str = ""
    # 旧 1.5.9 语义的 ``user_message_chunk`` 边界是否真的观察到；1.5.27 起缺席。
    boundary_seen: bool = False
    # 上一段正文之后经历了步骤切换（tool_call／agent_thought_chunk／steer）：
    # 下一段新正文若与上一段尾部之间缺换行，自动补 \n 避免把行首 § 粘坏。
    needs_text_break: bool = False


@dataclass(frozen=True)
class AgyExtension:
    """适配器多出来的能力；宿主必须按 ``capabilities`` 调用。"""

    capabilities: frozenset[str]
    limitations: dict[str, str]
    owner: "AgyStdioClient" = field(repr=False, compare=False)

    async def steer(self, sid: str, content) -> bool:
        return await self.owner.steer(sid, content)

    async def set_model(self, sid: str, model_id: str) -> list[dict]:
        return await self.owner.set_model(sid, model_id)

    def models(self, sid: str) -> list[dict]:
        return self.owner.advertised_models(sid)


def _consume_future(future: "asyncio.Future") -> None:
    """取走一个已无人消费的 Future 异常，避免 GC 时打「never retrieved」告警。"""
    if future.cancelled():
        return
    try:
        future.exception()
    except (asyncio.CancelledError, Exception):  # noqa: BLE001 - 只为消费，不再抛
        pass


def _allow_once_option(options: list) -> str | None:
    for option in options:
        if not isinstance(option, dict):
            continue
        option_id = option.get("optionId")
        if str(option.get("kind") or "") == "allow_once" and isinstance(option_id, str) and option_id:
            return option_id
    return None


def _reject_option(options: list) -> str | None:
    """优先 reject_once；没有时取任一 reject_*；再没有则整体取消。"""
    for option in options:
        if isinstance(option, dict) and str(option.get("kind") or "") == "reject_once":
            option_id = option.get("optionId")
            if isinstance(option_id, str):
                return option_id
    for option in options:
        if isinstance(option, dict) and str(option.get("kind") or "").startswith("reject"):
            option_id = option.get("optionId")
            if isinstance(option_id, str):
                return option_id
    return None


class AgyStdioClient:
    """一个懒启动的 ``agy acp --process-per-session`` 子进程 + NB 会话门面。"""

    supports_sessions = True
    # 该后端确实把「NB session_key → 上游 session id」的绑定持久化，并支持跨进程恢复。
    # Candidate 只对声明了这一点的传输读写持久映射，标准 v1／v2 行为不变。
    persists_acp_session = True
    # AGY 1.5.27 真机：MCP 工具调用在 tool_call/tool_call_update 里带 rawOutput 回执，
    # 因此宿主可以对本传输启用既有 submit_control 回执链（不新增私有协议）。
    supports_tool_receipts = True

    def __init__(
        self,
        *,
        cli_path: str = "agy",
        cli_args: Sequence[str] | None = None,
        model: str = "",
        agent: str = "",
        workspace: str | Path,
        prompt_timeout: float = 300.0,
        rpc_timeout: float = 60.0,
        sandbox_shell_dir: str | Path | None = None,
        agy_settings_file: str | Path | None = None,
        mcp_server: dict | None = None,
        mcp_tools: Sequence[str] | None = None,
        env_overrides: Mapping[str, str] | None = None,
        uncertain: set[str] | None = None,
        on_attachment_retired: Callable[[str], None] | None = None,
        on_update=None,
        on_permission=None,
        commands_wait_timeout: float = _COMMANDS_WAIT_TIMEOUT,
        headless_compact_argv_prefix: Sequence[str] | None = None,
    ) -> None:
        self._cli_path = cli_path or "agy"
        self._cli_args = tuple(DEFAULT_ACP_ARGS if cli_args is None else cli_args)
        self._model = (model or "").strip()
        # 交互 /agents 的选择不跨进程生效；优先取显式入参，否则直接从 AGENT_ACP_ARGV 的 --agent 解析。
        self._agent = (agent or "").strip() or sandbox.extract_agent_name(self._cli_args)
        self._workspace = Path(workspace)
        self._env_overrides = dict(env_overrides or {})
        # 子进程环境＝最小白名单＋AGENT_ACP_ENV；agy 的 settings／沙箱工作区据此定位
        # （显式隔离 HOME 时配置与工作区一起走，绝不读 NB 进程的 Path.home()）。
        self._child_env = sandbox.child_env(self._env_overrides)
        self._agy_settings_file = (
            Path(agy_settings_file)
            if agy_settings_file is not None
            else sandbox.agy_settings_path(self._cli_args, self._child_env)
        )
        self._persisted_sandbox = sandbox.persisted_sandbox_enabled(self._agy_settings_file)
        self._effective_cli_args, self._sandbox_reused = sandbox.effective_sandbox_args(
            self._cli_args, self._persisted_sandbox
        )
        self._sandbox_shell = (
            Path(sandbox_shell_dir)
            if sandbox_shell_dir is not None
            else sandbox.sandbox_shell_workspace(self._child_env)
        )
        self._bash_env = self._workspace / sandbox.SANDBOX_BASH_ENV_NAME
        self._prompt_timeout = float(prompt_timeout)
        self._rpc_timeout = float(rpc_timeout)
        self._commands_wait_timeout = max(0.0, float(commands_wait_timeout))
        self._headless_compact_argv_prefix = (
            tuple(str(item) for item in headless_compact_argv_prefix)
            if headless_compact_argv_prefix is not None
            else None
        )
        self._mcp_server = dict(mcp_server) if mcp_server is not None else None
        # 本 NB MCP server 已经登记的工具名：MCP 自动放行只认这个集合（不按裸前缀）。
        self._mcp_tools = frozenset(str(name) for name in (mcp_tools or ()) if str(name))
        self._on_update = on_update
        self._on_permission = on_permission
        # 连接销毁／断线时的吊销回调（Candidate 注入）；不是第二套状态。
        self.on_attachment_retired = on_attachment_retired

        self._proc: asyncio.subprocess.Process | None = None
        self._binary_stat: tuple[int, int] | None = None
        self._preserve_mcp_sid: str | None = None
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._pending: dict[int, asyncio.Future] = {}
        # request_id → 同步结果钩子（session/new 的登记点，与 V1Client 的 on_result 同机制）。
        self._result_hooks: dict[int, Callable[[dict], None]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self.sessions: dict[str, AgySession] = {}
        # NB sid → 当前 live AGY sessionId。只在 resume 撞到 -32602、prompt 尚未
        # 提交前重建会话时出现别名；不是第二份会话历史。
        self._live: dict[str, str] = {}
        self._sid_of_live: dict[str, str] = {}
        self._hashes: dict[str, str] = {}
        self._system_prompts: dict[str, str] = {}
        self._models: dict[str, str] = {}
        self._cwds: dict[str, str] = {}
        self._commands_events: dict[str, asyncio.Event] = {}
        self._retired: dict[str, asyncio.Event] = {}
        # 发送后结果未知（超时／断线／无法解析的终态）：不重放、不切换实现，
        # 与 V1Client 的 uncertain 同语义，只有 /clear 才能重新开始。
        # 集合由 connection_factory 提供：子进程崩溃后重建客户端时仍保留。
        self._uncertain: set[str] = set() if uncertain is None else uncertain
        self._mcp_tokens: dict[str, str] = {}
        # 最近一次 prompt 轮是否被识别为控制命令轮（宿主据此推进压缩下界）。
        self._control_turns: dict[str, bool] = {}
        self.agent_capabilities: dict = {}
        self.agent_info: dict | None = None
        self._turns: dict[str, list[AgyTurn]] = {}
        self._latest_turn: dict[str, AgyTurn] = {}
        self._streaming_turn: dict[str, AgyTurn] = {}
        self._finishing: set[str] = set()
        self._turn_seq = 0
        self._permission_tasks: set[asyncio.Task] = set()
        self._disconnected = asyncio.Event()
        self._closed = False
        self._closing = False
        self.extension = AgyExtension(self._declared_capabilities(), self._declared_limitations(), self)

    # --- 能力声明 ---------------------------------------------------------

    def _agy_meta(self) -> dict:
        meta = self.agent_capabilities.get("_meta")
        agy = meta.get("antigravity") if isinstance(meta, dict) else None
        return agy if isinstance(agy, dict) else {}

    def _advertises_system_prompt_append(self) -> bool:
        prompt = self._agy_meta().get("systemPrompt")
        return isinstance(prompt, dict) and prompt.get("append") is True

    def _declared_capabilities(self) -> frozenset[str]:
        caps = {CAP_STEER, CAP_NATIVE_COMPACT, CAP_MODEL_SELECT}
        if self._advertises_system_prompt_append():
            caps.add(CAP_SYSTEM_PROMPT_APPEND)
        return frozenset(caps)

    @staticmethod
    def _declared_limitations() -> dict[str, str]:
        return {
            "steer_boundary": (
                "AGY 1.5.27 不再发送 user_message_chunk：旧 RPC 可先 end_turn、旧正文随后继续。"
                "适配器不以 RPC 终态或 usage_update 猜新旧轮边界；边界缺席时正文归当前流式轮，"
                "不回放、不补投未知 steer。"
            ),
            "mcp_tool_permission": (
                "MCP 工具自动放行只认真实帧里的 `call_mcp_tool` + `rawInput.ServerName` 等于本 "
                "NB MCP server 名、且 `rawInput.ToolName` 在已知工具白名单内，并要求本会话有活"
                "凭据；不按裸前缀放行第三方 MCP 工具。"
            ),
            "compaction_floor": (
                "AGY 不发送 ACP compaction_update；手动／闲置控制命令轮以 end_turn 收尾，"
                "或普通轮次中 usage_update 出现大幅断崖回落时，宿主推进压缩下界并触发记忆收集。"
            ),
        }

    # --- 能力属性（HarnessClient） ---------------------------------------

    @property
    def supports_resume(self) -> bool:
        caps = self.agent_capabilities
        session_caps = caps.get("sessionCapabilities") or {}
        return isinstance(session_caps.get("resume"), dict) or caps.get("loadSession") is True

    @property
    def supports_close(self) -> bool:
        session_caps = self.agent_capabilities.get("sessionCapabilities") or {}
        return isinstance(session_caps.get("close"), dict)

    @property
    def supports_system_prompt(self) -> bool:
        session_caps = self.agent_capabilities.get("sessionCapabilities") or {}
        return isinstance(session_caps.get("systemPrompt"), dict) or self._advertises_system_prompt_append()

    @property
    def supports_images(self) -> bool:
        return self.agent_capabilities.get("promptCapabilities", {}).get("image") is True

    @property
    def has_native_turn_clock(self) -> bool:
        """对端每轮自带隐藏本地时间元数据，不需要宿主往用户正文拼接时钟与系统上下文包装。"""
        return True

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    async def wait_disconnected(self) -> None:
        await self._disconnected.wait()

    # --- 进程与握手 -------------------------------------------------------

    def _prepare_sandbox_env(self) -> dict[str, str]:
        try:
            env = sandbox.prepare_sandbox_env(self._sandbox_shell, self._bash_env, self._child_env)
        except OSError as exc:
            raise ACPDisconnected(f"ACP 沙箱工作区准备失败: {exc}") from exc
        return env

    @staticmethod
    def _resolve_binary_stat(cli_path: str) -> tuple[int, int] | None:
        """读取 CLI 可执行文件当前磁盘 (st_dev, st_ino)，用于识别后台原地热更新。"""
        raw = str(cli_path or "").strip()
        if not raw:
            return None
        resolved = raw if ("/" in raw or "\\" in raw) else shutil.which(raw)
        if not resolved:
            return None
        try:
            st = os.stat(resolved)
        except OSError:
            return None
        return (int(st.st_dev), int(st.st_ino))

    def _is_proc_binary_stale(self) -> bool:
        """检测常驻子进程是否仍挂在已删除的旧二进制上（Linux /proc/exe 或磁盘 inode 变化）。"""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return False
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            try:
                exe = os.readlink(f"/proc/{pid}/exe")
                if exe.endswith(" (deleted)"):
                    return True
            except OSError:
                pass
        if self._binary_stat is not None:
            current = self._resolve_binary_stat(self._cli_path)
            if current is not None and current != self._binary_stat:
                return True
        return False

    @staticmethod
    def _is_stale_worker_spawn_error(exc: ACPRequestError) -> bool:
        """命中 AGY 常驻进程因旧二进制被热更新删除而无法拉起 worker 的特征错误。"""
        if exc.code != -32603:
            return False
        msg = str(exc).lower()
        return "starting worker" in msg and "fork/exec" in msg and "no such file or directory" in msg

    def _has_other_running_work(self, *, exclude_sid: str | None = None) -> bool:
        """是否有其他会话正在执行轮次；有在跑轮次时禁止强杀常驻主进程。"""
        for sid, turns in self._turns.items():
            if sid != exclude_sid and turns:
                return True
        for sid, session in self.sessions.items():
            if sid != exclude_sid and session.state == "running":
                return True
        return False

    async def _restart_stale_process(
        self,
        *,
        stale_proc: asyncio.subprocess.Process | None,
        keep_sid: str | None = None,
        reason: str,
    ) -> bool:
        """仅在无其他活跃在跑轮次时重启悬空主进程；若已被并发协程替换则直接复用。"""
        async with self._start_lock:
            if self._closed:
                return False
            # 并发握手可能已把同一个悬空进程换新：直接复用新进程，不重复重启。
            if stale_proc is not None and self._proc is not None and self._proc is not stale_proc and self._proc.returncode is None:
                return True
            if self._has_other_running_work(exclude_sid=keep_sid):
                logger.warning(
                    f"[ACP agy] 检测到二进制悬空（{reason}），但存在其他在跑轮次，暂不重启常驻进程"
                )
                return False
            logger.warning(
                f"[ACP agy] 检测到二进制已更新/悬空（{reason}），当前无其他在跑轮次，自动重启常驻 agy acp 进程"
            )
            await self._terminate_process(keep_sid=keep_sid)
            for sid, session in self.sessions.items():
                if sid != keep_sid:
                    session.state = "unknown"
            await self._start_locked()
            return True

    async def _start_locked(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._workspace.mkdir(parents=True, exist_ok=True)
        argv = [self._cli_path, *sandbox.build_acp_args(self._effective_cli_args, self._agent)]
        env = self._prepare_sandbox_env()
        binary_stat = self._resolve_binary_stat(self._cli_path)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self._workspace),
                env=env,
                limit=_MAX_FRAME,
            )
        except (OSError, ValueError) as exc:
            self._proc = None
            self._binary_stat = None
            raise ACPDisconnected(f"无法启动 {self._cli_path}: {exc}") from exc
        self._binary_stat = binary_stat
        self._closed = False
        self._closing = False
        self._disconnected = asyncio.Event()
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())
        logger.info(f"[ACP agy] ACP 进程已启动 pid={self._proc.pid} workspace={self._workspace}")
        try:
            hello = await self._rpc(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": dict(CLIENT_INFO),
                },
                ensure=False,
            )
        except BaseException:
            await self._terminate_process()
            raise
        self.agent_capabilities = hello.get("agentCapabilities", {}) if isinstance(hello, dict) else {}
        self.agent_info = hello.get("agentInfo") if isinstance(hello, dict) else None
        self.extension = AgyExtension(self._declared_capabilities(), self._declared_limitations(), self)

    async def _ensure_started(self) -> None:
        async with self._start_lock:
            await self._start_locked()

    async def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    return
                # 只排空管道防阻塞；stderr 可能含工具/会话细节，不写日志也不留内存。
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    message = json.loads(line)
                except ValueError:
                    logger.debug("[ACP agy] 忽略非 JSON stdout 行")
                    continue
                if not isinstance(message, dict):
                    continue
                await self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("[ACP agy] ACP stdout 读取异常", exc_info=True)
        finally:
            code = proc.returncode
            self._fail_pending(ACPDisconnected(f"agy acp 进程已退出 (code={code})"))
            if self._proc is proc:
                self._proc = None
            self._disconnected.set()
            for session in self.sessions.values():
                session.state = "unknown"
            # 断线即吊销：死连接上的 NB MCP 凭据不允许继续有效（热更新自愈保活项除外）。
            for sid in tuple(self.sessions):
                if sid != self._preserve_mcp_sid:
                    self._retire_attachment(sid)
            if self._closing:
                logger.debug(f"[ACP agy] ACP 进程已关闭 code={code}")
            else:
                logger.warning(f"[ACP agy] ACP 进程结束 code={code}")

    async def _dispatch(self, message: dict) -> None:
        if "method" in message:
            request_id = message.get("id")
            if request_id is not None:
                await self._answer_agent_request(message)
                return
            self._on_notification(message)
            return
        request_id = message.get("id")
        future = self._pending.pop(request_id, None) if type(request_id) is int else None
        hook = self._result_hooks.pop(request_id, None) if type(request_id) is int else None
        if future is None or future.done():
            return
        error = message.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            future.set_exception(ACPRequestError(
                code if isinstance(code, int) else -32603,
                str(error.get("message") or "ACP 调用失败"),
                error.get("data"),
            ))
            return
        result = message.get("result")
        if isinstance(result, dict):
            # 同步登记点：紧随其后的 available_commands_update 等通知必须在
            # future 唤醒协程之前就能看到这个会话（与 V1Client 的 on_result 同机制）。
            if hook is not None:
                try:
                    hook(result)
                except Exception as exc:  # noqa: BLE001 - 同步钩子失败即本次调用失败
                    logger.warning("[ACP agy] ACP 同步登记失败", exc_info=True)
                    future.set_exception(exc if isinstance(exc, ACPError) else ACPError(str(exc)))
                    return
            turn = self._turn_for_request(request_id)
            if turn is not None and isinstance(result.get("stopReason"), str):
                turn.stop_reason = result["stopReason"]
        future.set_result(result)
        if isinstance(result, dict) and str(result.get("stopReason") or "") == "cancelled":
            turn = self._turn_for_request(request_id)
            if turn is not None:
                self._mark_cancelled(turn)

    def _turn_for_request(self, request_id: Any) -> "AgyTurn | None":
        for turns in self._turns.values():
            for turn in turns:
                if turn.request_id == request_id:
                    return turn
        return None

    async def _answer_agent_request(self, message: dict) -> None:
        method = message.get("method")
        request_id = message.get("id")
        if method == "session/request_permission":
            params = message.get("params") or {}
            options = [item for item in (params.get("options") or []) if isinstance(item, dict)]
            tool_call = params.get("toolCall")
            sid = self._sid_of_live.get(params.get("sessionId"))
            if isinstance(tool_call, dict) and self._auto_allowed_mcp(tool_call, sid):
                # 只有「本 NB MCP server 的精确来源 + 已知工具名」才自动放行；
                # 没有 allow_once 就退回 cancelled（安全拒绝，不放行）。
                await self._reply_permission(request_id, options, allow=True)
                return
            task = asyncio.create_task(self._ask_permission(request_id, sid, params, options))
            self._permission_tasks.add(task)
            task.add_done_callback(self._permission_tasks.discard)
            return
        # 未知 agent 请求按方法不存在拒绝，防挂起。
        await self._send({"jsonrpc": "2.0", "id": request_id,
                          "error": {"code": -32601, "message": f"unsupported client method: {method}"}})

    async def _reply_permission(self, request_id: Any, options: list, *, allow: bool) -> bool:
        option_id = _allow_once_option(options) if allow else _reject_option(options)
        outcome = ({"outcome": "selected", "optionId": option_id} if option_id
                   else {"outcome": "cancelled"})
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "result": {"outcome": outcome}})
        except ACPError:
            logger.warning("[ACP agy] 权限应答写入失败（请求保持挂起）")
            return False
        return True

    async def _ask_permission(self, request_id: Any, sid: str | None, params: dict, options: list) -> None:
        """把 AGY 权限请求交给宿主审批通道；没有可交互轮就安全拒绝。"""
        live = self._live.get(sid) if sid is not None else None
        turn = (self._streaming_turn.get(live) if live else None) or (self._latest_turn.get(sid) if sid else None)
        session = self.sessions.get(sid) if sid is not None else None
        if session is None or turn is None or turn.control or turn.cancelled:
            await self._reply_permission(request_id, options, allow=False)
            return
        tool = params.get("toolCall")
        preview = session.patch_tool_preview(tool) if isinstance(tool, dict) else {}
        normalized = {"options": options, "title": preview.get("title") or "Tool permission",
                      "subject": {"type": "tool_call", "toolCall": preview}}
        try:
            outcome = await permission_result(self._on_permission, sid, normalized)
        except Exception:
            logger.warning("[ACP agy] 审批通道异常，按 cancelled 收尾", exc_info=True)
            outcome = {"outcome": {"outcome": "cancelled"}}
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "result": outcome})
        except ACPError:
            logger.warning("[ACP agy] 权限应答写入失败（请求保持挂起）")

    # --- 通知 -------------------------------------------------------------

    def _mark_text_break(self, live_sid: str) -> None:
        turn = self._streaming_turn.get(live_sid)
        if turn is not None and turn.collect_text and turn.text:
            turn.needs_text_break = True

    def _append_turn_text(
        self, sid: str, turn: AgyTurn, update: dict, content: dict, text: str
    ) -> None:
        if not text:
            return
        if turn.needs_text_break:
            turn.needs_text_break = False
            if turn.text and not turn.text[-1].endswith("\n") and not text.startswith("\n"):
                turn.text.append("\n")
                update = {**update, "content": {**content, "text": "\n" + text}}
        turn.text.append(text)
        report_update(self._on_update, sid, update)

    def _on_notification(self, message: dict) -> None:
        if message.get("method") != "session/update":
            return
        params = message.get("params") or {}
        live_sid = params.get("sessionId")
        update = params.get("update") or {}
        if not isinstance(live_sid, str) or not isinstance(update, dict):
            return
        sid = self._sid_of_live.get(live_sid)
        if sid is None:
            # session/new 的通知可能先于适配器登记 live→sid 映射到达（同一管道顺序：
            # 响应先派发，通知紧随）。new_session 的 sid 就是 live id，按同一值兜底；
            # 别名会话在 resume 时已登记，不走这里。
            sid = live_sid if live_sid in self.sessions else next(
                (key for key, live in self._live.items() if live == live_sid), None)
        session = self.sessions.get(sid) if sid is not None else None
        if session is None:
            return
        kind = update.get("sessionUpdate")
        if kind == "user_message_chunk":
            # 旧 1.5.9 实测语义：steer 的轮次边界。1.5.27 不再发送；缺席时不动
            # 正文归属（不猜）。控制命令轮不接管正文流。
            if sid is not None and sid in self._latest_turn:
                current = self._streaming_turn.get(live_sid)
                target = self._boundary_turn(sid, live_sid)
                if target is not None and not target.collect_text:
                    return
                if target is not None and target is not current:
                    self._streaming_turn[live_sid] = target
                    target.boundary_seen = True
                    report_update(self._on_update, sid, update)
            return
        if kind == "agent_message_chunk":
            content = update.get("content")
            if not isinstance(content, dict) or content.get("type") != "text":
                return
            text = content.get("text")
            if not isinstance(text, str):
                return
            turn = self._streaming_turn.get(live_sid)
            if turn is None or not turn.collect_text:
                return
            self._append_turn_text(sid, turn, update, content, text)
            return
        if kind == "agent_message":
            content = update.get("content")
            if isinstance(content, dict) and content.get("type") == "text" and isinstance(content.get("text"), str):
                turn = self._streaming_turn.get(live_sid)
                if turn is not None and turn.collect_text:
                    self._append_turn_text(sid, turn, update, content, content["text"])
            return
        if kind in ("available_commands_update", "config_option_update", "state_update"):
            session.apply_update(update)
            if kind == "available_commands_update":
                self._commands_events.setdefault(sid, asyncio.Event()).set()
        elif kind == "usage_update":
            session.usage = update
            self._observe_usage(sid, live_sid, session, update)
        elif kind == "tool_call" or kind == "tool_call_update":
            session.patch_tool_preview(update)
            self._mark_text_break(live_sid)
        elif kind == "agent_thought_chunk":
            self._mark_text_break(live_sid)
        # 其余（thought/plan/usage/session_info）只刷新活动，不进入正文。
        if kind != "agent_thought_chunk":
            report_update(self._on_update, sid, update)

    def _boundary_turn(self, sid: str, live_sid: str) -> "AgyTurn | None":
        """本次 ``user_message_chunk`` 归属哪一轮：按已提交 prompt 的轮序取最早待接管轮。"""
        turns = self._turns.get(sid) or []
        current = self._streaming_turn.get(live_sid)
        start = 0
        if current is not None:
            try:
                start = turns.index(current) + 1
            except ValueError:
                start = 0
        for turn in turns[start:]:
            if turn.live == live_sid:
                return turn
        return self._latest_turn.get(sid)

    def _new_turn(
        self,
        *,
        sid: str,
        live: str,
        stream_here: bool,
        collect_text: bool = True,
        control: bool = False,
    ) -> AgyTurn:
        self._turn_seq += 1
        turn = AgyTurn(
            sid=sid,
            live=live,
            seq=self._turn_seq,
            collect_text=collect_text,
            control=control,
        )
        self._turns.setdefault(sid, []).append(turn)
        self._latest_turn[sid] = turn
        self._sid_of_live[live] = sid
        if stream_here:
            self._streaming_turn[live] = turn
        return turn

    def _finalize_turns(self, sid: str) -> str:
        """收尾本会话的全部轮，返回完整正文（不做适配器私有 § 切分）。"""
        turns = self._turns.pop(sid, [])
        self._latest_turn.pop(sid, None)
        for live, turn in list(self._streaming_turn.items()):
            if turn.sid == sid:
                self._streaming_turn.pop(live, None)
        for turn in turns:
            if turn.future is not None:
                if turn.request_id is not None:
                    self._pending.pop(turn.request_id, None)
                if not turn.future.done():
                    turn.future.cancel()
        parts: list[str] = []
        for turn in turns:
            chunk = "".join(turn.text)
            if not chunk:
                continue
            if parts and not parts[-1].endswith("\n") and not chunk.startswith("\n"):
                parts.append("\n")
            parts.append(chunk)
        return "".join(parts)

    # --- prompt 提交与等待 ------------------------------------------------

    async def _submit_prompt(self, turn: AgyTurn, user_text) -> None:
        self._next_id += 1
        request_id = self._next_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        turn.request_id = request_id
        turn.future = future
        self._pending[request_id] = future
        turn.prompt_sent = True
        await self._send({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "session/prompt",
            "params": {"sessionId": turn.live, "prompt": _agy_prompt_blocks(user_text)},
        })

    async def _await_turn(self, turn: AgyTurn) -> None:
        future = turn.future
        if future is None:
            raise ACPError("ACP prompt 未提交")
        retired = self._retired.setdefault(turn.sid, asyncio.Event())
        waiter = asyncio.ensure_future(asyncio.shield(future))
        retirer = asyncio.ensure_future(retired.wait())
        try:
            done, _ = await asyncio.wait(
                {waiter, retirer}, timeout=self._prompt_timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if retired.is_set():
                raise ACPRequestError(-32800, "ACP attachment retired")
            if waiter not in done:
                try:
                    await self._send({"jsonrpc": "2.0", "method": "session/cancel",
                                      "params": {"sessionId": turn.live}})
                except ACPError:
                    pass
                raise ACPTimeout("ACP session/prompt 超时")
            waiter.result()
        except asyncio.CancelledError:
            # steer 提交失败回退时该轮已被撤销：交给 prompt 循环重新看 newest 轮。
            if turn.cancelled:
                return
            if self._latest_turn.get(turn.sid) is not turn or turn.future is not future:
                return
            raise
        finally:
            for task in (waiter, retirer):
                if not task.done():
                    task.cancel()
            await asyncio.gather(waiter, retirer, return_exceptions=True)

    def _mark_cancelled(self, turn: AgyTurn) -> None:
        for item in self._turns.get(turn.sid) or []:
            item.cancelled = True
            if item.future is not None and not item.future.done():
                item.future.cancel()

    def _fail_pending(self, exc: Exception) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(exc)
                # 已经没人等的一轮（被 steer 取代、被 /clear 遗忘）也要把异常取走，
                # 否则 GC 时会打出「Future exception was never retrieved」。
                future.add_done_callback(_consume_future)
        self._pending.clear()
        self._result_hooks.clear()

    async def _send(self, payload: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise ACPDisconnected("agy acp 进程不可用")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise ACPDisconnected("agy acp stdin 已关闭") from exc

    async def _rpc(self, method: str, params: dict, *, timeout: float | None = None,
                   ensure: bool = True, on_result: Callable[[dict], None] | None = None) -> Any:
        if ensure and (self._proc is None or self._proc.returncode is not None):
            await self._ensure_started()
        self._next_id += 1
        request_id = self._next_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[request_id] = future
        if on_result is not None:
            self._result_hooks[request_id] = on_result
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            return await asyncio.wait_for(future, timeout=self._rpc_timeout if timeout is None else timeout)
        except TimeoutError:
            self._pending.pop(request_id, None)
            self._result_hooks.pop(request_id, None)
            raise ACPTimeout(f"ACP {method} 超时") from None
        except BaseException:
            self._pending.pop(request_id, None)
            self._result_hooks.pop(request_id, None)
            raise

    # --- 会话生命周期（HarnessClient） -----------------------------------

    def _mcp_servers(self, mcp_bearer: str | None) -> list[dict]:
        if mcp_bearer is None or self._mcp_server is None:
            return []
        return [{**self._mcp_server, "headers": [
            {"name": "Authorization", "value": f"Bearer {mcp_bearer}"},
        ]}]

    def _live_mcp_token(self, sid: str) -> str | None:
        token = self._mcp_tokens.get(sid)
        if token is None:
            return None
        credential = session_manager.resolve_acp_mcp(token)
        if credential is None:
            return None
        if credential.session_id not in (None, sid, self._live.get(sid)):
            return None
        return token

    @staticmethod
    def _mcp_call_origin(tool_call: dict) -> tuple[str, str] | None:
        """真实 AGY 1.5.27 帧：MCP 调用是 ``call_mcp_tool`` + ``rawInput`` 三元组。

        ``rawInput = {"ServerName": ..., "ToolName": ..., "Arguments": {...}}``；
        来源由对端给出，因此可以精确判定「是不是本 NB MCP server 的工具」。
        """
        raw = tool_call.get("rawInput")
        if not isinstance(raw, dict):
            return None
        server, tool = raw.get("ServerName"), raw.get("ToolName")
        if not isinstance(server, str) or not isinstance(tool, str):
            return None
        return server, tool

    def _auto_allowed_mcp(self, tool_call: dict, sid: str | None) -> bool:
        """MCP 自动放行判定：本 server 精确来源 + 已知工具名 + 本会话活凭据。

        只按裸 ``mcp_`` 前缀放行会让第三方 MCP（filesystem／github／postgres…）
        借 NB 会话的活凭据绕过人工审批；这里逐项要求入口名、来源与工具名都对得上。
        """
        if self._mcp_server is None or sid is None or not self._mcp_tools:
            return False
        if str(tool_call.get("name") or "") != "call_mcp_tool":
            return False
        if self._live_mcp_token(sid) is None:
            return False
        origin = self._mcp_call_origin(tool_call)
        if origin is None:
            return False
        server, tool = origin
        expected = str(self._mcp_server.get("name") or "")
        if not expected or server != expected:
            return False
        return tool in self._mcp_tools

    def live_session_id(self, sid: str) -> str:
        """NB 侧 sid → 当前 live 上游 id（``-32602`` 重建后两者不同）。"""
        return self._live.get(sid, sid)

    def system_prompt_digest(self, sid: str) -> str:
        """本会话实际应用过的系统提示哈希（供持久化记录与审计）。"""
        return self._hashes.get(sid, "")

    def remember_system_digest(self, sid: str, digest: str) -> None:
        """跨重启恢复时把持久化的哈希装回来，保持摘要表与持久化状态一致。"""
        if digest:
            self._hashes[sid] = str(digest)

    def _observe_usage(self, sid: str, live_sid: str, session: AgySession, update: dict) -> None:
        """从 usage_update 的断崖回落感知对端内部自动压缩；忽略初始化 0 帧与微小回落。"""
        used = update.get("used")
        if not isinstance(used, int) or isinstance(used, bool) or used <= 0:
            return
        peak = session.peak_used
        if (
            peak >= _AUTO_COMPACT_MIN_PEAK
            and used <= peak * _AUTO_COMPACT_DROP_RATIO
            and (peak - used) >= _AUTO_COMPACT_MIN_DROP
        ):
            session.peak_used = used
            turn = self._streaming_turn.get(live_sid) or self._latest_turn.get(sid)
            if turn is None or not turn.control:
                session.auto_compacted = True
                logger.info(
                    f"[ACP agy] 检测到对端上下文自动压缩 sid={sid} usage={peak}->{used}"
                )
            return
        if used > peak:
            session.peak_used = used

    def control_turn(self, sid: str) -> bool:
        """最近一次完成的 prompt 轮是否为对端广告的控制命令轮。"""
        return bool(self._control_turns.get(sid, False))

    def consume_auto_compacted(self, sid: str) -> bool:
        """消费本会话最近观测到的自动压缩标记；读一次即清零。"""
        session = self.sessions.get(sid)
        if session is None or not session.auto_compacted:
            return False
        session.auto_compacted = False
        return True

    def turn_text(self, sid: str) -> str:
        """当前在跑轮已经收到的正文（供宿主在工具回执时拍前缀快照）。"""
        turns = self._turns.get(sid) or []
        return "".join(part for turn in turns for part in turn.text)

    def _retire_attachment(self, sid: str) -> None:
        """上游会话不可再用：把该 sid 的活凭据交给宿主吊销（不伪造任何结果）。"""
        self._mcp_tokens.pop(sid, None)
        hook = self.on_attachment_retired
        if hook is None:
            return
        try:
            hook(sid)
        except Exception:  # noqa: BLE001 - 吊销失败只降级，不影响断开流程
            logger.warning("[ACP agy] 附件吊销回调异常", exc_info=True)

    def _check_model(self, sid: str, model_id: str) -> None:
        """模型名只从当次广告的 ``models.availableModels`` 校验；空广告 fail-closed。"""
        advertised = {
            item.get("modelId") for item in self.advertised_models(sid)
            if isinstance(item, dict) and isinstance(item.get("modelId"), str)
        }
        if not advertised:
            raise ModelSelectionUnsupported(
                "session did not advertise models.availableModels; refusing to guess a model"
            )
        if model_id not in advertised:
            raise ModelUnavailable("session did not advertise the configured model")

    async def _apply_model(self, sid: str, model_id: str) -> None:
        await self._rpc("session/set_model", {"sessionId": self._live.get(sid, sid), "modelId": model_id})
        self._models[sid] = model_id

    async def _discard_live(self, sid: str) -> None:
        """回滚半建会话：本地状态全撤，远端用已广告的 ``session/close`` 回收。"""
        self.sessions.pop(sid, None)
        self._live.pop(sid, None)
        self._sid_of_live.pop(sid, None)
        self._retired.pop(sid, None)
        self._hashes.pop(sid, None)
        self._system_prompts.pop(sid, None)
        self._models.pop(sid, None)
        self._cwds.pop(sid, None)
        self._commands_events.pop(sid, None)
        self._mcp_tokens.pop(sid, None)
        self._control_turns.pop(sid, None)
        if not self.supports_close:
            return
        try:
            await self._rpc("session/close", {"sessionId": sid})
        except (ACPError, OSError):
            logger.warning("[ACP agy] 半建会话远端回收未确认", exc_info=True)

    def _migrate_sid(self, old: str, new: str) -> None:
        """``-32602`` 重建：把 NB 侧身份从旧 live id 切到新 live id（不留两份活状态）。

        控制轮标志**不搬**：新 sid 是空白代的第一个轮次，旧轮是不是控制轮与新代无关；
        搬过去会让宿主的「手动压缩已确认」判定读到旧代结论。旧 live 别名与旧退役
        事件同样清掉，避免旧 id 永久滞留活表。
        """
        if old == new:
            return
        self.sessions.pop(old, None)
        for table in (
            self._hashes,
            self._system_prompts,
            self._models,
            self._mcp_tokens,
            self._cwds,
            self._commands_events,
        ):
            if old in table:
                table[new] = table.pop(old)
        self._control_turns.pop(old, None)
        old_live = self._live.pop(old, old)
        self._sid_of_live.pop(old_live, None)
        self._retired.pop(old, None)
        self._live[new] = new
        self._sid_of_live[new] = new
        self._retired.setdefault(new, asyncio.Event()).clear()
        for turns in self._turns.values():
            for turn in turns:
                if turn.live == old:
                    turn.live = new

    async def _create_live_session(self, cwd: str, system_prompt, mcp_bearer: str | None,
                                   ) -> tuple[str, dict, str, AgySession]:
        params: dict[str, Any] = {"cwd": cwd, "mcpServers": self._mcp_servers(mcp_bearer)}
        prompt_text = system_prompt_text(system_prompt)
        text = sandbox.append_workspace_notice(prompt_text, self._sandbox_shell) if prompt_text else ""
        if text:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": text}}}
        attached: dict[str, Any] = {}

        def attach(result: dict) -> None:
            # 同步登记点：与 V1Client new_session 的 on_result=attach 同一机制。
            # 紧随响应之后到达的 available_commands_update 因此一定能看到会话。
            live = str((result or {}).get("sessionId") or "")
            if not live:
                raise ACPError("session/new 未返回 sessionId")
            if live in self.sessions or live in self._uncertain:
                raise ACPError("Invalid or duplicate ACP session ID")
            session = self.sessions[live] = AgySession(state="idle")
            session.apply_setup(result)
            event = self._commands_events[live] = asyncio.Event()
            if session.available_commands:
                event.set()
            self._live[live] = live
            self._sid_of_live[live] = live
            self._retired[live] = asyncio.Event()
            self._control_turns.pop(live, None)
            attached["sid"] = live
            attached["session"] = session

        result = await self._rpc("session/new", params, on_result=attach)
        live = str(attached.get("sid") or "")
        session = attached.get("session")
        if not live or session is None:
            raise ACPError("session/new 未返回 sessionId")
        payload = result if isinstance(result, dict) else {}
        if self._model:
            try:
                self._check_model(live, self._model)
                await self._apply_model(live, self._model)
            except ACPError:
                # 模型不可用／未广告：不放半建会话过去，远端按已广告的 close 回收。
                await self._discard_live(live)
                raise
        return live, payload, text, session

    async def new_session(self, cwd: str, *, system_prompt: str = '', mcp_bearer: str | None = None) -> str:
        require_absolute(cwd)
        if self._is_proc_binary_stale():
            await self._restart_stale_process(stale_proc=self._proc, reason="binary_stale")
        await self._ensure_started()
        proc_before = self._proc
        try:
            live, _result, text, _session = await self._create_live_session(cwd, system_prompt, mcp_bearer)
        except ACPRequestError as exc:
            if not self._is_stale_worker_spawn_error(exc):
                raise
            if not await self._restart_stale_process(stale_proc=proc_before, reason="worker_spawn_enoent"):
                raise
            live, _result, text, _session = await self._create_live_session(cwd, system_prompt, mcp_bearer)
        sid = live
        self._hashes[sid] = system_prompt_hash(text) if text else ''
        if text:
            self._system_prompts[sid] = text
        else:
            self._system_prompts.pop(sid, None)
        self._cwds[sid] = cwd
        if mcp_bearer is not None:
            self._mcp_tokens[sid] = mcp_bearer
        await self._wait_for_commands(sid)
        return sid

    async def resume_session(self, sid: str, cwd: str, *, system_prompt='',
                             mcp_bearer: str | None = None) -> str:
        """接回既有上游会话；成功才提交内存映射，返回 NB 侧实际生效的 sid。

        ``-32602``（对端已没有该会话）在 prompt 提交前重建，并把 NB 侧身份迁到
        重建后的 live id；调用方据此更新自己的映射（不留旧死 sid）。
        """
        require_absolute(cwd)
        if self._is_proc_binary_stale():
            await self._restart_stale_process(stale_proc=self._proc, reason="binary_stale")
        await self._ensure_started()
        session = self.sessions.get(sid)
        if session is not None and session.state == "running":
            raise ACPError("Cannot attach this ACP session")
        if sid in self._uncertain:
            raise PromptNotSubmitted("旧 ACP 请求结果未知；请先 /clear，不会重发")
        known = session is not None
        if session is None:
            # 不提前登记：resume 失败（非 -32602）不得在表里留下未确认的脏会话。
            session = AgySession(state="unknown")
        live = self._live.get(sid, sid)
        prompt_text = system_prompt_text(system_prompt)
        text = sandbox.append_workspace_notice(prompt_text, self._sandbox_shell) if prompt_text else ""
        prompt_hash = system_prompt_hash(text) if text else ''
        params: dict[str, Any] = {"sessionId": live, "cwd": cwd, "mcpServers": self._mcp_servers(mcp_bearer)}
        if text:
            # 标准 ACP systemPrompt 字段不生效；AGY 的 append 扩展仅驻留于活会话，
            # 跨进程或 session/close 后不持久化且重传时直接覆写不叠加，resume 必带。
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": text}}}
        attached: dict[str, Any] = {}

        def attach(result: dict) -> None:
            # 同步登记点：与 ``session/new`` 完全同一机制。跨进程首次 resume 时对端会
            # 把响应与紧随其后的 available_commands_update 写进同一读缓冲；晚一步
            # 登记就会把动态命令（含 /compact）整条丢掉。
            session_obj = self.sessions.get(sid)
            if session_obj is None:
                session_obj = self.sessions[sid] = AgySession(state="unknown")
            self._live.setdefault(sid, live)
            self._sid_of_live[live] = sid
            self._retired.setdefault(sid, asyncio.Event()).clear()
            if isinstance(result, dict):
                session_obj.apply_setup(result)
            event = self._commands_events.setdefault(sid, asyncio.Event())
            if session_obj.available_commands:
                event.set()
            session_obj.state = "idle"
            attached["session"] = session_obj

        proc_before = self._proc
        try:
            try:
                result = await self._rpc("session/resume", params, on_result=attach)
            except ACPRequestError as exc:
                if not self._is_stale_worker_spawn_error(exc):
                    raise
                if not await self._restart_stale_process(stale_proc=proc_before, reason="worker_spawn_enoent"):
                    raise
                result = await self._rpc("session/resume", params, on_result=attach)
        except ACPRequestError as exc:
            if exc.code != -32602:
                raise
            # 会话已不存在：prompt 尚未提交，重建不构成有副作用重放（旧实现同语义）。
            try:
                new_live, payload, text, _rebuilt = await self._create_live_session(
                    cwd, system_prompt, mcp_bearer
                )
            except (ACPError, OSError, TimeoutError, asyncio.CancelledError):
                # 半建会话自己已经回收；但旧 sid 的上游已确定不存在，它名下的活凭据
                # 不能继续存活（旧轮的终态／权限结算路径不在这里，不受影响）。
                self._mcp_tokens.pop(sid, None)
                self._retire_attachment(sid)
                raise
            if known:
                self._migrate_sid(sid, new_live)
            else:
                # 跨重启 known=False：Candidate 预装的持久化哈希对应旧上游，
                # 旧上游已确定不存在，清掉旧 sid 残留条目，避免假装活代。
                self._hashes.pop(sid, None)
                self._system_prompts.pop(sid, None)
            effective = new_live
            self._hashes[effective] = system_prompt_hash(text) if text else ''
            if text:
                self._system_prompts[effective] = text
            else:
                self._system_prompts.pop(effective, None)
            self._models[effective] = self._model
            self._cwds[effective] = cwd
            if mcp_bearer is not None:
                self._mcp_tokens[effective] = mcp_bearer
            else:
                self._mcp_tokens.pop(effective, None)
            # ``_create_live_session`` 的同步 ``attach()`` 已经应用过本次 setup 结果，
            # 这里不再二次覆盖（二次 apply 会清掉先到的 available_commands_update）。
            _ = payload
            self._retired.setdefault(effective, asyncio.Event()).clear()
            logger.warning("[ACP agy] session/resume 失败 code=-32602，已重建会话")
            await self._wait_for_commands(effective)
            return effective
        # resume 成功：同步登记点已经提交映射；这里只补哈希／凭据与模型对齐。
        session = attached.get("session")
        if session is None:
            raise ACPError("session/resume 未登记会话")
        if text:
            self._hashes[sid] = prompt_hash
            self._system_prompts[sid] = text
        self._cwds[sid] = cwd
        if mcp_bearer is not None:
            self._mcp_tokens[sid] = mcp_bearer
        else:
            self._mcp_tokens.pop(sid, None)
        if self._model and self.advertised_models(sid):
            # 只有对端这次真的重新广告了模型清单才校验／切换；没有广告不等于不可用，
            # 也不猜——创建时已经选定并校验过。
            self._check_model(sid, self._model)
            current = next((item.get("modelId") for item in self.advertised_models(sid)
                            if isinstance(item, dict) and item.get("current")), None)
            if current != self._model and self._models.get(sid) != self._model:
                await self._apply_model(sid, self._model)
        await self._wait_for_commands(sid)
        return sid

    async def list_sessions(self, *, cwd: str | None = None, cursor: str | None = None) -> dict:
        session_caps = self.agent_capabilities.get("sessionCapabilities") or {}
        if not isinstance(session_caps.get("list"), dict):
            raise ACPError("Agent does not advertise ACP session list")
        if cwd is not None:
            require_absolute(cwd)
        params = {k: v for k, v in {"cwd": cwd, "cursor": cursor}.items() if v is not None}
        result = await self._rpc("session/list", params)
        if not isinstance(result, dict) or not isinstance(result.get("sessions"), list):
            raise ACPError("Invalid ACP session list")
        return result

    def retire_session(self, sid: str) -> None:
        event = self._retired.setdefault(sid, asyncio.Event())
        event.set()

    def forget_session(self, sid: str) -> None:
        live = self._live.pop(sid, None)
        if live is not None:
            self._sid_of_live.pop(live, None)
            self._streaming_turn.pop(live, None)
        elif sid in self._sid_of_live:
            self._sid_of_live.pop(sid, None)
            self._streaming_turn.pop(sid, None)
        self.sessions.pop(sid, None)
        self._hashes.pop(sid, None)
        self._system_prompts.pop(sid, None)
        self._models.pop(sid, None)
        self._cwds.pop(sid, None)
        self._commands_events.pop(sid, None)
        self._mcp_tokens.pop(sid, None)
        self._retired.pop(sid, None)
        self._uncertain.discard(sid)
        # 轮次与流式订阅必须一起清：否则 /clear 之后还能收到旧会话的单位回调，
        # 且 _text_errors 会一直留着上一条错误。挂起的 Future／`_pending` 也在这里
        # 释放——被遗忘的轮不会再有消费者，留着只会在停机时触发
        # 「Future exception was never retrieved」。
        for turn in self._turns.pop(sid, ()) or ():
            self._release_turn_future(turn)
        self._latest_turn.pop(sid, None)
        self._control_turns.pop(sid, None)

    def _release_turn_future(self, turn: AgyTurn) -> None:
        """放弃一轮的等待：先从 ``_pending`` 摘掉，再取消未被消费的 Future。"""
        if turn.request_id is not None:
            self._pending.pop(turn.request_id, None)
        future = turn.future
        if future is not None and not future.done():
            future.cancel()

    async def close_session(self, sid: str) -> None:
        self.retire_session(sid)
        live = self._live.get(sid, sid)
        try:
            if not self.supports_close:
                raise ACPError("Remote close not advertised; local ACP detach only")
            await self._rpc("session/close", {"sessionId": live})
        finally:
            self.forget_session(sid)

    async def cancel(self, sid: str) -> bool:
        if sid in self._finishing or not self._reader_loop_started():
            return False
        turn = self._latest_turn.get(sid)
        if turn is None:
            return False
        try:
            await self._send({"jsonrpc": "2.0", "method": "session/cancel",
                              "params": {"sessionId": turn.live}})
        except ACPError:
            logger.warning("[ACP agy] session/cancel 写入失败")
            return False
        # 本地已经要求取消：对端在收到 cancel 前先回的 end_turn 不得当成正常完成发出。
        for item in self._turns.get(sid) or []:
            if not item.cancelled:
                item.cancelling = True
        logger.info(f"[ACP agy] 已发送 session/cancel live={turn.live}")
        return True

    def _reader_loop_started(self) -> bool:
        return self._reader_task is not None and not self._reader_task.done()

    # --- 轮次执行 ---------------------------------------------------------

    def _advertised_command_names(self, sid: str) -> set[str]:
        session = self.sessions.get(sid)
        if session is None:
            return set()
        return {item["name"] for item in session.available_commands
                if isinstance(item, dict) and isinstance(item.get("name"), str)}

    async def _wait_for_commands(self, sid: str) -> None:
        """短暂等待对端紧随 setup 到达的 ``available_commands_update``。"""
        if self._commands_wait_timeout <= 0 or self.disconnected:
            return
        session = self.sessions.get(sid)
        if session is None or session.available_commands:
            return
        event = self._commands_events.setdefault(sid, asyncio.Event())
        if event.is_set():
            return
        try:
            await asyncio.wait_for(event.wait(), timeout=self._commands_wait_timeout)
        except TimeoutError:
            pass

    def _can_headless_compact(self, sid: str) -> bool:
        """自定义 ``--agent`` 在 ACP 模式漏广告 ``compact`` 时，允许走官方 headless CLI 兜底。"""
        if not self._agent or self.disconnected or sid in self._uncertain:
            return False
        if not (self.supports_close and self.supports_resume):
            return False
        session = self.sessions.get(sid)
        retired = self._retired.get(sid)
        return (
            session is not None
            and session.state == "idle"
            and not (retired and retired.is_set())
        )

    def supports_native_command(self, sid: str, name: str) -> bool:
        """对端已广告直接放行；配置了自定义 ``--agent`` 且 ACP 未广告 ``compact`` 时启用透明兜底。"""
        if name in self._advertised_command_names(sid):
            return True
        return name == "compact" and self._can_headless_compact(sid)

    def _headless_compact_prompt(self, sid: str, blocks: Sequence[dict]) -> str | None:
        if len(blocks) != 1 or blocks[0].get("type") != "text":
            return None
        text = str(blocks[0].get("text") or "").strip()
        if text != "/compact" and not text.startswith("/compact "):
            return None
        return text if self._can_headless_compact(sid) else None

    def _headless_compact_argv(self, live: str, prompt_text: str) -> list[str]:
        prefix = list(self._headless_compact_argv_prefix) if self._headless_compact_argv_prefix is not None else [self._cli_path]
        forwarded: list[str] = []
        args = list(self._effective_cli_args)
        idx = 0
        while idx < len(args):
            item = args[idx]
            if item in _HEADLESS_VALUE_FLAGS:
                if idx + 1 < len(args):
                    forwarded.extend((item, args[idx + 1]))
                    idx += 2
                    continue
            elif any(item.startswith(f"{flag}=") for flag in _HEADLESS_VALUE_FLAGS):
                forwarded.append(item)
            elif item in _HEADLESS_BOOL_FLAGS or item.startswith("--sandbox="):
                forwarded.append(item)
            idx += 1
        argv = [*prefix, *forwarded, "-r", live, "--agent", self._agent]
        if self._model:
            argv.extend(["--model", self._model])
        argv.extend(["--output-format", "json", f"-p={prompt_text}"])
        return argv

    @staticmethod
    def _parse_headless_compact_json(raw: str) -> dict | None:
        text = (raw or "").strip()
        if not text:
            return None
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
        return None

    async def _run_headless_compact(self, sid: str, prompt_text: str) -> tuple[str, tuple[str, list[str]]]:
        """透明补全自定义 ``--agent`` 在 ACP 模式下缺失的 ``/compact``：
        ``session/close`` 释放会话 → 官方 ``agy -r <live> --agent <name> -p=/compact`` 生成真 CHECKPOINT
        → 同一 ACP 进程 ``session/resume`` 无缝接回。
        """
        session = self.sessions[sid]
        live = self._live.get(sid, sid)
        cwd = self._cwds.get(sid) or str(self._workspace)
        mcp_bearer = self._mcp_tokens.get(sid)
        session.state = "running"
        session._tool_previews.clear()
        self._control_turns[sid] = False

        # 1. 先在 ACP 侧释放该会话（保留内存绑定与 MCP 凭据，不触发退役）。
        try:
            await self._rpc("session/close", {"sessionId": live})
        except BaseException:
            session.state = "unknown"
            raise

        # 2. 用相同白名单环境与同模型调官方 headless CLI 执行 /compact。
        argv = self._headless_compact_argv(live, prompt_text)
        env = sandbox.prepare_sandbox_env(self._sandbox_shell, self._bash_env, self._child_env)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=self._prompt_timeout)
        except TimeoutError:
            await self._kill_subprocess(proc)
            session.state = "unknown"
            raise ACPTimeout("AGY headless /compact 超时") from None
        except asyncio.CancelledError:
            await self._kill_subprocess(proc)
            session.state = "unknown"
            raise

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            session.state = "unknown"
            logger.warning(f"[ACP agy] headless /compact 失败 rc={proc.returncode} stderr={stderr_text[:200]}")
            raise ACPError(f"AGY headless /compact 失败（exit={proc.returncode}）")

        payload = self._parse_headless_compact_json(stdout_text)
        if not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
            session.state = "unknown"
            logger.warning(f"[ACP agy] headless /compact 返回未确认成功: {stdout_text[:200]}")
            raise ACPError("AGY headless /compact 未确认成功")
        conv_id = str(payload.get("conversation_id") or "")
        if conv_id and conv_id != live:
            session.state = "unknown"
            raise ACPError("AGY headless /compact 返回的会话 ID 不匹配")
        if prompt_text == "/compact" and str(payload.get("response") or "").strip():
            # 纯 `/compact` 在官方语义里写完 checkpoint 后直接结束（response 为空）；
            # 若回出普通聊天文本说明未触发压缩（例如空会话），按未完成 fail-closed。
            session.state = "unknown"
            raise ACPError("AGY headless /compact 未生成压缩摘要")

        # 3. 同一 ACP 进程无缝 resume 接回：session/close 已释放旧活会话，
        # 需重挂已缓存的 systemPrompt.append（对端直接覆写，不叠加）。
        params: dict[str, Any] = {"sessionId": live, "cwd": cwd, "mcpServers": self._mcp_servers(mcp_bearer)}
        cached_prompt = self._system_prompts.get(sid) or ""
        if cached_prompt:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": cached_prompt}}}
        self._commands_events[sid] = asyncio.Event()

        def reattach(result: dict) -> None:
            session_obj = self.sessions.get(sid)
            if session_obj is None:
                session_obj = self.sessions[sid] = AgySession(state="unknown")
            self._live[sid] = live
            self._sid_of_live[live] = sid
            self._retired.setdefault(sid, asyncio.Event()).clear()
            if isinstance(result, dict):
                session_obj.apply_setup(result)
            if session_obj.available_commands:
                self._commands_events[sid].set()
            session_obj.peak_used = 0
            session_obj.auto_compacted = False
            session_obj.state = "idle"

        try:
            if self._is_proc_binary_stale():
                await self._restart_stale_process(
                    stale_proc=self._proc, keep_sid=sid, reason="binary_stale_after_compact"
                )
            proc_before = self._proc
            try:
                await self._rpc("session/resume", params, on_result=reattach)
            except ACPRequestError as exc:
                if not self._is_stale_worker_spawn_error(exc):
                    raise
                if not await self._restart_stale_process(
                    stale_proc=proc_before, keep_sid=sid, reason="worker_spawn_enoent_after_compact"
                ):
                    raise
                await self._rpc("session/resume", params, on_result=reattach)
            if self._model and self.advertised_models(sid):
                self._check_model(sid, self._model)
                current = next((item.get("modelId") for item in self.advertised_models(sid)
                                if isinstance(item, dict) and item.get("current")), None)
                if current != self._model and self._models.get(sid) != self._model:
                    await self._apply_model(sid, self._model)
            await self._wait_for_commands(sid)
        except BaseException:
            if sid in self.sessions:
                self.sessions[sid].state = "unknown"
            raise

        self._control_turns[sid] = True
        logger.info(f"[ACP agy] headless /compact 已完成并接回 sid={sid}")
        return "end_turn", ("", [])

    @staticmethod
    async def _kill_subprocess(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
            await proc.wait()

    def _control_command(self, sid: str, blocks: list[dict]) -> str | None:
        # 只有对端当次广告过的旧候选已验证命令才算控制轮（无硬编码命令表）。
        if len(blocks) != 1 or blocks[0].get("type") != "text":
            return None
        match = _SLASH_HEAD.match(str(blocks[0].get("text") or "").strip())
        if match is None or match.group(1) not in self._advertised_command_names(sid):
            return None
        return match.group(1) if match.group(1) in CONTROL_COMMANDS else None

    def _allowed_blocks(self) -> set[str]:
        allowed = {"text", "resource_link"}
        if self.supports_images:
            allowed.add("image")
        if self.agent_capabilities.get("promptCapabilities", {}).get("embeddedContext") is True:
            allowed.add("resource")
        return allowed

    async def prompt_to_completion(self, sid: str, blocks: Sequence[dict]) -> tuple[str, tuple[str, list[str]]]:
        """跑一轮 prompt；返回 ``(stopReason, (正文, 图片))``，与 V1Client 的终端路径一致。"""
        if self.disconnected:
            raise ACPDisconnected("ACP disconnected before prompt")
        session = self.sessions.get(sid)
        if (session is None or session.state != "idle" or sid in self._uncertain
                or (self._retired.get(sid) and self._retired[sid].is_set())):
            raise PromptNotSubmitted("ACP 会话不可用，未提交消息")
        try:
            blocks = _normalize_blocks(blocks, self._allowed_blocks())
        except ACPRequestError:
            raise PromptNotSubmitted("ACP Agent 未声明该输入能力，或内容无效；未提交消息") from None
        control_name = self._control_command(sid, blocks)
        if control_name is None:
            headless_prompt = self._headless_compact_prompt(sid, blocks)
            if headless_prompt is not None:
                return await self._run_headless_compact(sid, headless_prompt)
        session.state = "running"
        session._tool_previews.clear()
        self._control_turns[sid] = control_name is not None
        turn = self._new_turn(
            sid=sid,
            live=self._live.get(sid, sid),
            stream_here=control_name is None,
            collect_text=control_name is None,
            control=control_name is not None,
        )
        final = turn
        failed = True
        cancelled = False
        settled = False
        stop_reason = ""
        text = ""
        try:
            try:
                await self._submit_prompt(turn, blocks)
                while True:
                    latest = self._latest_turn.get(sid)
                    if latest is None:
                        break
                    await self._await_turn(latest)
                    final = latest
                    if self._latest_turn.get(sid) is not latest:
                        continue
                    self._finishing.add(sid)
                    break
                turns = self._turns.get(sid) or []
                stop_reason = final.stop_reason
                # steer 后以**最终结算轮**为准；本地已发 cancel 时迟到的 end_turn 不算完成。
                late_cancel = stop_reason == "end_turn" and any(item.cancelling for item in turns)
                cancelled = late_cancel or any(item.cancelled for item in turns)
                failed = cancelled
                settled = not cancelled
            finally:
                self._finishing.discard(sid)
                text = self._finalize_turns(sid)
            if cancelled:
                session.state = "idle"
                raise ACPRequestError(-32800, "ACP turn 已被取消")
            if not stop_reason or stop_reason not in _STOP_REASONS:
                # 缺失或非法终态：结果未知，绝不伪造 end_turn。
                # 会话已被 /clear 遗忘或退役时不回插——那一代已经不需要「先 /clear」。
                retired = self._retired.get(sid)
                if sid in self.sessions and not (retired and retired.is_set()):
                    self._uncertain.add(sid)
                session.state = "unknown"
                raise ACPError("Invalid ACP prompt stop reason")
            session.state = "idle" if settled and stop_reason == "end_turn" else "unknown"
            return stop_reason, ((text, []) if stop_reason == "end_turn" else ("", []))
        except ACPRequestError:
            # 对端明确返回错误：结果已知，不标 uncertain；取消/退休保持 interrupted 语义。
            if session.state == "running":
                session.state = "unknown"
            raise
        except asyncio.CancelledError:
            # prompt 已写出后才被取消：结果不可观察，必须标不确定并尽力让对端停下，
            # 未经 /clear 不允许在同一个不确定会话上继续推进。
            # 先收口状态再 best-effort 发帧：发送期间再次被取消也不会把会话留在 running。
            if session.state == "running":
                session.state = "unknown"
            retired = self._retired.get(sid)
            if (sid in self.sessions and not (retired and retired.is_set())
                    and turn.prompt_sent and not settled and not cancelled):
                self._uncertain.add(sid)
                try:
                    await self._send({"jsonrpc": "2.0", "method": "session/cancel",
                                      "params": {"sessionId": turn.live}})
                except (ACPError, OSError, asyncio.TimeoutError):
                    logger.warning("[ACP agy] 取消时 session/cancel 未能写出")
            raise
        except (ACPTimeout, ACPDisconnected, ACPError):
            # 发送后结果不可观察：不重放、不切换实现，只有 /clear 能重新开始。
            # 会话已被 /clear 遗忘或已退休时不回插，避免长期泄漏。
            retired = self._retired.get(sid)
            if sid in self.sessions and not (retired and retired.is_set()):
                self._uncertain.add(sid)
            if session.state == "running":
                session.state = "unknown"
            raise
        except BaseException:
            if session.state == "running":
                session.state = "unknown"
            raise

    async def prompt(self, sid: str, blocks: Sequence[dict], *, idempotency_key: str | None = None,
                     on_inserted=None) -> str:
        """HarnessClient 协议入口；Candidate 走 ``prompt_to_completion`` 的终端路径。"""
        stop, _output = await self.prompt_to_completion(sid, blocks)
        return stop

    # --- 扩展：steer / set_model / 流式订阅 -------------------------------

    async def steer(self, sid: str, content) -> bool:
        """在同一 ACP session 上发后续 ``session/prompt``（运行中 steer 接管）。

        没有在跑的轮、进程已退出或本会话正在收尾时返回 False，调用方按既有排队语义
        投递。控制命令轮没有正文交付出口：同样返回 False（不「已受理」后吞回复）。
        内容块先过与 ``prompt_to_completion`` 完全相同的转换／能力校验：非法输入
        零写帧。
        """
        if isinstance(content, str):
            if not content.strip():
                return False
            blocks: list[dict] = _agy_prompt_blocks(content)
        elif isinstance(content, (list, tuple)):
            if not content:
                return False
            blocks = _agy_prompt_blocks(list(content))
        else:
            return False
        try:
            blocks = _normalize_blocks(blocks, self._allowed_blocks())
        except ACPRequestError:
            logger.info("[ACP agy] steer 内容不在本会话能力内，未写帧")
            return False
        if sid in self._finishing or not self._reader_loop_started():
            return False
        latest = self._latest_turn.get(sid)
        if latest is None:
            return False
        if latest.control:
            logger.info(f"[ACP agy] steer 跳过控制命令轮，回落正常消息链 sid={sid}")
            return False
        turn = self._new_turn(
            sid=sid, live=latest.live, stream_here=False,
            collect_text=latest.collect_text,
        )
        latest.superseded = True
        try:
            await self._submit_prompt(turn, blocks)
        except Exception:
            if turn.request_id is not None:
                self._pending.pop(turn.request_id, None)
            if turn.future is not None and not turn.future.done():
                turn.future.cancel()
            turns = self._turns.get(sid) or []
            if turn in turns:
                turns.remove(turn)
            if self._latest_turn.get(sid) is turn:
                self._latest_turn[sid] = latest
            latest.superseded = False
            logger.warning("[ACP agy] steer 提交失败，回退到既有排队路径")
            return False
        self._mark_text_break(latest.live)
        logger.info(f"[ACP agy] steer 已接管在跑轮 sid={sid} len={len(str(content))}")
        return True

    def advertised_models(self, sid: str) -> list[dict]:
        session = self.sessions.get(sid)
        return list(session.models) if session is not None else []

    async def set_model(self, sid: str, model_id: str) -> list[dict]:
        """真实 ACP 模型选择：``session/set_model``；模型清单来自对端广告。"""
        name = (model_id or "").strip()
        if not name:
            raise ACPError("model id 为空")
        # 模型名只从当次广告校验：空广告／未广告模型一律 fail-closed。
        self._check_model(sid, name)
        await self._apply_model(sid, name)
        session = self.sessions.get(sid)
        if session is not None:
            for option in session.models:
                if isinstance(option, dict) and option.get("modelId") == name:
                    option["current"] = True
                elif isinstance(option, dict):
                    option.pop("current", None)
        return self.advertised_models(sid)

    # --- 收尾 -------------------------------------------------------------

    async def _terminate_process(self, *, keep_sid: str | None = None) -> None:
        proc = self._proc
        self._proc = None
        self._binary_stat = None
        self._closing = True
        prev_preserve = self._preserve_mcp_sid
        self._preserve_mcp_sid = keep_sid
        try:
            if proc is not None and proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except TimeoutError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    await proc.wait()
            for task in (self._reader_task, self._stderr_task):
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
            self._reader_task = None
            self._stderr_task = None
            self._fail_pending(ACPDisconnected("agy acp 进程已关闭"))
            self._retired_all(keep_sid=keep_sid)
            tasks = [task for task in self._permission_tasks if not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:
                # 取消后必须收尾，否则停机时会留 pending task 告警。
                await asyncio.gather(*tasks, return_exceptions=True)
            self._permission_tasks.clear()
            self._disconnected.set()
        finally:
            self._preserve_mcp_sid = prev_preserve

    def _retired_all(self, *, keep_sid: str | None = None) -> None:
        """停机时把每个会话的凭据一起吊销（不留下比连接更长寿的 token）。"""
        for sid in tuple(self.sessions):
            if sid != keep_sid:
                self._retire_attachment(sid)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._terminate_process()

    async def healthy(self) -> bool:
        try:
            await self._ensure_started()
            return True
        except ACPError:
            return False


def _agy_prompt_blocks(user_text) -> list[dict]:
    """本轮用户内容 → ``session/prompt`` 的 content blocks（text/image 原顺序）。"""
    if isinstance(user_text, str):
        return [{"type": "text", "text": user_text}]
    return [dict(block) for block in user_text]


def system_prompt_text(value) -> str:
    """系统提示块 → 单个字符串（AGY 的 ``_meta`` append 只接受文本）。"""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n\n".join(block["text"] for block in value
                           if isinstance(block, dict) and isinstance(block.get("text"), str))
    return ""
