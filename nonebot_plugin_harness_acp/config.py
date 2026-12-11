"""插件启动配置。

对外只接受 AGENT_ 前缀环境变量；其余设置分属 chat/media/misc/user_lists YAML。
"""

from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

from nonebot import get_plugin_config
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

# 发布模块名：仅用于 localstore 调用栈缺失时的按名兜底；实际导入名由包目录决定。
PLUGIN_MODULE_NAME = "nonebot_plugin_harness_acp"
CompatField = Literal['memory', 'recentReferences', 'taskNotes', 'pinnedTasks']
COMPAT_FIELDS: tuple[CompatField, ...] = ('memory', 'recentReferences', 'taskNotes', 'pinnedTasks')


class Config(BaseModel):
    """进程启动配置；修改后重启生效。"""

    agent_api_key: str = Field(default="", alias="agent_api_key")
    """AGENT_API_KEY：内嵌 MCP 入站的全局 Bearer 凭据。空串仅用于无鉴权开发环境。"""

    agent_custom_dir: str = Field(default="", alias="agent_plugin_custom_dir")
    """AGENT_PLUGIN_CUSTOM_DIR：定制文件与运行时数据根目录；留空使用 localstore 插件数据目录。"""

    agent_api_timeout: int = Field(default=300, alias="agent_api_timeout")
    """AGENT_API_TIMEOUT：单次上游请求超时秒数。"""

    agent_acp_backend: Literal["standard", "standard_stdio", "agy_stdio"] | None = Field(None, alias="agent_acp_backend")
    agent_acp_url: str = Field("", alias="agent_acp_url")
    agent_acp_cwd: str = Field("/", alias="agent_acp_cwd")
    agent_acp_bearer: SecretStr = Field(default=SecretStr(""), alias="agent_acp_bearer")
    agent_acp_argv: list[str] = Field(default_factory=list, alias="agent_acp_argv")
    agent_acp_env: dict[str, SecretStr] = Field(default_factory=dict, alias="agent_acp_env")
    agent_acp_elicitation_form: bool = Field(False, alias="agent_acp_elicitation_form")
    agent_acp_model: str = Field("", alias="agent_acp_model")
    """AGY 适配器：模型 id（空串 = 对端默认模型；不写死模型名）。"""
    agent_acp_agent: str = Field("", alias="agent_acp_agent")
    """AGY 适配器：`agy` 的 `--agent` 名（空串 = 官方默认 agent）。"""
    compat_mode: bool = Field(False, alias="agent_acp_compat_mode")
    compat_include: list[CompatField] = Field(default_factory=lambda: list(COMPAT_FIELDS), alias="agent_acp_compat_include")

    agent_memory_enabled: bool = Field(False, alias="agent_memory_enabled")
    agent_memory_data_dir: str = Field("", alias="agent_memory_data_dir")
    agent_memory_embedding_model: str = Field("BAAI/bge-small-zh-v1.5", alias="agent_memory_embedding_model")
    agent_memory_embedding_cache_dir: str = Field("", alias="agent_memory_embedding_cache_dir")
    agent_aux_model: str = Field("", alias="agent_aux_model")
    """AGENT_AUX_MODEL：内部辅助轻量模型标识，统一供记忆抽取与 L2 智能审批等可选功能共用。"""
    agent_memory_extract_model: str = Field("", alias="agent_memory_extract_model")
    """AGENT_MEMORY_EXTRACT_MODEL：历史兼容别名；优先读取 AGENT_AUX_MODEL。"""
    agent_memory_cross_scope_enabled: bool = Field(False, alias="agent_memory_cross_scope_enabled")
    """AGENT_MEMORY_CROSS_SCOPE_ENABLED：允许用户跨群聊／私聊召回本人名下的 shareable 非隐私事实（默认关闭）。"""

    agent_mcp_enabled: bool = Field(default=False, alias="agent_mcp_enabled")
    """AGENT_MCP_ENABLED：是否启动反向 MCP server。"""

    agent_mcp_host: str = Field(default="127.0.0.1", alias="agent_mcp_host")
    """AGENT_MCP_HOST：反向 MCP server 监听地址。"""

    agent_mcp_port: int = Field(default=8643, alias="agent_mcp_port")
    """AGENT_MCP_PORT：反向 MCP server 监听端口。"""

    model_config = ConfigDict(extra="ignore", populate_by_name=False, hide_input_in_errors=True)

    @model_validator(mode="after")
    def _validate_acp(self):
        if self.agent_acp_backend is None:
            if (self.agent_acp_url or self.agent_acp_bearer.get_secret_value()
                    or self.agent_acp_argv or self.agent_acp_env or self.agent_acp_elicitation_form
                    or self.agent_acp_model or self.agent_acp_agent
                    or self.agent_memory_enabled or self.agent_mcp_enabled):
                raise ValueError("AGENT_ACP_BACKEND is required when ACP or its services are configured")
            return self
        if self.agent_acp_backend in ("standard_stdio", "agy_stdio"):
            if self.agent_acp_url or self.agent_acp_bearer.get_secret_value():
                raise ValueError(f"{self.agent_acp_backend} does not use AGENT_ACP_URL or AGENT_ACP_BEARER")
            if (not self.agent_acp_argv or not Path(self.agent_acp_argv[0]).is_absolute()
                    or any(not a or "\x00" in a for a in self.agent_acp_argv)):
                raise ValueError("AGENT_ACP_ARGV must be a JSON argv array with an absolute executable")
            if not Path(self.agent_acp_cwd).is_absolute() or "\x00" in self.agent_acp_cwd:
                raise ValueError("AGENT_ACP_CWD must be an absolute workspace path")
            if self.agent_api_timeout <= 0:
                raise ValueError("AGENT_API_TIMEOUT must be positive for stdio")
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or "\x00" in v.get_secret_value()
                   for k, v in self.agent_acp_env.items()):
                raise ValueError("Invalid AGENT_ACP_ENV entry")
            if self.agent_acp_backend == "agy_stdio":
                if self.agent_acp_elicitation_form:
                    # AGY 1.5.27 不广告 elicitation/form 能力：开启就是误导运行期。
                    raise ValueError("agy_stdio does not support AGENT_ACP_ELICITATION_FORM")
                if "\x00" in self.agent_acp_model or "\x00" in self.agent_acp_agent:
                    # AGENT_ACP_AGENT 最终进 subprocess argv：NUL 无法传给 execve。
                    raise ValueError("AGENT_ACP_MODEL / AGENT_ACP_AGENT must not contain NUL")
                return self
            if self.agent_acp_model or self.agent_acp_agent:
                raise ValueError("AGENT_ACP_MODEL / AGENT_ACP_AGENT require AGENT_ACP_BACKEND=agy_stdio")
            return self
        if (self.agent_acp_argv or self.agent_acp_env or self.agent_acp_elicitation_form
                or self.agent_acp_model or self.agent_acp_agent):
            raise ValueError("ACP stdio options require AGENT_ACP_BACKEND=standard_stdio or agy_stdio")
        path = "/acp"
        try:
            url = urlsplit(self.agent_acp_url)
            if (url.scheme not in {"ws", "wss"} or not url.hostname or url.path != path
                    or url.username is not None or url.port == 0
                    or any(c in "?#" or c.isspace() or ord(c) < 32 for c in self.agent_acp_url)
                    or url.scheme == "ws" and url.hostname not in {"localhost", "127.0.0.1", "::1"}):
                raise ValueError
        except ValueError:
            raise ValueError(f"AGENT_ACP_URL must be a ws(s) endpoint ending in {path}; non-loopback requires wss") from None
        if not Path(self.agent_acp_cwd).is_absolute() or "\x00" in self.agent_acp_cwd:
            raise ValueError("AGENT_ACP_CWD must be an absolute Agent path")
        bearer = self.agent_acp_bearer.get_secret_value()
        if (
            (bearer and not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", bearer))
            or (url.hostname not in {"localhost", "127.0.0.1", "::1"} and not bearer)
        ):
            raise ValueError("AGENT_ACP_BEARER must be a valid bearer for a remote standard Agent")
        return self


def resolve_aux_model(cfg: Config | None = None) -> str:
    """读取内部辅助轻量模型标识：优先 AGENT_AUX_MODEL，缺省回退旧键 AGENT_MEMORY_EXTRACT_MODEL。"""
    target = plugin_config if cfg is None else cfg
    primary = str(getattr(target, "agent_aux_model", "") or "").strip()
    if primary:
        return primary
    return str(getattr(target, "agent_memory_extract_model", "") or "").strip()


plugin_config = get_plugin_config(Config)


def acp_backend(settings=None) -> str:
    backend = getattr(plugin_config if settings is None else settings, "agent_acp_backend", None)
    if backend not in ("standard", "standard_stdio", "agy_stdio"):
        raise ValueError("AGENT_ACP_BACKEND must be standard, standard_stdio or agy_stdio")
    return backend


def section_reply_enabled(settings=None) -> bool:
    return acp_backend(settings) in ("standard", "standard_stdio", "agy_stdio")



# resolve_custom_dir 的兜底 WARN 按形态每进程去重：调用方高频读取，不能逐次刷屏。
_resolve_warned: set[str] = set()


def _resolve_warn_once(kind: str, text: str) -> None:
    if kind in _resolve_warned:
        return
    _resolve_warned.add(kind)
    from nonebot import logger

    logger.warning(text)


def resolve_custom_dir() -> "Path | None":
    """解析定制定居目录；显式目录优先，否则使用 localstore 插件数据目录。

    返回 None 表示不可用，调用方回退内置行为。兜底 WARN 每进程每形态只打一次。
    """

    raw = (plugin_config.agent_custom_dir or "").strip()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_dir():
            _resolve_warn_once(
                "custom_dir_missing",
                f"[ACP] AGENT_PLUGIN_CUSTOM_DIR 指向的目录不可用: {path};"
                "定制功能(规则/群档案/媒体配置等)将回退内置默认",
            )
        return path
    try:
        import nonebot_plugin_localstore as store

        try:
            return store.get_plugin_data_dir()
        except Exception:
            # 单测/脚本直 import 时没有插件调用栈，按插件名解析同一默认目录。
            path = store.get_data_dir(PLUGIN_MODULE_NAME)
            _resolve_warn_once(
                "localstore_by_name",
                f"[ACP] localstore 调用栈识别失败,定制目录按名解析为 {path}"
                "(不吃 localstore_plugin_data_dir 重映射);插件正常加载时不应出现本警告",
            )
            return path
    except Exception:
        _resolve_warn_once(
            "localstore_missing",
            "[ACP] localstore 不可用且未配置 AGENT_PLUGIN_CUSTOM_DIR:"
            "定制功能全部回退内置默认(不产生任何定制文件)",
        )
        return None
