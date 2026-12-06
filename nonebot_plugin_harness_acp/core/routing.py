"""单个 ACP 接入点的反向 MCP 鉴权。

本部署统一所有会话(私聊与全部群聊)走默认接入点;需要多上游隔离时部署多实例,
不在插件内按群路由 —— 按群接不同上游会把会话、记忆与反向权限边界混在一起。

本模块仅解析内嵌 MCP 入站鉴权；ACP 对话和记忆独立于全局 MCP 入站 key。
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..config import plugin_config

if TYPE_CHECKING:
    from .session import ACPMcpCredential

# --- 反向通道:调用方范围 -------------------------------------------------
#
# 单上游后反向通道只有一个调用方(默认接入点的 agent),一把全局 key。范围模型退化为
# 两态:dev(未配置任何 key,维持“未配置即不校验”的开发模式)与 uniform(全局 key,
# 对所有群同权)。不再有 per-group 隔离:需要隔离时部署多实例。

_KIND_DEV = "dev"
_KIND_UNIFORM = "uniform"


@dataclass(frozen=True)
class CallerScope:
    """一个反向通道调用方能操作的群范围。

    单上游下没有 per-group 隔离:持有全局 key 即对所有群同权(uniform);
    未配置任何 key 时维持开发模式(dev)。两者 allows() 均恒真,区别只在自述与
    日志语义。全局凭据由插件进程的 AGENT_API_KEY 配置。
    """

    kind: str
    acp: ACPMcpCredential | None = field(default=None, repr=False)

    @property
    def acp_session_id(self) -> str | None:
        return self.acp.session_id if self.acp is not None else None

    @classmethod
    def dev(cls) -> "CallerScope":
        """开发模式(未配置任何 key)。直调 impl 的单测也用它。"""
        return cls(kind=_KIND_DEV)

    @classmethod
    def uniform(cls) -> "CallerScope":
        """全局 key 认证通过:对所有群同权。"""
        return cls(kind=_KIND_UNIFORM)

    def allows(self, adapter: str, group_id: str) -> bool:
        return self.allows_chat(adapter, group_id=group_id)

    def allows_chat(self, adapter: str, *, group_id: str | None = None, user_id: str | None = None) -> bool:
        if self.acp is None:
            return True
        from .session import session_domain
        bound_adapter, private, bound_user, bound_group = self.acp.route
        return (session_domain(adapter) == session_domain(bound_adapter)
                and (user_id == bound_user and group_id is None if private
                     else group_id == bound_group and group_id is not None))

    def describe(self) -> str:
        """给**日志**用的自述。**不含 token 本身。**"""
        if self.kind == _KIND_DEV:
            return "dev-mode(未配置任何 key)"
        if self.acp is not None:
            return "ACP session credential"
        return "uniform(全局 key,对所有群同权)"

def _parse_bearer(authorization_header: str | None) -> str | None:
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    # 容忍尾部空白:客户端偶有意外空格。
    return parts[1].strip() or None


def resolve_caller_scope(authorization_header: str | None) -> CallerScope | None:
    """认出反向通道调用方并给出它的范围。

    返回 None = 认不出,调用方必须拒(HTTP 层 401 / 工具层拒绝)。**不得回落成"不限"。**
    单上游:全局 key 匹配即 uniform;未配置 key 即 dev(开发模式)。
    """
    global_key = plugin_config.agent_api_key
    if not global_key:
        return CallerScope.dev()
    token = _parse_bearer(authorization_header)
    if token is None:
        return None
    if hmac.compare_digest(token, global_key):
        return CallerScope.uniform()
    return None
