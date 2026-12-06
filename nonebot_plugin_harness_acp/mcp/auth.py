"""MCP 鉴权 + 工具上下文校验。

三个层次:
  1. HTTP 层身份:resolve_caller_scope(authorization) —— 认不出就是 401(见 mcp/server.py)
  2. 工具层范围:caller_scope_from_request() + assert_scope_allows(...)
  3. 工具层上下文:validate_push_context(...)(活跃 session + BotRegistry 路由)

第 1、2 层用的是同一个函数:单上游下身份不需要独立的 token 表,呈上全局 key 即对所有
群同权(uniform),未配置 key 即 dev 开发模式(见 core/routing.py 的 CallerScope)。
"""

from __future__ import annotations

from nonebot import logger

from ..core import user_lists
from ..core.active_session import ActiveSessionManager
from ..core.bot_registry import BotRegistry
from ..core.routing import CallerScope, _parse_bearer, resolve_caller_scope
from ..core.session import ACP_MCP_TOKEN_PREFIX, session_manager


class PushContextError(Exception):
    """工具上下文不满足(含越权),应映射成 422。"""


def resolve_mcp_scope(authorization: str | None, *, setup=False, closing_transport=False) -> CallerScope | None:
    token = _parse_bearer(authorization)
    if token and token.startswith(ACP_MCP_TOKEN_PREFIX):
        credential = session_manager.resolve_acp_mcp(token, closing_transport=closing_transport)
        if credential is not None and (setup or credential.session_id is not None):
            return CallerScope('acp-session', credential)
        return None  # A revoked session credential is never a legacy/dev caller.
    return resolve_caller_scope(authorization)


def caller_scope_from_request() -> CallerScope | None:
    """从**当前**这一次 MCP 请求解析调用方范围。None = 认不出 → 拒。

    走 FastMCP 的 get_http_headers 而不是自己在 ASGI 中间件里放 ContextVar:
    stateful streamable HTTP 的工具体跑在 session 创建时 spawn 的 server task 里,
    ContextVar 会被钉死在建 session 那一次请求的 token 上(实测),后续换 token 调用
    读到的仍是旧值 —— 而把取不到当成"不限"就是静默不设防。get_http_headers 读的是
    MCP SDK 逐消息挂载的 request_context,才是当前这一次调用的头。
    """
    try:
        from fastmcp.server.dependencies import get_http_headers

        # get_http_headers 默认剔除 authorization,必须显式 include。
        headers = get_http_headers(include={"authorization"})
    except Exception:  # pragma: no cover - 没有 HTTP 上下文(直调 impl 的单测)
        return None
    return resolve_mcp_scope(headers.get("authorization"))


def scope_refusal(adapter: str, group_id: str, scope: CallerScope | None) -> str | None:
    """判定范围;放行返回 None,拒绝返回**给调用方看的**一句话(并留 bot 侧 WARNING)。

    工具实现优先用这个而不是 assert_scope_allows:FastMCP 对**任何**从工具体里抛出的异常
    都走 logger.exception(ToolError 也是 FastMCPError,同样落进那一支),于是每次越权都会在
    bot 日志里刷一大段 traceback —— 而越权是预期内的正常判定结果,不是崩溃。
    """
    if scope is not None and scope.allows(adapter, group_id):
        return None
    # 拒绝必须留痕:否则现场症状是"bot 偶尔不吭声、只有某个群不行",极难查。
    if scope is not None:
        return _known_scope_refusal('group chat', adapter, group_id, scope)
    logger.warning(f"[ACP MCP] 拒绝未识别调用方读取群聊 ({adapter}, {group_id}) —— caller: unresolved")
    return (
        f"not authorized for ({adapter}, {group_id}): the bridge could not identify this caller's endpoint. "
        "This is a configuration boundary, not a transient failure — do not retry. "
        "If it should be allowed, the operator has to configure AGENT_API_KEY on the "
        "bot side so this caller authenticates."
    )


def _known_scope_refusal(chat: str, adapter: str, target: str, scope: CallerScope) -> str:
    reason = 'outside the authenticated ACP session scope (adapter or chat target mismatch)'
    logger.warning(f'[ACP MCP] {reason} —— caller: {scope.describe()}')
    return (f'not authorized for {chat} ({adapter}, {target}): {reason}. '
            'Use the adapter and target of the current session.')


def private_scope_refusal(adapter: str, user_id: str, scope: CallerScope | None) -> str | None:
    """放行已识别且有权访问该私聊的调用方，否则返回拒绝原因。"""
    if scope is not None:
        if scope.allows_chat(adapter, user_id=user_id):
            return None
        return _known_scope_refusal('private chat', adapter, user_id, scope)
    logger.warning(
        f"[ACP MCP] 拒绝未识别调用方读取私聊 ({adapter}, {user_id}) —— caller: unresolved"
    )
    return (
        f"not authorized for private chat ({adapter}, {user_id}): the bridge could not "
        "identify this caller's endpoint. This is a configuration boundary, not a transient "
        "failure — do not retry. If it should be allowed, the operator has to configure "
        "AGENT_API_KEY on the bot side so this caller authenticates."
    )


def assert_scope_allows(adapter: str, group_id: str, scope: CallerScope | None) -> None:
    """scope_refusal 的抛异常版本,供已经把错误折进返回值的调用点使用
    (push_message 的 validate_push_context 链)。

    Raises:
        PushContextError: 目标群不在该调用方范围内。
    """
    refusal = scope_refusal(adapter, group_id, scope)
    if refusal is not None:
        raise PushContextError(refusal)


def validate_push_context(
    *,
    adapter: str,
    group_id: str | None = None,
    user_id: str | None = None,
    active_sessions: ActiveSessionManager,
    bot_registry: BotRegistry,
    now_ms: int,
    scope: CallerScope | None,
) -> None:
    """守卫 push_message MCP 工具调用的前置上下文。

    群私双路,互斥二选一(schema 的 model_validator 已挡,这里再兜一层防直调):
      - 群侧(行为不变):必须存在 (adapter, group_id) 的活跃 reactive session,
        且 BotRegistry 有对应路由(target+bot_self_id);范围校验照旧排在最前,
        否则越权调用方能通过报错差异探知别的群有没有活跃会话。
      - 私侧(无窗体系):不验窗;registry 不硬要求——无 entry 由 impl 侧走
        “registry 优先、无 entry 合成兜底”单路径。闸只有两个:调用方身份
        可识别(防匿名端点;群侧的范围标签模型不覆盖私聊目标)
        + 私聊主动下行白名单(user_lists.yaml 的 private_allow,
        未配置回落管理员集合)。

    Raises:
        PushContextError: 任一前置不满足;调用方映射 HTTP 422。
    """
    if (group_id is None) == (user_id is None):
        raise PushContextError("exactly one of group_id / user_id must be given")
    if user_id is not None:
        if (refusal := private_scope_refusal(adapter, user_id, scope)) is not None:
            raise PushContextError(refusal)
        if not user_lists.private_allowed(adapter, user_id):
            raise PushContextError(
                f"目标不在私聊主动下行白名单(user_lists.yaml 的 private_allow 或管理员集合): {user_id}"
            )
        return
    if group_id is None:  # pragma: no cover - 由上方互斥校验保证,这里是类型收窄
        raise PushContextError("exactly one of group_id / user_id must be given")
    assert_scope_allows(adapter, group_id, scope)
    if not active_sessions.is_alive_for_trigger(adapter, group_id, now_ms):
        raise PushContextError(f"no active reactive session for ({adapter}, {group_id})")
    if bot_registry.get(adapter, "group", group_id) is None:
        raise PushContextError(f"unknown target ({adapter}, {group_id}) — wait for next group message to repopulate")
