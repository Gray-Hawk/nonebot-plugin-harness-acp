"""上游故障／限额群聊熔断器与显式主人告警。

只在进程内存维护运行态熔断标志（重启自然恢复）：
- 命中结构性故障／认证／限额／协议端进程异常时，关闭全部群聊激活，保留私聊激活。
- 临时繁忙、限流（非配额耗尽）与单次网络超时不触发熔断，维持原静默策略。
- 告警与报错原文严格只送达 user_lists.yaml 中显式配置的 master_users，绝不回退 admin_users。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
import time

from nonebot import logger

from . import platform_compat, qqtpc_api
from .approvals import _send_adapter
from .misc_config import startup_command_prefix
from .session import composite_target_ids
from .user_lists import load_user_lists

# 明确属于配额／计费／账号／鉴权故障的强信号（优先级高于 429 临时限流排除）。
_HARD_FAULT_PATTERNS = (
    re.compile(
        r"(?i)\b(?:"
        r"insufficient[_ ]quota|quota[_ ]exceeded|billing|credit[_ ]balance|out of credits|"
        r"payment[_ ]required|account[_ ]suspended|account[_ ]disabled|account[_ ]banned|"
        r"invalid[_ ]api[_ ]key|authentication[_ ]failed|unauthorized|permission[_ ]denied|"
        r"forbidden|model[_ ]not[_ ]found|invalid[_ ]request[_ ]error|context[_ ]length[_ ]exceeded"
        r")\b"
    ),
    # 明确 HTTP 4xx 故障码（排除 429 请求过多，429 仅在命中上方配额关键词时才算故障）
    re.compile(r"(?i)(?:\bhttp\b[^0-9]{0,8}|\bstatus(?:[_ ]code)?\b[^0-9]{0,8}|\bcode\s*=\s*)(?:400|401|402|403|404|422)\b"),
    # 协议端子进程启动／拉起 worker 失败（例如二进制热更新悬空后自愈仍失败）
    re.compile(r"(?i)(?:starting worker|fork/exec|no such file or directory|cannot start|无法启动)"),
)

# 明确属于服务端临时繁忙、请求过多或单次超时的排除信号（不触发熔断）。
_TRANSIENT_PATTERNS = (
    re.compile(
        r"(?i)\b(?:"
        r"rate[_ ]limit|too many requests|throttl\w*|"
        r"server[_ ]busy|service[_ ]unavailable|overloaded|temporarily[_ ]unavailable|"
        r"bad[_ ]gateway|gateway[_ ]timeout|try again later|high demand|capacity|"
        r"timed[_ ]out|timeout|acptimeout|deadline[_ ]exceeded"
        r")\b"
    ),
    re.compile(r"(?i)(?:\bhttp\b[^0-9]{0,8}|\bstatus(?:[_ ]code)?\b[^0-9]{0,8}|\bcode\s*=\s*)(?:429|502|503|504|529)\b"),
    re.compile(r"超时|繁忙|限流|请求过多"),
)

# 会触发熔断的错误码集合（4xx 故障排除 429；ACP 内部／协议错误排除 -32800 取消）。
_HARD_FAULT_CODES = frozenset({400, 401, 402, 403, 404, 422, -32600, -32601, -32603})
_TRANSIENT_CODES = frozenset({408, 429, 502, 503, 504, 529, -32800})

_MAX_DETAIL_CHARS = 400
# 对端仅返回无错误码、无细节的 stopReason="error"（CandidateFailed(None)）时，
# 窗口内连续出现达到阈值即视为持续性上游故障触发熔断，避免单次瞬时抖动误关群聊。
OPAQUE_UPSTREAM_ERROR_DETAIL = "ACP foreground work failed"
OPAQUE_FAULT_STREAK_THRESHOLD = 2
OPAQUE_FAULT_WINDOW_SEC = 120.0


def is_opaque_upstream_failure(code: int | None, detail: str) -> bool:
    """判定是否为对端隐藏具体错误码与文案的无细节上游执行失败。"""
    return code is None and (detail or "").strip() == OPAQUE_UPSTREAM_ERROR_DETAIL


def is_circuit_breaking_fault(code: int | None, detail: str) -> bool:
    """判定一次 transport_error 是否属于应触发群聊熔断的结构性故障／限额错误。

    判定顺序：
    1. 命中配额／计费／鉴权／4xx（非 429）／进程启动失败强信号 → True。
    2. 命中临时繁忙／请求过多（429）／502-504／529／超时信号或临时错误码 → False。
    3. 其余落入已知故障码（如 ACP -32603、-32601、400-404、422）→ True。
    4. 未知或空细节保守返回 False，避免短暂网络抖动误关全群。
    """
    text = (detail or "").strip()
    if code == -32800:
        return False
    # 1. 配额／计费／鉴权／worker 启动故障优先识别（即使外层状态码写成 429 或 -32603）。
    for pat in _HARD_FAULT_PATTERNS:
        if pat.search(text):
            return True
    # 2. 排除临时繁忙、普通 429 限流、502/503/504/529 与单次超时（即便被包成 -32603）。
    if code in _TRANSIENT_CODES:
        return False
    for pat in _TRANSIENT_PATTERNS:
        if pat.search(text):
            return False
    # 3. 明确故障错误码（如未匹配临时文案的 ACP -32603/-32601 或 HTTP 4xx）。
    if code in _HARD_FAULT_CODES:
        return True
    return False


@dataclass
class FaultSnapshot:
    tripped: bool
    tripped_at: float
    error_code: int | None
    error_detail: str
    source_adapter: str
    source_group_id: str | None


class GroupFaultBreaker:
    """单进程内存态群聊故障熔断器（重启自然重置）。"""

    def __init__(self) -> None:
        self._tripped: bool = False
        self._tripped_at: float = 0.0
        self._error_code: int | None = None
        self._error_detail: str = ""
        self._source_adapter: str = ""
        self._source_group_id: str | None = None
        self._opaque_fail_count: int = 0
        self._opaque_fail_at: float = 0.0

    def is_tripped(self) -> bool:
        return self._tripped

    def record_opaque_failure(self, *, now: float | None = None) -> bool:
        """记录一次无细节上游执行失败；在时间窗口内连续达到阈值时返回 True。"""
        ts = time.monotonic() if now is None else float(now)
        if self._opaque_fail_at > 0.0 and (ts - self._opaque_fail_at) > OPAQUE_FAULT_WINDOW_SEC:
            self._opaque_fail_count = 0
        self._opaque_fail_count += 1
        self._opaque_fail_at = ts
        return self._opaque_fail_count >= OPAQUE_FAULT_STREAK_THRESHOLD

    def note_success(self) -> None:
        """任一轮正常完成后清零连续无细节失败计数（不解除已触发的熔断态）。"""
        self._opaque_fail_count = 0
        self._opaque_fail_at = 0.0

    def snapshot(self) -> FaultSnapshot:
        return FaultSnapshot(
            tripped=self._tripped,
            tripped_at=self._tripped_at,
            error_code=self._error_code,
            error_detail=self._error_detail,
            source_adapter=self._source_adapter,
            source_group_id=self._source_group_id,
        )

    def trip(
        self,
        *,
        adapter_name: str,
        group_id: str | None,
        error_code: int | None,
        error_detail: str,
    ) -> bool:
        """进入或刷新熔断态；返回 True 表示本次由正常首次跃迁到熔断。"""
        first_trip = not self._tripped
        self._tripped = True
        if first_trip:
            self._tripped_at = time.time()
        self._error_code = error_code
        self._error_detail = (error_detail or "").strip()[:_MAX_DETAIL_CHARS]
        self._source_adapter = str(adapter_name or "")
        self._source_group_id = str(group_id) if group_id else None
        return first_trip

    def reset(self) -> bool:
        """解除熔断态；原本处于熔断时返回 True，原本正常返回 False。"""
        self._opaque_fail_count = 0
        self._opaque_fail_at = 0.0
        if not self._tripped:
            return False
        self._tripped = False
        self._tripped_at = 0.0
        self._error_code = None
        self._error_detail = ""
        self._source_adapter = ""
        self._source_group_id = None
        return True

    def status_summary(self) -> str:
        if not self._tripped:
            return "normal"
        ts_str = (
            datetime.fromtimestamp(self._tripped_at).strftime("%Y-%m-%d %H:%M:%S")
            if self._tripped_at > 0
            else "unknown"
        )
        src = f"group:{self._source_group_id}" if self._source_group_id else "private"
        code_part = f"code={self._error_code} " if self._error_code is not None else ""
        detail_preview = self._error_detail[:120] if self._error_detail else "(no detail)"
        return f"TRIPPED since {ts_str} ({src}, {code_part}{detail_preview})"


group_fault_breaker = GroupFaultBreaker()


def format_error_brief(error_code: int | None, error_detail: str) -> str:
    detail = (error_detail or "").strip()[:_MAX_DETAIL_CHARS]
    if error_code is not None and detail:
        return f"code={error_code}: {detail}"
    if detail:
        return detail
    if error_code is not None:
        return f"code={error_code}"
    return "未知上游故障"


def _resume_groups_cmd() -> str:
    prefix = startup_command_prefix()
    return f"/{prefix} resume-groups" if prefix else "/resume-groups"


def format_group_fault_alert(*, group_id: str | None, error_code: int | None, error_detail: str) -> str:
    src = f"群 {group_id}" if group_id else "群聊"
    cmd = _resume_groups_cmd()
    return (
        f"【故障熔断告警】{src}触发上游故障，已自动关闭全部群聊激活"
        f"（私聊保持可用；私聊跑通一轮或执行 {cmd} 可恢复）\n"
        f"报错原文：{format_error_brief(error_code, error_detail)}"
    )


def format_private_fault_reply(*, first_trip: bool, error_code: int | None, error_detail: str) -> str:
    cmd = _resume_groups_cmd()
    header = (
        f"【上游故障】已自动关闭全部群聊激活（私聊跑通一轮或执行 {cmd} 可恢复）"
        if first_trip
        else "【上游故障】当前群聊激活处于熔断关闭状态"
    )
    return f"{header}\n报错原文：{format_error_brief(error_code, error_detail)}"


def explicit_master_ids(adapter_name: str) -> list[str]:
    """仅返回 user_lists.yaml 显式 master_users 在当前会话域下的裸用户 ID，不回退 admin_users。"""
    masters = load_user_lists().master_users
    if not masters:
        return []
    return composite_target_ids(set(masters), adapter_name)


async def notify_masters_fault(
    *,
    bot,
    adapter_name: str,
    group_id: str | None,
    error_code: int | None,
    error_detail: str,
) -> int:
    """群聊首次触发熔断时，主动私聊显式 master_users 发送脱敏报错原文。"""
    masters = explicit_master_ids(adapter_name)
    if not masters:
        logger.warning("[ACP fault] 触发群聊熔断，但未配置显式 master_users，跳过主人私聊告警")
        return 0
    send_adapter = _send_adapter(bot, adapter_name)
    if not platform_compat.capabilities(send_adapter).approval_notify:
        logger.info(f"[ACP fault] 适配器 {send_adapter} 无私聊主动通知能力，跳过主人告警")
        return 0
    text = format_group_fault_alert(
        group_id=group_id,
        error_code=error_code,
        error_detail=error_detail,
    )
    sent = 0
    for uid in masters:
        try:
            await qqtpc_api.send_private_text(
                bot, adapter_name=send_adapter, user_id=uid, text=text
            )
            sent += 1
        except Exception as exc:
            logger.warning(f"[ACP fault] 主人故障告警发送失败 master={uid}: {exc}")
    return sent
