"""Validate optional controls and bind them to reply decisions within a turn.

Only controls from matched, live ACP receipts can enter a request's queue.
No process-wide registry, persistence, replay, or side effects at tool time.

控制字段经 bind_control 合并到决策字典并随私有键记录绑定状态；控制意图不持久化、不在工具调用时执行副作用。
"""

from __future__ import annotations

import json
import threading
from collections import deque
from typing import Any

from .decision_contract import parse_reply_to

# not_final 随控制登记，但不是发送后副作用；bind_control 将其复制到 decision，
# 由发送成功后的 ACP relay 按当前 admission 能力处理。
CONTROL_FIELDS: tuple[str, ...] = (
    "reply_to",
    "should_exit_active",
    "pin_anchor",
    "release_anchor",
    "answer_anchor",
    "anchor_merge",
)
CONTROL_BOOL_FIELDS: tuple[str, ...] = ("should_exit_active", "pin_anchor")
CONTROL_STR_FIELDS: tuple[str, ...] = ("reply_to", "release_anchor", "answer_anchor", "anchor_merge")

# 任务锚控制字段：任务锚总开关关闭时，工具与消费点都不接受/不执行这四项，
# 其余控制（reply_to / should_exit_active）照常。
ANCHOR_CONTROL_FIELDS: tuple[str, ...] = (
    "pin_anchor",
    "release_anchor",
    "answer_anchor",
    "anchor_merge",
)

# Name of the MCP control registration tool.
CONTROL_TOOL_NAME = "submit_control"

# AGY／标准 MCP 的统一入口工具名：控制工具经它转发，工具名在 rawInput.ToolName 里。
MCP_ENTRY_TOOL_NAME = "call_mcp_tool"

# 队列上限：控制只是增强，积压就丢最旧的（丢控制不丢正文）。
MAX_PENDING_CONTROLS = 8


class ControlIntentError(ValueError):
    """要登记的控制不合法：调用方按“控制丢失”处理，正文照发。"""


def build_control(
    *,
    reply_to: Any = None,
    should_exit_active: Any = None,
    pin_anchor: Any = None,
    release_anchor: Any = None,
    answer_anchor: Any = None,
    anchor_merge: Any = None,
    not_final: Any = None,
) -> dict[str, Any]:
    """把一次工具调用的入参收敛成一份控制（只保留真正给了值的字段）。

    - 布尔字段只接受 bool；false 等于缺省，不登记（避免空控制占掉一份正文的配额）；
    - 字符串字段去空白后为空即不登记；
    - reply_to 只接受 `m:<正整数>`（与信封同一份判定），别的形态直接拒——
      引用挂不上是可以接受的降级，但把裸数字/QQ id 当 m 号发出去不行。
    """
    control: dict[str, Any] = {}
    if reply_to not in (None, ""):
        if not isinstance(reply_to, str) or parse_reply_to(reply_to) is None:
            raise ControlIntentError("reply_to 只接受本会话消息编号 `m:<正整数>`")
        control["reply_to"] = reply_to
    for name, value in (
        ("should_exit_active", should_exit_active),
        ("pin_anchor", pin_anchor),
        ("not_final", not_final),
    ):
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ControlIntentError(f"{name} 必须是布尔值")
        if value:
            control[name] = True
    for name, value in (
        ("release_anchor", release_anchor),
        ("answer_anchor", answer_anchor),
        ("anchor_merge", anchor_merge),
    ):
        if value is None:
            continue
        if isinstance(value, bool):
            # 旧信封容忍 true 视同 "all"；控制工具只收字符串，别把布尔悄悄翻译。
            raise ControlIntentError(f"{name} 必须是字符串（user_id 或 \"all\"）")
        text = str(value).strip()
        if text:
            control[name] = text
    return control


def task_anchor_enabled() -> bool:
    """任务锚总开关（chat_config.yaml: task_anchor_enabled，缺省 True）。

    工具侧与 handler 消费点共用同一读取口径：每次现读配置快照，手动重载后生效。
    """
    from .chat_config import load_chat_config

    return load_chat_config().task_anchor_enabled


def drop_anchor_fields(control: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """关闭任务锚时从一份控制里剔除锚字段（工具登记用：字段直接不进入队列）。

    返回（保留的控制, 被丢弃的锚字段名）。没有锚字段时原样返回，不做无谓复制。
    """
    dropped = [name for name in ANCHOR_CONTROL_FIELDS if control.get(name)]
    if not dropped:
        return control, []
    return {name: value for name, value in control.items() if name not in ANCHOR_CONTROL_FIELDS}, dropped


def neutralize_anchor_fields(control: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """关闭任务锚时把已消费控制里的锚字段置回缺省（handler 消费用）。

    与 ``drop_anchor_fields`` 的区别：这里保留 ``resolve_control`` 的完整六字段形状
    （缺键会让下游 ``ctl["pin_anchor"]`` 直接 KeyError），只把四个锚字段还原成
    False／空串——后续锚分支自然全部短路，其余控制值一个不动。
    """
    dropped = [name for name in ANCHOR_CONTROL_FIELDS if control.get(name)]
    if not dropped:
        return control, []
    cleaned = dict(control)
    for name in ANCHOR_CONTROL_FIELDS:
        if name in cleaned:
            cleaned[name] = False if name in CONTROL_BOOL_FIELDS else ""
    return cleaned, dropped


class ControlQueue:
    """按会话键维护的简单 FIFO；只登记、只按决策顺序弹出。

    键的 adapter 段按业务会话域归一（``make_inflight_key`` 同口径）：
    OneBot/Milky/icqq 共用同一个 ``qqtpc`` 队列，协议切换不会漏掉或错配控制。
    """
    def __init__(self, *, max_pending: int = MAX_PENDING_CONTROLS) -> None:
        self._queues: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self.max_pending = max_pending

    @staticmethod
    def _key(key: tuple[str, str]) -> tuple[str, str]:
        from .session import session_domain

        adapter, scope = key
        return (session_domain(adapter), scope)

    def register(self, key: tuple[str, str], control: dict[str, Any]) -> int:
        """登记一份控制，返回登记后队列深度。空控制不占位。"""
        if not control:
            return self.pending(key)
        key = self._key(key)
        with self._lock:
            queue = self._queues.setdefault(key, deque())
            if len(queue) >= self.max_pending:
                queue.popleft()
            queue.append(dict(control))
            return len(queue)

    def pop(self, key: tuple[str, str]) -> dict[str, Any] | None:
        key = self._key(key)
        with self._lock:
            queue = self._queues.get(key)
            if not queue:
                return None
            control = queue.popleft()
            if not queue:
                self._queues.pop(key, None)
            return control

    def pending(self, key: tuple[str, str]) -> int:
        key = self._key(key)
        with self._lock:
            queue = self._queues.get(key)
            return len(queue) if queue else 0

    def discard(self, key: tuple[str, str]) -> int:
        """丢弃该会话剩余控制（一轮结束时的收尾）：不跨轮误配给下一份正文。"""
        key = self._key(key)
        with self._lock:
            queue = self._queues.pop(key, None)
            return len(queue) if queue else 0


def bind_control(
    decision: Any, key: tuple[str, str], *, queue: ControlQueue
) -> dict[str, Any] | None:
    """给一份决策配控制：一份决策弹一份控制，空 body 同样占一份。

    只挂私有键，计划器与流式折叠的比较口径不受影响。已经配过的决策（同一批里
    即时发送与终态各过一次）不再弹第二份。返回该决策绑到的控制（可能为 None）。
    """
    if not isinstance(decision, dict) or decision.get("_control_bound"):
        return decision.get("_control") if isinstance(decision, dict) else None
    decision["_control_bound"] = True
    control = queue.pop(key)
    if control:
        decision["_control"] = control
        if control.get("not_final"):
            # Only this reply carries the flag; post-delivery ACP relay consumes it.
            decision["not_final"] = True
    return control


def resolve_control(decision: Any) -> dict[str, Any]:
    """决策最终生效的控制：只有 ``submit_control`` 登记值，没有就走缺省。

    纯文本正文退役了旧控制信封行：正文里不再有任何控制字段，决策只可能通过
    工具登记拿到控制。返回值恒含全部六个字段（字符串 ""、布尔 False）。
    """
    effective: dict[str, Any] = {}
    control = (decision or {}).get("_control") if isinstance(decision, dict) else None
    control = control if isinstance(control, dict) else {}
    for name in CONTROL_FIELDS:
        default: Any = False if name in CONTROL_BOOL_FIELDS else ""
        effective[name] = control.get(name) or default
    return effective


def control_value(decision: Any, name: str) -> Any:
    """单字段便捷读：`control_value(decision, "reply_to")`。"""
    return resolve_control(decision)[name]


def is_control_tool_payload(payload: Any) -> bool:
    """工具事件是否属于控制工具（submit_control）。

    上游的工具名可能带 MCP 前缀（namespace/`__` 分隔），所以按末段比对；
    控制工具不是工作工具，绝不参与封批。

    AGY 的真机形态是统一入口 ``call_mcp_tool`` + ``rawInput.ToolName``；回执帧也
    可能在 ``rawOutput``（JSON 字符串或 dict）里复用同一三元组，两种都认，否则回执
    既看不到起点也配不上终点。``ToolName`` 只在**没有工具名**或工具名就是 MCP 统一
    入口时才有意义：``name=read_file`` 的 ``rawOutput`` 里碰巧出现 ``submit_control``
    字样（例如读到的工具清单）不是控制回执。来源隔离不在这里做：真正放行仍由适配器
    按本 NB server 名 + 工具白名单 + 本会话活凭据判定（``_auto_allowed_mcp``）。
    """
    if not isinstance(payload, dict):
        return False
    raw = payload.get("tool") or payload.get("name") or payload.get("title") or ""
    name = str(raw).strip().replace(":", "__").replace(".", "__").split("__")[-1]
    if name == CONTROL_TOOL_NAME:
        return True
    if name not in ("", MCP_ENTRY_TOOL_NAME):
        return False
    if _tool_name_matches(_as_payload(payload.get("rawInput"))):
        return True
    return _tool_name_matches(_as_payload(payload.get("rawOutput")))


def _as_payload(value: Any) -> Any:
    """``rawOutput`` 可能是 JSON 字符串（真机 AGY 就是），只做一次解码。"""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _tool_name_matches(payload: Any) -> bool:
    return isinstance(payload, dict) and str(payload.get("ToolName") or "") == CONTROL_TOOL_NAME
