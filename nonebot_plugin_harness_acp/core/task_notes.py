"""NB 端登记与消费的插件提示便签。

插件在检测到格式/标点等问题时写入这里，下一轮构造回合上下文时弹出并注入通知区
（协商到 turnContext v1 时走扩展，否则追加独立标准文本块）；不打断当前回合。

Key 与 inflight 同形(构造统一走 core/inflight.make_inflight_key):
(adapter, "group:<id>" / "private:<id>")。

后台运行态由 `get_background_tasks` 只读查询现役登记库。这里仅保留插件提示便签。
"""

from __future__ import annotations

import time
from collections.abc import Collection

# 任务锚纠错便签:任务锚总开关(task_anchor_enabled)关闭时,这两类便签不再随下一轮
# 组装进 user content——关闭后不继续教模型用锚。开启时原样弹出,其他种类不受影响。
ANCHOR_NOTE_KINDS = frozenset({"anchor-merge-invalid", "answer-anchor-invalid"})

# scope_key -> [(提示种类, 提示便签), ...](FIFO,下一轮一次性弹出)
_plugin_notes: dict[tuple[str, str], list[tuple[str, str]]] = {}
# (scope_key, 提示种类) -> 上次提示时间戳(同类提示 24h 内不重复,防提醒通胀)
_hint_marks: dict[tuple[tuple[str, str], str], float] = {}

_HINT_COOLDOWN_SEC = 24 * 3600

# 内存兜底(本部署补丁):_hint_marks 是纯内存态只增不减,长跑缓慢泄漏。
# 淘汰时长刻意远超实用冷却,只作内存边界,不改变去重语义。
_HINT_MARK_KEEP_SEC = 7 * 24 * 3600
_TABLE_MAX = 512


def _sweep_expired(table: dict, cutoff: float, *, ts_of) -> None:
    """淘汰 ts 早于 cutoff 的条目;仍超容量再按 ts 从旧到新削到半容量。"""
    if len(table) <= _TABLE_MAX:
        return
    dead = [k for k, v in table.items() if ts_of(v) < cutoff]
    if len(table) - len(dead) > _TABLE_MAX:
        rest = sorted((k for k in table if k not in dead), key=lambda k: ts_of(table[k]))
        dead += rest[: len(table) - len(dead) - _TABLE_MAX // 2]
    for k in dead:
        table.pop(k, None)


def push_plugin_note(key: tuple[str, str], kind: str, text: str, cooldown_sec: float = _HINT_COOLDOWN_SEC) -> bool:
    """写入一条插件提示便签。kind 用于去重;重复期内返回 False 不写。"""
    now = time.time()
    mark = (key, kind)
    if now - _hint_marks.get(mark, 0) < cooldown_sec:
        return False
    _hint_marks[mark] = now
    _sweep_expired(_hint_marks, now - _HINT_MARK_KEEP_SEC, ts_of=float)
    _plugin_notes.setdefault(key, []).append((kind, text))
    return True


def pop_plugin_notes(
    key: tuple[str, str], *, drop_kinds: Collection[str] = ()
) -> list[str]:
    """取出并清空该 scope 的提示便签(构造下一轮 content 时消费)。

    ``drop_kinds`` 里的种类按“关闭即不组装”丢弃:仍然弹出(见即焚),但不返回、
    也不留给下一轮;其余种类照常返回。
    """
    notes = _plugin_notes.pop(key, [])
    return [text for kind, text in notes if kind not in drop_kinds]
