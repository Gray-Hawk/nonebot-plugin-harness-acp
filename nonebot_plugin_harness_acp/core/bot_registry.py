"""(adapter, scope, scope_id) → (Bot, Target) 的内存路由表。

Target 永远不序列化，重启后由感知事件重新填表。若已有合成路由，
后续真实感知会覆盖它。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ScopeT = Literal["private", "group"]
"""push_message 路由表的 scope 维度。typo 会被 type checker 拦下,避免运行期静默 routing miss。"""


@dataclass
class BotEntry:
    bot_self_id: str
    target: Any  # nonebot_plugin_alconna.Target,只存内存
    last_seen_at: int  # ms;只写不读
    synthetic: bool = False  # 合成路由；真实感知可以覆盖它


class BotRegistry:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, ScopeT, str], BotEntry] = {}

    def upsert(
        self,
        adapter: str,
        scope: ScopeT,
        scope_id: str,
        bot_self_id: str,
        target: Any,
        ts: int,
        synthetic: bool = False,
    ) -> None:
        self._entries[(adapter, scope, scope_id)] = BotEntry(
            bot_self_id=bot_self_id,
            target=target,
            last_seen_at=ts,
            synthetic=synthetic,
        )

    def get(self, adapter: str, scope: ScopeT, scope_id: str) -> BotEntry | None:
        return self._entries.get((adapter, scope, scope_id))

    def known(self, adapter: str | None = None) -> list[tuple[str, ScopeT, str]]:
        if adapter is None:
            return list(self._entries.keys())
        return [k for k in self._entries if k[0] == adapter]
