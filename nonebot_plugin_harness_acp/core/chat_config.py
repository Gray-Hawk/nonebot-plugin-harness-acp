"""chat_config.yaml：私聊、群聊、历史与主动巡查的不可变配置快照。"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from ..config import resolve_custom_dir
from .config_fields import (
    bool_field,
    choice_field,
    float_field,
    int_field,
    str_field,
    str_set_field,
)
from .config_store import ConfigSnapshotStore
from .config_templates import CHAT_CONFIG_TEMPLATE


@dataclass(frozen=True)
class ChatConfig:
    gemini_strict_mode: bool = False  # 重启生效，启动期快照
    reply_debounce_sec: float = 3.0
    reply_segment_interval_sec: float = 3.0
    private_trigger: str = "all"
    group_trigger: str = "keyword"
    keywords: set[str] = field(default_factory=lambda: {"/ai"})
    anchor_max_age_sec: int = 150
    task_anchor_enabled: bool = True
    reply_delay_for_bot_sec: float = 0.0
    long_reply_forward: bool = True
    rate_limit_emoji_id: int = 96
    active_session_timeout_sec: int = 0
    active_session_ttl_sec: int = 300  # 重启生效
    history_message_limit: int = 10
    ignore_prefix: set[str] = field(default_factory=lambda: {"."})
    session_idle_reset_sec: int = 0
    session_idle_reset_exempt: set[str] = field(default_factory=set)
    session_auto_compress_sec: int = 0
    session_cache_keepalive_sec: int = 0
    proactive_interval_sec: int = 0
    proactive_jitter_sec: int = 0
    proactive_window_sec: int = 300
    proactive_groups: set[str] = field(default_factory=set)
    mcp_recent_limit_max: int = 50
    forward_extract_max_nodes: int = 10
    forward_extract_max_chars: int = 800
    greet_on_join: bool = False

    def proactive_group_enabled(self, adapter: str, group_id: str) -> bool:
        """该群是否在主动发言范围内（空集 = 全部群）。

        ``proactive_groups`` 条目是 ``adapter:group_id`` 复合键：adapter 段按
        业务会话域比较（OneBot/Milky/icqq 同域），新旧写法都生效；无冒号的裸
        群号保留为旧配置兼容。官方 QQ 与其它平台各自隔离。
        """
        if not self.proactive_groups:
            return True
        from .session import composite_matches

        return any(
            composite_matches(entry, adapter, group_id)
            if ":" in str(entry)
            else str(entry) == str(group_id)
            for entry in self.proactive_groups
        )

    def idle_reset_exempt(
        self, *, is_private: bool, user_id: str, group_id: str | None
    ) -> bool:
        """该会话是否豁免会话定时清理(clear)。

        名单条目不区分适配器,只按会话形态精确匹配 ``private:<user_id>`` /
        ``group:<group_id>``；私聊与群聊即使号码相同也互不豁免。
        """
        if is_private:
            return f"private:{user_id}" in self.session_idle_reset_exempt
        if not group_id:
            return False
        return f"group:{group_id}" in self.session_idle_reset_exempt


def parse_chat_config(doc: dict) -> ChatConfig:
    return ChatConfig(
        gemini_strict_mode=bool_field(doc, "gemini_strict_mode", False),
        reply_debounce_sec=float_field(doc, "reply_debounce_sec", 3.0),
        reply_segment_interval_sec=float_field(doc, "reply_segment_interval_sec", 3.0, min_v=0.0),
        private_trigger=choice_field(doc, "private_trigger", "all", ("all", "allowlist")),
        group_trigger=choice_field(doc, "group_trigger", "keyword", ("keyword", "at")),
        keywords=str_set_field(doc, "keywords", {"/ai"}),
        anchor_max_age_sec=int_field(doc, "anchor_max_age_sec", 150, min_v=1),
        task_anchor_enabled=bool_field(doc, "task_anchor_enabled", True),
        reply_delay_for_bot_sec=float_field(doc, "reply_delay_for_bot_sec", 0.0),
        long_reply_forward=bool_field(doc, "long_reply_forward", True),
        rate_limit_emoji_id=int_field(doc, "rate_limit_emoji_id", 96),
        active_session_timeout_sec=int_field(doc, "active_session_timeout_sec", 0),
        active_session_ttl_sec=int_field(doc, "active_session_ttl_sec", 300, min_v=1),
        history_message_limit=int_field(doc, "history_message_limit", 10, min_v=1),
        ignore_prefix=str_set_field(doc, "ignore_prefix", {"."}),
        session_idle_reset_sec=int_field(doc, "session_idle_reset_sec", 0),
        session_idle_reset_exempt=str_set_field(doc, "session_idle_reset_exempt", set()),
        session_auto_compress_sec=int_field(doc, "session_auto_compress_sec", 0),
        session_cache_keepalive_sec=int_field(doc, "session_cache_keepalive_sec", 0),
        proactive_interval_sec=int_field(doc, "proactive_interval_sec", 0),
        proactive_jitter_sec=int_field(doc, "proactive_jitter_sec", 0),
        proactive_window_sec=int_field(doc, "proactive_window_sec", 300, min_v=1),
        proactive_groups=str_set_field(doc, "proactive_groups", set()),
        mcp_recent_limit_max=int_field(doc, "mcp_recent_limit_max", 50, min_v=1),
        forward_extract_max_nodes=int_field(doc, "forward_extract_max_nodes", 10, min_v=1),
        forward_extract_max_chars=int_field(doc, "forward_extract_max_chars", 800, min_v=1),
        greet_on_join=bool_field(doc, "greet_on_join", False),
    )


def _path():
    base = resolve_custom_dir()
    return base / "chat_config.yaml" if base else None


_store = ConfigSnapshotStore(
    label="chat_config",
    path_provider=_path,
    parser=parse_chat_config,
    default_factory=ChatConfig,
    default_content=CHAT_CONFIG_TEMPLATE,
)


def load_chat_config() -> ChatConfig:
    """返回启动或最近一次手动重载后的缓存快照。"""
    return _store.get()


@lru_cache(maxsize=1)
def gemini_strict_mode() -> bool:
    """启动期定型的 Gemini 严格模式开关（缺省 false）。

    与 ``misc_config.startup_command_prefix`` 同一“启动定型、重启生效”模式：
    首次读取（插件运行期第一条入站／系统提示拼装）缓存取值，之后
    ``/reload-config`` 只换配置快照、不重跑启动初始化，因此本函数不跟随。
    入站门禁与 systemPrompt 投影必须共用这一份取值，避免热重载后“门禁换了、
    提示词还是旧的”的半更新状态；重启（新进程）自然重新定型。
    """
    return load_chat_config().gemini_strict_mode


def idle_actions_enabled(cfg: ChatConfig | None = None, *, scanner=None) -> bool:
    """检查当前注册的动作是否有任一项启用。"""
    from ..tasks.idle_actions import idle_action_scanner

    current = cfg if cfg is not None else load_chat_config()
    return any(action.is_enabled(current) for action in (scanner or idle_action_scanner).registered_actions())
