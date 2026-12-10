import nonebot_plugin_alconna as alconna
from nonebot.adapters import Event

from .adapter_norm import normalize_adapter_name
from .core.chat_config import gemini_strict_mode, load_chat_config
from .core.session import composite_matches
from .core.user_lists import load_user_lists


def get_adapter_name(source) -> str:
    """提取并归一化 adapter 名。

    支持两种输入:
      - `alconna.Target` (`.adapter` 是 str) — 消息处理路径主用
      - `nonebot.adapters.Bot` (`.adapter` 是 Adapter 实例,有 classmethod `get_name()`)
        — notice handler 路径用,因为还没有 alconna 消息上下文构造 Target

    归一化经 adapter_norm.normalize_adapter_name(单一来源)。
    """
    adapter = getattr(source, "adapter", "") or ""
    if hasattr(adapter, "get_name"):
        adapter = adapter.get_name()
    return normalize_adapter_name(adapter)


def strict_master_allowed(adapter_name: str, user_id: str) -> bool:
    """严格模式的唯一身份口径：显式 ``master_users`` ＋现有复合 ID／会话域匹配。

    ``master_users`` 缺省（None）或显式空集都拒绝所有用户——不得沿用呈现层
    “未配置即 admin_users 全为主人”的回退，否则管理员会被误放行。
    复用 ``composite_matches``（OneBot/Milky/icqq 同域互通），不新增身份表。
    """
    masters = load_user_lists().master_users or set()
    return any(composite_matches(entry, adapter_name, user_id) for entry in masters)


def check_isolation(event: Event, target: alconna.Target) -> bool:
    """
    检查当前消息是否在隔离白名单中。
    如果未通过白名单检查，返回 False。

    本部署补丁: user_lists.yaml 的 allow/admin 系白名单统一为 `{adapter}:{id}` 键,
    不再保留裸 id 与前缀匹配并存的两个时代配置风格。

    Gemini 严格模式（启动期快照）: 仅放行显式 master_users 中主人的私聊；
    其余私聊、全部群聊静默拒绝。真人消息、命令与 notice 共用本门。
    """
    # 取不到 user_id 用 ""——白名单键永不匹配空 id,
    # 匿名/异形事件直接被隔离检查拒绝(不再折叠进 "user" 公共桶)。
    user_id = event.get_user_id() or ""
    adapter_name = get_adapter_name(target)

    if gemini_strict_mode():
        return bool(target.private) and strict_master_allowed(adapter_name, user_id)

    lists = load_user_lists()

    if target.private:
        # 私聊触发检查
        if (
            load_chat_config().private_trigger == "allowlist"
            and not any(
                composite_matches(entry, adapter_name, user_id)
                for entry in lists.allow_users
            )
        ):
            return False
    else:
        # 群聊触发检查
        group_id = target.id
        if (
            lists.allow_groups
            and not any(
                composite_matches(entry, adapter_name, group_id)
                for entry in lists.allow_groups
            )
        ):
            return False

    return True
