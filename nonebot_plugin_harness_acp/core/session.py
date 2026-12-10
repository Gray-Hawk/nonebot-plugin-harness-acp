"""
会话管理

维护本地会话键与代际映射；消息历史由 MessageBuffer 管理。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from secrets import token_urlsafe
import time

from nonebot import logger

from .storage.session_key_store import (
    SessionDomainMigrationConflict,
    SessionKeyStore,
)

# 业务会话域：QQTPC＝QQ Third-Party Client。OneBot v11/v12、Milky、icqq 都是
# QQ 用户侧同一整体在不同驱动下的形态，用户在协议间切换不应产生新会话。
# 会话身份归一到 ``qqtpc``；真实 adapter 只是运行时路由事实（当前 Bot 连接／
# 事件／BotRegistry），身份键不落 transport；原始消息与台账的 adapter 字段仍保留到达事实。
SESSION_DOMAIN_QQTPC = "qqtpc"
QQTPC_TRANSPORTS: tuple[str, ...] = ("onebotv11", "onebotv12", "milky", "icqq")
# transport -> 业务会话域。未登记 adapter（QQ 官方 ``qq``、tg 等）不归一，
# internal_id 原样带自己的 adapter 名，行为与改名前逐字一致。
SESSION_DOMAIN_TRANSPORTS: dict[str, str] = {t: SESSION_DOMAIN_QQTPC for t in QQTPC_TRANSPORTS}
_SESSION_DOMAINS: frozenset[str] = frozenset(SESSION_DOMAIN_TRANSPORTS.values())


def session_domain(adapter_name: str | None) -> str:
    """adapter 名 → 业务会话域；未登记的 adapter 就是它自己。"""
    from ..adapter_norm import normalize_adapter_name

    tag = normalize_adapter_name(adapter_name or "")
    return SESSION_DOMAIN_TRANSPORTS.get(tag, tag)


def is_session_domain(name: str | None) -> bool:
    """``name`` 是否业务会话域（而非可路由的真实 adapter）。"""
    return normalize_domain_tag(name) in _SESSION_DOMAINS


def normalize_domain_tag(name: str | None) -> str:
    from ..adapter_norm import normalize_adapter_name

    return normalize_adapter_name(name or "")


def same_session_domain(left: str | None, right: str | None) -> bool:
    """两个 adapter/域标签是否属于同一业务会话域。

    未登记的 adapter 就是它自己，所以未知平台只与同名标签相等；官方 QQ 与
    QQTPC 永不相等。空标签不参与匹配（返回 False）。
    """
    left_tag = normalize_domain_tag(left)
    right_tag = normalize_domain_tag(right)
    if not left_tag or not right_tag:
        return False
    return session_domain(left_tag) == session_domain(right_tag)


def composite_matches(entry: str, adapter_name: str | None, target_id: object) -> bool:
    """``{adapter}:{id}`` 复合键是否命中当前会话。

    adapter 段按业务会话域比较：``onebotv11:10001`` 在 Milky 下同样命中，
    ``qqtpc:10001`` 命中全部 QQTPC transport；官方 QQ 与未知平台仍要求同域
    （即标签逐字相同）。target_id 逐字比较（数字/字符串都以 ``str`` 形式）。
    """
    head, sep, tail = str(entry or "").partition(":")
    if not sep or not tail:
        return False
    if tail != str(target_id):
        return False
    return same_session_domain(head, adapter_name)


def composite_target_ids(entries, adapter_name: str | None) -> list[str]:
    """从复合键集合里筛出同域目标的裸 id（去重、升序）。"""
    ids = {
        str(entry).split(":", 1)[1]
        for entry in entries or ()
        if composite_matches(str(entry), adapter_name, str(entry).split(":", 1)[1])
    }
    return sorted(ids)


# 本地会话键沿用已持久化的命名空间，与所选 ACP 出口无关。
LOCAL_SESSION_PREFIX = "acp"
# 高频 run 进展的全局写入合并窗口:开始/结束/异常立即冲刷,中间最多每 10 秒一批。
ACTIVITY_FLUSH_INTERVAL_SEC = 10.0


def _runtime_bot_registry():
    """取当前 BotRegistry(未装配/离线工具返回 None),避免 core → mcp 硬依赖。"""
    try:
        from .. import mcp as _mcp

        return getattr(_mcp, "bot_registry", None)
    except Exception:  # pragma: no cover - 插件未装配时的离线工具/单测
        return None


def _live_transports(domain: str) -> list[str]:
    """当前在线 bot 里属于该业务会话域的真实 adapter(去重)。

    只用于“该域唯一驱动”时的兜底解析;多个同时在线返回多个,调用方按歧义
    处理。nonebot 未初始化时返回空表。
    """
    try:
        import nonebot

        bots = nonebot.get_bots()
    except Exception:  # pragma: no cover - 未初始化 driver 的离线工具/单测
        return []
    found: list[str] = []
    for bot in bots.values():
        get_name = getattr(getattr(bot, "adapter", None), "get_name", None)
        raw = str(get_name() or "") if callable(get_name) else ""
        name = normalize_domain_tag(raw)
        if not name or is_session_domain(name):
            continue
        if session_domain(name) == domain and name not in found:
            found.append(name)
    return found


def _adapter_is_live(adapter_name: str) -> bool:
    """某个真实 adapter 现在是否还有在线 Bot 连接(当前事实,非历史协议名)。"""
    name = normalize_domain_tag(adapter_name)
    if not name or is_session_domain(name):
        return False
    return name in _live_transports(session_domain(name))


ACP_MCP_TOKEN_PREFIX = 'nb-acp-'


@dataclass
class ACPMcpCredential:
    token: str = field(repr=False)
    session_key: str
    route: tuple[str, bool, str, str | None]
    generation: int
    bot_self_id: str
    session_id: str | None = None
    closing: bool = False


class SessionManager:
    """管理 session key 的生成、采纳与过期"""

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._generation: dict[str, int] = {}
        self._store: SessionKeyStore | None = None

        # 闲置重置状态（组件表为内存态，活动时刻/资格/保活时间随 session_keys.db 持久化；
        # 重启后无历史活动记录的会话不自动播种）:
        self._components: dict[str, tuple[str, bool, str, str | None]] = {}
        """internal_id -> (adapter_name, is_private, user_id, group_id),get_session_key 时登记"""
        self._last_activity: dict[str, float] = {}
        """internal_id -> 最后一次真实活动(chat 完成 / 允许计时的 push)的 epoch 秒。

        跨重启从 ``session_keys.db`` 原样读回;没有记录(旧库默认值)就不在表里,
        不播种、不猜开机时刻。"""
        self._idle_armed: dict[str, bool] = {}
        """internal_id -> 是否具备闲置动作资格(clear/compress/keepalive)。

        只有真实活动才置 True;clear／compress 成功与上游压缩轮换立即置 False,
        重启后按库里的值恢复——失活会话不会被重新武装。"""
        self._keepalive_last: dict[str, float] = {}
        """internal_id -> 上次成功保活的 epoch 秒,随其他闲置状态一起持久化。"""
        self._activity_dirty: set[str] = set()
        """有活动进展、等待下一批全局合并写入的 internal_id。"""
        self._activity_last_flush = 0.0
        self._idle_paused: set[str] = set()
        """被 /delay 暂停 clear 的 internal_id；compress/keepalive 不读此集合。"""
        # 增量推送水位：internal_id -> (session_key, 已推最大消息 id)。群私通用。
        # 与 session key 同库持久化（push_watermark_key 绑代），重启后状态一致。
        self._push_watermark: dict[str, tuple[str, int]] = {}
        # 压缩下界：internal_id -> (session_key, 已确认压缩/清场边界)。
        # 语义见 get_context_floor；``None`` = 边界未知（保守回退完整引文）。
        self._context_floor: dict[str, tuple[str, int | None]] = {}
        # 群聊 `/clear` 显式写入的截断锚点：internal_id -> (session_key, cutoff_msg_id)。
        # 只用于让「空白新上游会话」的重置放过 /clear 边界。锚点与水位同库存
        # （session_keys.push_watermark_is_cutoff），重启后由 bind_store 原样恢复——
        # 不是「水位 == 下界」的猜测：普通推进的水位不是锚点。
        self._clear_cutoffs: dict[str, tuple[str, int]] = {}
        # 会话 internal_id -> 本会话在库里的最大 m:id 提供者（新建/清场时锚定下界）。
        # 由装配层注入 MessageStore 查询；未注入时下界保持未知，绝不猜。
        self._context_floor_source = None
        # 已消费过的“压缩完成”事件 id:同一份完成态不在后续轮次反复推进下界。
        self._seen_compactions: dict[str, set[str]] = {}
        # clear/T1 换代时通知 NB 交付台账，隔离旧代投递。
        self._delivery_tracker = None
        # Authentication context only; NB session keys/generations own routing.
        self._acp_mcp_credentials: dict[str, ACPMcpCredential] = {}
        # NB session_key -> (上游 ACP session_id, systemPrompt 哈希)。
        # 与 session key 同库持久化：重启后仍能把同一个 NB 会话接回同一个上游会话；
        # session_key 换代（/clear 的 -gN）后旧绑定自然不可达并被清除。
        self._acp_bindings: dict[str, tuple[str, str]] = {}

    def issue_acp_mcp(self, session_key, route, generation, bot_self_id):
        token = ACP_MCP_TOKEN_PREFIX + token_urlsafe(32)
        credential = ACPMcpCredential(token, session_key, route, generation, bot_self_id)
        self._acp_mcp_credentials[token] = credential
        return credential

    def resolve_acp_mcp(self, token, *, closing_transport=False):
        credential = self._acp_mcp_credentials.get(token)
        if credential is not None and credential.closing:
            return credential if closing_transport else None
        if (credential is not None
                and self.existing_session_key(*credential.route) == credential.session_key
                and self.get_delivery_generation(*credential.route) == credential.generation):
            return credential
        return None

    def revoke_acp_mcp(self, credential):
        if credential is not None:
            self._acp_mcp_credentials.pop(credential.token, None)

    # --- 上游 ACP 会话绑定（只存 id 与提示词哈希，绝不存凭据） ---

    def get_acp_binding(self, session_key: str) -> tuple[str, str] | None:
        """返回 ``(acp_session_id, system_hash)``；没有可恢复绑定时 ``None``。"""
        return self._acp_bindings.get(session_key)

    def bind_acp_session(self, session_key: str, session_id: str, system_hash: str = '') -> None:
        """记住 NB 会话接着哪个上游会话；同库持久化，重启后可直接 resume。"""
        if not session_key or not session_id:
            return
        entry = (str(session_id), str(system_hash or ''))
        self._acp_bindings[session_key] = entry
        if self._store is not None:
            self._store.put_acp_binding(session_key, entry[0], entry[1], now=time.time())

    def forget_acp_session(self, session_key: str) -> None:
        """``/clear`` 换代或上游会话关闭：删绑定，绝不让旧 sid 再被拿出来重放。"""
        if self._acp_bindings.pop(session_key, None) is None:
            return
        if self._store is not None:
            self._store.drop_acp_binding(session_key)

    def reset_context_bounds_for_key(self, session_key: str, *,
                                     preserve_clear_cutoff: bool = True) -> bool:
        """空白新上游会话：把本代水位与压缩下界一起归零，下一轮重新补全上下文。

        只有**上游确实换了空白会话**时才调用；不是在猜压缩边界。水位归零让下一轮
        ``split_unpushed_messages`` 走全量窗口，下界置未知让引用保守回退完整引文。
        返回是否真的动过边界。

        唯一的例外是群聊 ``/clear`` 用 ``cutoff_msg_id`` 建立的截断锚点：它表达的
        是「``> cutoff`` 才是新会话」，与「已推过历史的水位」不是一回事。抹掉它会让
        ``/clear`` 之前的整段群聊历史在下一轮倒灌进刚清空的会话。锚点随水位同库
        持久化，重启后 ``bind_store`` 恢复，因此「水位 == 锚点」本身就是可靠判据
        （普通推进的水位不是锚点）。上游会话被对端确认死亡（``-32602`` 重建）时
        调用方传 ``preserve_clear_cutoff=False``。

        ``preserve_clear_cutoff=True`` 的另一个含义是**只清历史水位**：没有旧水位
        时保留下界——那是 ``get_session_key``／``clear_internal`` 刚为空白新会话
        种下的种子边界，不是「已推过 N 条」的假设。``preserve_clear_cutoff=False``
        时无水位也要清下界（死亡代的一切边界都不可信）。
        """
        reset = False
        for internal_id, key in list(self._cache.items()):
            if key != session_key:
                continue
            watermark = self._push_watermark.get(internal_id)
            floor = self._context_floor.get(internal_id)
            anchor = self._clear_cutoffs.get(internal_id)
            if preserve_clear_cutoff and anchor is not None and anchor == watermark:
                # /clear 截断锚点：新代继续只推 cutoff 之后的消息。
                continue
            if watermark is not None:
                if self._store is not None:
                    self._store.set_push_watermark(
                        internal_id, session_key, None, is_cutoff=False)
                self._push_watermark.pop(internal_id, None)
                reset = True
            if floor is not None and (not preserve_clear_cutoff or watermark is not None):
                # 有旧水位（已推过历史）时下界属于旧上下文，一起清；
                # 无旧水位且只是正常首建时，下界是这一代刚种下的边界，保留。
                self._set_context_floor(internal_id, key, None)
                reset = True
            self._clear_cutoffs.pop(internal_id, None)
        return reset

    def bind_delivery_ledger(self, tracker) -> None:
        """绑定交付代际栅栏;mcp 启动装配时调用,未绑定保持旧 clear 行为。"""
        self._delivery_tracker = tracker

    def _fence_delivery_generation(
        self, adapter_name: str, is_private: bool, user_id: str, group_id: str | None
    ) -> None:
        tracker = self._delivery_tracker
        if tracker is None:
            return
        scope = "private" if is_private else "group"
        scope_id = user_id if is_private else (group_id or "")
        # canonical 业务会话域：OneBot/Milky/icqq 同域，clear 后栅栏落在 qqtpc。
        scope_key = f"{session_domain(adapter_name)}:{scope}:{scope_id}"
        try:
            result = tracker.fence_scope_generation(
                scope_key,
                fence_generation=self.get_delivery_generation(
                    adapter_name, is_private, user_id, group_id
                ),
            )
            if result["deliveries"] or result.get("submissions"):
                logger.info(f"[SESSION] 旧代交付已取消: scope={scope_key} {result}")
        except Exception:
            logger.warning(f"[SESSION] 交付代际栅栏落账失败: scope={scope_key}", exc_info=True)

    def bind_store(self, store: SessionKeyStore) -> None:
        """绑定持久化存储并载入已有映射(启动时调一次)。

        未绑定时整个管理器退化成纯内存,行为不变——但那样重启会退回派生 key,
        既复活被 /clear 掉的会话,也会把已被上游压缩关闭的父会话重新钉上。

        每会话的“最后真实活动时刻 + 闲置动作资格”与 key 同库持久化,这里原样
        读回:armed 会话按真实闲置时长继续计时,disarmed 与旧库默认行保持关闭。
        **不做全量播种**——把已知会话的活动时间重填成开机时刻,等于重启后给所有
        沉默会话重新计时(该清的没清),反方向还会让刚压缩过的会话重新保活。

        增量推送水位与压缩下界同样按（值、session_key）读回：只有值所属的 key
        仍是当前映射时才生效。老库/换代后的行因此天然是“边界未知”——重启后
        引用一律保守回退完整引文，直到新建／清场／压缩重新确立明确下界。

        会话库只做一次 ``{transport}+… → qqtpc+…`` 的 canonical 归一（由
        ``scripts/migrate_session_domain.py`` 在启动前显式执行）；真实 adapter
        不落库——重启后由 ``resolve_adapter_for_domain`` 从当前 Bot 连接／事件／
        BotRegistry 路由恢复。恢复不了的真实适配器动作按现有等待／跳过语义处理，
        不猜旧协议，也不把业务域当 adapter 去调平台 API。
        """
        self._store = store

        # 会话库只做一次 ``{transport}+… → qqtpc+…`` 的 canonical 归一，且必须在
        # 启动前由运维显式执行(scripts/migrate_session_domain.py)。这里不自动改库:
        # 运维可显式排除不应合并的会话，自动重跑只会反复撞冲突。
        # 未归一的旧库 fail closed：宁可拒绝启动，也不在 qqtpc+… 下新建 key 把
        # 主会话历史接断。返回失败关闭时异常里的 (旧 id → 目标 id) 就是迁移清单。
        rows = store.load_all()
        canonical_ids = set(rows)
        pending: list[tuple[str, str]] = []
        for internal_id in rows:
            target = self._legacy_domain_target(internal_id)
            if target is not None and target not in canonical_ids:
                pending.append((internal_id, target))
        paused_ids = store.load_idle_paused()
        for internal_id in paused_ids:
            target = self._legacy_domain_target(internal_id)
            if target is not None and target not in canonical_ids and target not in paused_ids:
                pending.append((internal_id, target))
        if pending:
            logger.error(
                "[SESSION] 会话库仍有未归一的旧协议 internal_id,已零写入并停止启动: "
                f"{pending} —— 先 dry-run 再执行 "
                "`python3 scripts/migrate_session_domain.py --db <session_keys.db> "
                "[--exclude <测试小会话旧 id>]`,然后重启。"
            )
            raise SessionDomainMigrationConflict(pending)
        for internal_id, (session_key, generation) in rows.items():
            # 已归一目标已存在时，旧 transport 行是显式排除后留下的历史小会话；
            # 不参与本次运行（不删除、不改写），也绝不拿它覆盖 canonical 映射。
            if self._legacy_domain_target(internal_id) is not None:
                continue
            self._cache[internal_id] = session_key
            self._generation[internal_id] = generation

        # /delay 暂停集合装回(原内存态重启即失效);被排除的旧行同样不参与。
        self._idle_paused.update(
            internal_id
            for internal_id in paused_ids
            if self._legacy_domain_target(internal_id) is None
        )
        unresolved = 0
        for internal_id in self._cache:
            comp = self._parse_internal_id(internal_id)
            if comp is None:
                continue
            # 非业务域已知会话直接登记组件；业务域会话的真实 adapter 重启后尚未就绪，
            # 此处跳过登记，等连接/路由恢复后由
            # _components_for 在闲置扫描 调用时解析。
            if is_session_domain(comp[0]):
                unresolved += 1
                continue
            self._components[internal_id] = comp
        # 闲置状态按库里的真实事实恢复(不播种):armed 会话沿用原始活动时刻继续计时,
        # disarmed／旧库默认行保持关闭,等下一次真实活动再武装。
        restored = 0
        for internal_id, (last_activity, armed, keepalive_last) in store.load_idle_states().items():
            if self._legacy_domain_target(internal_id) is not None:
                continue
            if last_activity <= 0:
                continue
            self._last_activity[internal_id] = last_activity
            self._idle_armed[internal_id] = armed
            self._keepalive_last[internal_id] = keepalive_last
            restored += 1
        # 增量推送水位与压缩下界：只有值所属 key 仍是当前映射才装回。
        # `/clear` 截断锚点（水位同行 is_cutoff=1）一并恢复，重启前后语义一致：
        # 新代首轮只推 `> cutoff`，不会把清场前群史倒灌进刚清空的会话。
        for internal_id, state in store.load_context_states().items():
            if self._legacy_domain_target(internal_id) is not None:
                continue
            push_key, push_value, push_is_cutoff, floor_key, floor_value = state
            key = self._cache.get(internal_id)
            if not key:
                continue
            if push_key == key and push_value is not None:
                self._push_watermark[internal_id] = (key, push_value)
                if push_is_cutoff:
                    self._clear_cutoffs[internal_id] = (key, push_value)
            if floor_key == key:
                self._context_floor[internal_id] = (key, floor_value)
        # 上游 ACP 会话绑定：只装回当前仍存在的 session_key。换代/被清场的旧 key
        # 不再可达，读回也不使用——绝不把旧上游会话钉到新代 NB 会话上。
        bindings = store.load_acp_bindings()
        if bindings:
            live_keys = set(self._cache.values())
            restored_bindings = 0
            for session_key, entry in bindings.items():
                if session_key not in live_keys:
                    continue
                self._acp_bindings[session_key] = entry
                restored_bindings += 1
            if restored_bindings:
                logger.debug(f"[SESSION] 恢复 {restored_bindings} 条上游 ACP 会话绑定")
        if self._cache:
            logger.debug(f"[SESSION] 载入 {len(self._cache)} 条持久化 session key 映射")
        if restored:
            armed_count = sum(1 for value in self._idle_armed.values() if value)
            logger.info(
                f"[SESSION] 恢复 {restored} 条闲置状态(其中 {armed_count} 条具备动作资格)"
                + (f";{unresolved} 个业务域会话等待当前连接恢复真实 adapter" if unresolved else "")
            )

    @staticmethod
    def _parse_internal_id(internal_id: str) -> tuple[str, bool, str, str | None] | None:
        """从 internal_id 反解组件,供闲置动作/清理反查用。

        格式由 _get_internal_id 定义:
          私聊: adapter+private+user_id
          群:   adapter+group+group_id(群 session 固定共享)
        依赖“adapter/user_id/group_id 不含 +”的既有约定。解析失败返回 None,
        该会话不参与 T1(比解错强)。

        第一段对 QQTPC 协议是**业务会话域**(``qqtpc``),不是可路由 adapter:
        真实 adapter 由 ``_components_for`` → ``resolve_adapter_for_domain``
        在调用时从 current 连接/事件/路由解析,解析不出来就不参与。
        """
        parts = internal_id.split("+")
        if len(parts) < 3:
            return None
        adapter, kind = parts[0], parts[1]
        if kind == "private":
            return (adapter, True, parts[2], None)
        if kind == "group":
            group_id = parts[2]
            user_id = parts[3] if len(parts) > 3 else ""
            return (adapter, False, user_id, group_id)
        return None

    @staticmethod
    def _legacy_domain_target(internal_id: str) -> str | None:
        """旧 ``{transport}+…`` internal_id → 归一目标;非旧协议行返回 None。"""
        head, sep, tail = internal_id.partition("+")
        if not sep or not tail:
            return None
        head = normalize_domain_tag(head)
        if is_session_domain(head):
            return None
        domain = SESSION_DOMAIN_TRANSPORTS.get(head)
        if not domain:
            return None
        return f"{domain}+{tail}"

    def _component_is_current(
        self, comp: tuple[str, bool, str, str | None]
    ) -> bool:
        """运行时记忆的组件是否仍是**当前**事实。

        ``_components`` 只证明“当时”走过哪个驱动。协议切换后旧驱动可能已经
        下线：只有它现在仍有在线 Bot 连接时，记忆才可以优先。否则返回 False，
        交给 ``resolve_adapter_for_domain`` 按当前连接／路由重新解析（解析不出来
        就是 None，按等待／跳过处理），绝不回落到旧协议名。

        **存活前提是在线连接，不是路由**：``BotRegistry`` 没有断线清理钩子，
        旧驱动的真实路由在断线后会残留；拿残留路由当“当前事实”会让后台唤醒
        走已死驱动、T1 栅栏落错 scope（与“旧驱动记忆压过当前事实”同一类故障，
        只是换成路由形态）。路由只在第 2 步用于**在线**驱动之间消歧。
        """
        adapter, is_private, user_id, group_id = comp
        if is_session_domain(adapter):
            return False
        scope = "private" if is_private else "group"
        scope_id = str(user_id or "") if is_private else str(group_id or "")
        if not scope_id:
            return False
        return _adapter_is_live(adapter)

    def resolve_adapter_for_domain(
        self,
        domain: str,
        is_private: bool,
        user_id: str | None,
        group_id: str | None = None,
    ) -> str | None:
        """业务会话域 → 当前真实 adapter;没有可信运行时事实时返回 None。

        解析顺序(全部是“当前”事实,不读任何持久协议名):

        1. 本进程事件登记过的组件(``_components``):最近一次真实入站/出站
           已经证明该会话走哪个 adapter;协议切换时由 ``get_session_key`` 直接
           覆盖,不需要迁移。**但记忆只证明“当时”——该 adapter 现在已下线时,
           记忆不是当前事实,继续走第 2/3 步。**
        2. ``BotRegistry`` 中该 (scope, scope_id) 的现存路由:真实感知 entry
           与 bot 连接恢复的 synthetic entry 都算,**但只在该 adapter 现在仍有
           在线连接时才算**(断线后真实路由会残留);同一 scope 同时有两个不同
           adapter 路由时视为歧义,返回 None 交给等待/跳过。
        3. 当前在线 bot:该会话域只有一个 adapter 在线时,它就是唯一真实驱动;
           多个同时在线则歧义,返回 None。

        业务域名本身永远不被当成 adapter 返回——拿 ``qqtpc`` 去调平台 API 是
        本方法要防的故障。
        """
        tag = normalize_domain_tag(domain)
        if not tag:
            return None
        scope = "private" if is_private else "group"
        scope_id = str(user_id or "") if is_private else str(group_id or "")
        if not scope_id:
            return None
        # 1) 本进程真实事件登记(同一 internal_id 只会有一个当前 adapter)。
        # 已下线的旧驱动不算当前事实:否则切换后后台唤醒走死驱动、T1 栅栏落错 scope。
        for comp in self._components.values():
            adapter, c_private, c_user, c_group = comp
            if bool(c_private) != bool(is_private):
                continue
            if (str(c_user or "") if is_private else str(c_group or "")) != scope_id:
                continue
            if is_session_domain(adapter) or session_domain(adapter) != tag:
                continue
            if not self._component_is_current(comp):
                continue
            return adapter
        # 2) BotRegistry 现存路由(真实感知优先于 synthetic,但同域多驱动算歧义)
        registry = _runtime_bot_registry()
        if registry is not None:
            real_matches: list[str] = []
            synthetic_matches: list[str] = []
            for adapter, reg_scope, reg_id in registry.known():
                if reg_scope != scope or str(reg_id) != scope_id:
                    continue
                if is_session_domain(adapter) or session_domain(adapter) != tag:
                    continue
                if not _adapter_is_live(adapter):
                    # BotRegistry 断线后不清路由：只有该驱动现在还有在线连接，
                    # 残留的真实/synthetic 路由才是当前事实。
                    continue
                entry = registry.get(adapter, reg_scope, reg_id)
                target = synthetic_matches if getattr(entry, "synthetic", False) else real_matches
                if adapter not in target:
                    target.append(adapter)
            picked = real_matches or synthetic_matches
            if len(picked) == 1:
                return picked[0]
            if len(picked) > 1:
                logger.debug(
                    f"[SESSION] 会话域 {tag} 在 {scope}:{scope_id} 有多个在线路由 "
                    f"{picked},不猜当前协议,按等待处理"
                )
        # 3) 当前在线 bot(仅该域唯一驱动时)
        live = _live_transports(tag)
        if len(live) == 1:
            return live[0]
        return None

    def _components_for(self, internal_id: str) -> tuple[str, bool, str, str | None] | None:
        """T1 / 交付代际用的组件(adapter 位置必为真实 adapter)。

        运行时登记的组件优先——但只在该驱动仍是当前事实时(在线连接或现存路由);
        已下线的旧驱动记忆不算,走反解 + 当前连接/路由解析。业务域名再按当前连接
        解析真实 adapter。解析不出来返回 None——宁可不参与 T1/投递轮询,也不
        拿 ``qqtpc`` 去查路由或调平台 API。
        """
        comp = self._components.get(internal_id)
        parsed = self._parse_internal_id(internal_id)
        if comp is not None:
            # 非业务域的 internal_id 自带真实 adapter 名,记忆就是事实。
            if parsed is None or not is_session_domain(parsed[0]):
                return comp
            # 业务域:记忆只在旧驱动仍是当前事实时才可优先。
            if self._component_is_current(comp):
                return comp
        if parsed is None:
            return None
        domain_or_adapter = parsed[0]
        if is_session_domain(domain_or_adapter):
            resolved = self.resolve_adapter_for_domain(
                domain_or_adapter, parsed[1], parsed[2], parsed[3]
            )
            if not resolved:
                return None
            return (resolved, parsed[1], parsed[2], parsed[3])
        return parsed

    def _persist(self, internal_id: str) -> None:
        if self._store is None:
            return
        self._store.put(
            internal_id,
            self._cache[internal_id],
            self._generation.get(internal_id, 0),
            now=time.time(),
        )

    def _render_key(self, internal_id: str, generation: int) -> str:
        key = f"{LOCAL_SESSION_PREFIX}-{internal_id}"
        return f"{key}-g{generation}" if generation > 0 else key

    def _get_internal_id(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
    ) -> str:
        """生成统一的内部会话 ID(群 session 固定共享,不按配置切换)。

        QQTPC 驱动的协议(OneBot v11 / Milky / icqq)统一归到业务会话域
        ``qqtpc``:同一 QQ 群/人跨协议就是同一会话,session_key/generation 自然
        续用。真实 adapter 不进 internal_id——它在运行时解析,不落库。
        QQ 官方与其它平台不归一,internal_id 仍带自己的 adapter 名。

        注:adapter_name / user_id / group_id 假定不含 '+';真实 adapter 名经
        get_adapter_name() 规整后均为 [a-z0-9],平台 user_id 多为数字串。
        """
        domain = session_domain(adapter_name)
        if is_private:
            return f"{domain}+private+{user_id}"
        # 群 session 固定共享(旧 per-user 分支已删):不再按人细分。
        return f"{domain}+group+{group_id or 'unknown'}"

    def get_delivery_generation(
        self, adapter_name: str, is_private: bool, user_id: str, group_id: str | None = None
    ) -> int:
        """消息入场时取得交付代际；只有本地会话清理会推进代际。"""
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        return int(self._generation.get(internal_id, 0))

    def existing_session_key(self, adapter_name, is_private, user_id, group_id=None):
        """Look up an already-bound chat without allocating a new mapping."""
        return self.current_session_key(self._get_internal_id(adapter_name, is_private, user_id, group_id))

    def get_session_key(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
    ) -> str:
        """获取或创建本地会话键；已持久化的键原样续用。

        新建会话时锚定压缩下界：清场时刻该会话在库里的最大 m:id（库空为 0）——
        此前的一切旧消息 ``<= floor``，一律保守回退完整引文；已有映射的会话不改
        下界（老库升级后仍是“未知”，直到清场／压缩重新确立）。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        # 登记组件,供 T1 空闲重置反查(internal_id → clear / inflight key 都需要)
        self._components[internal_id] = (adapter_name, is_private, user_id, group_id)
        cached = self._cache.get(internal_id)
        if cached is not None:
            return cached

        gen = self._generation.get(internal_id, 0)
        session_key = self._render_key(internal_id, gen)

        self._cache[internal_id] = session_key
        self._persist(internal_id)
        self._set_context_floor(internal_id, session_key, self._seed_context_floor(internal_id))
        logger.debug(f"[SESSION] 新建会话: {internal_id} -> {session_key}")
        return session_key

    def bind_context_floor_source(self, source) -> None:
        """注入“本会话在库里的最大 m:id”查询（``internal_id -> int | None``）。

        装配层把 MessageStore 的查询接进来，避免 core.session 反向依赖存储实现。
        未注入或查询失败时下界保持未知（None），引用一律回退完整引文。
        """
        self._context_floor_source = source

    def _seed_context_floor(self, internal_id: str) -> int | None:
        """新建/清场时锚定下界：本会话库里最大 m:id，空库为 0，取不到为 None。"""
        source = self._context_floor_source
        if source is None:
            return None
        try:
            return source(internal_id)
        except Exception:
            logger.warning(f"[SESSION] 取会话最大 m:id 失败，压缩下界保持未知：{internal_id}")
            return None

    def _set_context_floor(
        self, internal_id: str, session_key: str, value: int | None
    ) -> None:
        """内存 + 库一起写压缩下界（值随 session_key 绑代）。"""
        self._context_floor[internal_id] = (session_key, value)
        if self._store is not None:
            self._store.set_context_floor(internal_id, session_key, value)

    def _write_push_watermark(
        self, internal_id: str, session_key: str, value: int | None, *, is_cutoff: bool
    ) -> None:
        """内存 + 库一起写推送水位（值随 session_key 绑代，cutoff 标记同库落盘）。"""
        if value is None:
            self._push_watermark.pop(internal_id, None)
        else:
            self._push_watermark[internal_id] = (session_key, value)
        if self._store is not None:
            self._store.set_push_watermark(
                internal_id, session_key, value, is_cutoff=is_cutoff)

    def clear_session(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
        cutoff_msg_id: int | None = None,
    ) -> None:
        """重置会话并递增 generation；群聊人工命令可留下瞬态截断水位。"""
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        # /clear 换代：先删掉旧代的上游会话绑定，再换 key——旧 sid 不允许被下一代复用。
        previous_key = self._cache.get(internal_id)
        if previous_key is not None:
            self.forget_acp_session(previous_key)
        self._cache.pop(internal_id, None)
        self._push_watermark.pop(internal_id, None)
        self._context_floor.pop(internal_id, None)
        gen = self._generation.get(internal_id, 0) + 1
        self._generation[internal_id] = gen
        # 立刻把新 key 落库:generation 只活在内存的话,重启后 /clear 会失效,
        # 被清掉的会话原地复活。
        new_key = self.get_session_key(adapter_name, is_private, user_id, group_id)
        if cutoff_msg_id is not None:
            self._write_push_watermark(
                internal_id, new_key, cutoff_msg_id, is_cutoff=True)
            # 清场边界：命令自身那一行（及更早）已在旧上下文里，``> cutoff`` 才是新会话。
            self._set_context_floor(internal_id, new_key, cutoff_msg_id)
            # 记下这是 /clear 的截断锚点（不是「已推过历史」的水位），供空白新会话
            # 首轮的重置放过它；标记随水位落库，重启后 bind_store 恢复。
            self._clear_cutoffs[internal_id] = (new_key, cutoff_msg_id)
        else:
            # 无 cutoff 的 /clear：新代没有任何历史水位（旧行的 key 已换代作废），
            # 标记一并写假，别让上一条 cutoff 行被重开时误读成锚点。
            self._write_push_watermark(internal_id, new_key, None, is_cutoff=False)
            self._clear_cutoffs.pop(internal_id, None)
        self._fence_delivery_generation(adapter_name, is_private, user_id, group_id)
        # 手动 /clear 也是 clear 成功:计时归零 + 关闭闲置动作资格,新会话要等
        # 下一次真实活动才重新参与 clear／compress／keepalive。
        self._set_idle_state(internal_id, time.time(), armed=False)
        logger.info(f"[SESSION] 会话已重置: {internal_id} (generation={gen})")

    # --- 增量推送水位与压缩下界（群私通用，与 session key 绑代持久化） ---

    def get_push_watermark(
        self,
        adapter_name: str,
        user_id: str,
        group_id: str | None,
        *,
        is_private: bool = False,
    ) -> int | None:
        """本会话已推过的最大消息 id;None = 首推/已归零(下轮全量窗口)。

        水位与 session key 绑定:存储的 key 与当前映射不一致(上游轮换/
        未留 cutoff 的 /clear 后重建)即视为无效,返回 None 让下轮全量重推。
        群聊人工 /clear 留下 cutoff 时,key 与水位一起换新,仅推 cutoff 后新消息。
        群聊与私聊共用同一份水位（同一个 internal_id 口径），私聊传
        ``is_private=True`` 且 group_id=None。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        entry = self._push_watermark.get(internal_id)
        if entry is None:
            return None
        key, watermark = entry
        if key != self._cache.get(internal_id):
            self._push_watermark.pop(internal_id, None)
            self._clear_cutoffs.pop(internal_id, None)
            return None
        return watermark

    def advance_push_watermark(
        self,
        adapter_name: str,
        user_id: str,
        group_id: str | None,
        msg_id: int,
        expected_key: str,
        *,
        is_private: bool = False,
    ) -> None:
        """推进水位(只升不降,并发 refire/ephemeral 乱序安全)。

        expected_key 是本轮使用的会话键：若清理或压缩已替换该键，则拒绝把旧轮水位
        写入新会话。写入即落库（与 key 一起），进程重启后状态一致。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        key = self._cache.get(internal_id)
        if key is None or key != expected_key:
            return
        entry = self._push_watermark.get(internal_id)
        if entry is None or entry[0] != key:
            self._push_watermark[internal_id] = (key, msg_id)
        else:
            self._push_watermark[internal_id] = (key, max(entry[1], msg_id))
        # 普通推进：水位就是历史水位，cutoff 标记同时落假并丢掉内存锚点。
        self._write_push_watermark(
            internal_id, key, self._push_watermark[internal_id][1], is_cutoff=False)
        self._clear_cutoffs.pop(internal_id, None)

    def get_context_floor(
        self,
        adapter_name: str,
        user_id: str,
        group_id: str | None,
        *,
        is_private: bool = False,
    ) -> int | None:
        """当前会话已确认的压缩／清场下界；None = 边界未知（必须保守回退）。

        语义：``m:id > floor`` 且已推入本会话（或同轮随本轮一起推送）的消息才
        确定仍在未压缩活跃上下文里。值随 session key 绑代：key 换代后旧值作废，
        返回 None，直到新建／清场／压缩重新确立。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        entry = self._context_floor.get(internal_id)
        if entry is None:
            return None
        key, floor = entry
        if key != self._cache.get(internal_id):
            self._context_floor.pop(internal_id, None)
            return None
        return floor

    def advance_context_floor_to_watermark(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
        *,
        session_key: str | None = None,
    ) -> bool:
        """压缩完成：把下界推进到压缩发生前的推送水位。

        压缩前推入的消息已被摘要折叠，不再逐字位于活跃上下文；压缩后新推入的
        ``m:id > floor`` 确定在活跃上下文内。水位未知（本会话尚未成功推送过）时
        不改下界——没有可锚定的边界就保持原值，绝不凭猜提升。
        返回是否真的推进了。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        key = self._cache.get(internal_id)
        if key is None or (session_key is not None and session_key != key):
            return False
        entry = self._push_watermark.get(internal_id)
        if entry is None or entry[0] != key:
            return False
        floor = entry[1]
        self._set_context_floor(internal_id, key, floor)
        return True

    def note_completed_compactions(self, session_key: str, compaction_ids) -> bool:
        """ACP 宿主报告的压缩完成 → 按 session_key 推进压缩下界。

        只对**新出现**的完成态生效：同一份 completed 集合在后续轮次继续可读时
        不会反复推进下界（否则会把压缩后新推的消息也算进“已折叠”）。
        与记忆开关无关——压缩边界是呈递事实，不因记忆摄取关闭而停摆。
        """
        ids = {str(cid) for cid in compaction_ids if str(cid)}
        if not ids:
            return False
        seen = self._seen_compactions.setdefault(session_key, set())
        new_ids = ids - seen
        if not new_ids:
            return False
        seen |= new_ids
        for internal_id, key in list(self._cache.items()):
            if key != session_key:
                continue
            comp = self._parse_internal_id(internal_id)
            if comp is None:
                continue
            adapter, is_private, user_id, group_id = comp
            if self.advance_context_floor_to_watermark(
                adapter, is_private, user_id, group_id, session_key=session_key
            ):
                logger.info(f"[SESSION] 压缩完成，上下文下界已推进：{internal_id} （{sorted(new_ids)}）")
                return True
            return False
        return False

    # --- 闲置动作状态(最后活动 + 资格 + 上次保活,持久化)---

    def _set_idle_state(self, internal_id: str, last_activity: float, armed: bool) -> None:
        """内存与库一起更新(状态一变就落库,重启原样读回)。

        没有 key 映射的会话不会出现在 ``idle_snapshot`` 里,库里也不建行;
        写失败只降级为内存态(存储层自己记日志),不影响本轮行为。
        资格关闭时同时作废旧保活时间,新 key 不继承上一代的循环节奏。
        """
        self._activity_dirty.discard(internal_id)
        if not armed:
            self._keepalive_last[internal_id] = 0.0
        keepalive_last = self._keepalive_last.get(internal_id, 0.0)
        self._last_activity[internal_id] = last_activity
        self._idle_armed[internal_id] = armed
        if self._store is not None:
            self._store.set_idle_state(
                internal_id, last_activity, armed, keepalive_last=keepalive_last
            )

    def is_idle_armed(self, internal_id: str) -> bool:
        """该会话是否具备闲置动作资格(clear/compress/keepalive)。"""
        return bool(self._idle_armed.get(internal_id, False))

    def is_idle_paused(self, internal_id: str) -> bool:
        """该会话是否被 /delay 暂停 clear；compress/keepalive 不读此标记。"""
        return internal_id in self._idle_paused

    def keepalive_last(self, internal_id: str) -> float:
        """上次成功保活时刻;无记录返回 0。"""
        return float(self._keepalive_last.get(internal_id, 0.0))

    def mark_keepalive(self, internal_id: str, session_key: str, *, now: float) -> bool:
        """按当前 key 推进保活时间,拒绝把迟到结果写进换代后的会话。"""
        if not self.is_idle_armed(internal_id) or self._cache.get(internal_id) != session_key:
            return False
        self._keepalive_last[internal_id] = now
        if self._store is not None:
            self._store.set_keepalive_last(internal_id, now)
        return True

    def _flush_activity_states(self) -> None:
        """把本批活动进展用一个事务写盘;没有待写项时零开销。"""
        if not self._activity_dirty:
            return
        rows = [
            (
                internal_id,
                self._last_activity[internal_id],
                self.is_idle_armed(internal_id),
                self.keepalive_last(internal_id),
            )
            for internal_id in sorted(self._activity_dirty)
            if internal_id in self._last_activity
        ]
        if self._store is not None:
            self._store.set_idle_states_batch(rows)
        self._activity_dirty.clear()
        self._activity_last_flush = time.monotonic()

    def _record_activity(self, internal_id: str, now: float, *, force: bool) -> None:
        """内存即时更新,持久化按全局 10 秒窗口合批;关键边界强制冲刷。"""
        self._last_activity[internal_id] = now
        self._idle_armed[internal_id] = True
        self._activity_dirty.add(internal_id)
        if force or time.monotonic() - self._activity_last_flush >= ACTIVITY_FLUSH_INTERVAL_SEC:
            self._flush_activity_states()

    def mark_activity(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
        *,
        now: float | None = None,
        force: bool = True,
    ) -> None:
        """登记一次真实活动并**打开**闲置动作资格。

        调用点:正常 chat 开始、有效进展与收尾。``force=True`` 立即冲刷本批,
        高频进展传 False,由全局 10 秒窗口合批;``now`` 供离线/测试注入。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        self._record_activity(
            internal_id, now if now is not None else time.time(), force=force
        )

    def mark_activity_group(self, adapter_name: str, group_id: str) -> None:
        """群级活动标记(push_message 用):群 session 固定共享,internal_id 即
        会话域+group+group_id 唯一形态(QQTPC 协议体现为 qqtpc+group+…)。

        真实 push 成功算一次允许计时的活动:刷新时间并打开资格。私聊 push 在
        调用方就提前返回(不进这里),不建立活动基准。
        """
        internal_id = self._get_internal_id(adapter_name, False, "", group_id)
        self._record_activity(internal_id, time.time(), force=True)

    def disarm_idle(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None = None,
        *,
        now: float | None = None,
    ) -> None:
        """重置空闲计时并**关闭**闲置动作资格(clear／compress 成功收口用)。

        关闭后 clear / compress / keepalive 三者都不再对这个会话动作,直到下一次
        真实活动(mark_activity)重新打开——重启后同样按库里的关闭状态恢复。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        self._set_idle_state(
            internal_id, now if now is not None else time.time(), armed=False
        )

    def set_idle_paused(
        self,
        adapter_name: str,
        is_private: bool,
        user_id: str,
        group_id: str | None,
        paused: bool,
        *,
        now: float | None = None,
    ) -> str:
        """/delay(paused=True)只暂停 clear;/resume(paused=False)恢复并重置计时。

        compress/keepalive 在暂停期间继续执行。``/resume`` 只把计时起点挪到现在,
        **不**改变资格:被 clear／compress 关掉资格的会话不能靠 /resume 偷偷变成 armed。
        返回 internal_id 供日志用。持久化到 session_keys.db。
        """
        internal_id = self._get_internal_id(adapter_name, is_private, user_id, group_id)
        if paused:
            self._idle_paused.add(internal_id)
        else:
            self._idle_paused.discard(internal_id)
            if internal_id in self._last_activity:
                self._set_idle_state(
                    internal_id,
                    now if now is not None else time.time(),
                    armed=self.is_idle_armed(internal_id),
                )
        if self._store is not None:
            self._store.set_idle_paused(internal_id, paused)
        return internal_id

    def idle_snapshot(
        self,
    ) -> list[tuple[str, tuple[str, bool, str, str | None], str, float]]:
        """全部**具备资格**且可参与闲置动作的会话快照(每会话一条)。

        返回 ``(internal_id, 真实组件, 当前 session key, 最后活动时刻)``:

        - 只挑 ``idle_armed`` 为真的会话:clear／compress 成功后资格立即关闭,
          重启后也按库里的关闭状态恢复,因此不会每拍重复清场、也不会替失活
          会话保活或压缩;
        - 没有活动记录的会话(旧库默认行)不出现,不做任何播种;
        - 存在暂停记录的会话仍保留在快照里，由扫描器按各自时间基准判定；
        - 组件必须是**真实 adapter**;业务域会话的真实 adapter 尚未随连接/路由
          恢复时不出条目,下一拍再试(等待语义,不猜旧协议)。

        计时判定交给调用方(统一闲置扫描器):它要给 clear / compress / keepalive
        各自的时间基准,不能在这里按单一阈值过滤。
        """
        out: list[tuple[str, tuple[str, bool, str, str | None], str, float]] = []
        for internal_id, last in self._last_activity.items():
            if not self.is_idle_armed(internal_id):
                continue
            comp = self._components_for(internal_id)
            if comp is None:
                continue
            key = self._cache.get(internal_id)
            if not key:
                continue
            out.append((internal_id, comp, key, last))
        return out

    def is_idle_snapshot_current(self, internal_id: str, session_key: str, last_activity: float) -> bool:
        return (self._cache.get(internal_id) == session_key and self.is_idle_armed(internal_id)
                and self._last_activity.get(internal_id) == last_activity)

    def current_session_key(self, internal_id: str) -> str | None:
        """按 internal_id 取当前 session key(定时动作换代后重新登记状态用)。"""
        return self._cache.get(internal_id)

    def clear_internal(self, internal_id: str, *, now: float | None = None) -> None:
        """按 internal_id 直接重置会话(T1 自动清用),不发任何用户可见提示。

        与 clear_session 同逻辑,但 key 渲染直接作用在传入的 internal_id 上,
        不经组件反解重算——组件反解出来的会话重算可能落到另一个 internal_id,导致
        原 id 的 generation 递增不持久化。
        换代后空闲计时归零并关闭资格:新会话要等下一次真实活动才重新参与闲置动作。"""
        # 与 clear_session 同口径：换代即删除旧代的上游会话绑定。
        previous_key = self._cache.get(internal_id)
        if previous_key is not None:
            self.forget_acp_session(previous_key)
        self._cache.pop(internal_id, None)
        self._push_watermark.pop(internal_id, None)  # 转录清空,增量推送水位归零
        self._context_floor.pop(internal_id, None)
        self._clear_cutoffs.pop(internal_id, None)
        gen = self._generation.get(internal_id, 0) + 1
        self._generation[internal_id] = gen
        self._cache[internal_id] = self._render_key(internal_id, gen)
        self._persist(internal_id)
        # 自动清场没有任何 cutoff：库里的水位行也要写假（旧行的 key 已换代作废，
        # 但旧 cutoff 标记必须显式清掉，不能被以后的重开误读）。
        self._write_push_watermark(
            internal_id, self._cache[internal_id], None, is_cutoff=False)
        # 自动清场同样确立边界：清场时刻库里的最大 m:id 及更早全部在旧上下文里。
        self._set_context_floor(
            internal_id, self._cache[internal_id], self._seed_context_floor(internal_id)
        )
        # 业务域会话优先按当前连接/路由解析真实 adapter 再推进交付代际。
        comp = self._components_for(internal_id)
        if comp is not None:
            self._fence_delivery_generation(*comp)
        self._set_idle_state(
            internal_id, now if now is not None else time.time(), armed=False
        )
        logger.info(f"[SESSION] T1 空闲自动重置: {internal_id} (generation={gen})")

# 全局会话管理器
session_manager = SessionManager()
