"""In-flight 调用追踪 + 排队/合并重燃支持。

修同一 (adapter, group_id|user_id) 上事件 task 并发调 chat() 的 bug:
in-flight 时新消息不占并发,只排队;当前一发完成后按顺序接力。

线程安全:**否**。预设单线程 asyncio 事件循环,与 ActiveSessionManager 一致。

队列化:pending 从“单槽 latest-wins”改成
“委托队列 + 闲聊跟进槽”。委托=私聊消息或群聊 addressed_to_bot 的 @;
不同委托人的 @ 各自排队(总上限 2),同一委托人重复 @ 只留一份并拼接内容;
非委托的旁观消息合并到一个跟进触发,不占委托槽。
队列满丢弃新委托并记录节流日志。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from nonebot import logger

from .log_throttle import throttled_info
from .message_buffer import BufferedMessage
from .message_origin import MessageOrigin, MessageSource

if TYPE_CHECKING:
    from nonebot.adapters import Bot
    from nonebot_plugin_alconna import Target

# Refire 链最大深度。超过则清空队列并释放 slot,等下一个新触发。
# 一次 burst 最多产出 1(主回) + MAX_REFIRE_DEPTH(链尾)= 4 发回复。
MAX_REFIRE_DEPTH = 3

# 委托排队上限(同日由 3 调 2):同一 target 最多 2 条委托;
# 同一委托人同时在队只留 1 条(后来的拼进这条)。超出上限的新委托直接丢,
# 防止“队列积压 = 一条消息补跑一次 LLM turn”。
# 容量数学(一波爆发 = 1 主 turn + MAX_REFIRE_DEPTH 3 层接力 = 4 发):
# 2 委托 + 1 闲聊 followup 正好消化完,深度门不浪费也不冲掉委托。
# 本值与 MAX_REFIRE_DEPTH 可调,缺省取低只为保证换任何模型都不出问题。
MAX_PENDING_COMMISSIONS = 2
MAX_PENDING_PER_USER = 1


def make_inflight_key(
    adapter: str, is_private: bool, user_id: str, group_id: str | None
) -> tuple[str, str]:
    """inflight/scope 键的单一构造函数(tuple 形)。

    键形(QQTPC 身份统一批):
      - 群: (session_domain(adapter), "group:<group_id>")
      - 私聊: (session_domain(adapter), "private:<user_id>")
    OneBot v11/v12、Milky、icqq 归一到 ``qqtpc``——协议切换不产生第二个在跑槽;
    官方 QQ 与未登记平台保持自己的标签。group_id 缺省(None)回落空串;私聊恒用
    user_id(group_id 不参与)。同一键用于在途队列、防抖与触发前的忙碌检查。
    """
    from .session import session_domain

    scope = "private" if is_private else "group"
    scope_id = user_id if is_private else (group_id or "")
    return (session_domain(adapter), f"{scope}:{scope_id}")


@dataclass(frozen=True)
class PendingRoute:
    bot: Bot
    target: Target
    mode: Literal['passive', 'reactive']

    def same_destination(self, other: PendingRoute | None) -> bool:
        return other is not None and self.bot is other.bot and self.target == other.target


@dataclass
class PendingEntry:
    """In-flight 期间排队的消息及触发元数据。

    pending 不裸存 BufferedMessage——单独抽 PendingEntry 是为了跨 turn 边界
    保留几个 plumbing 决策所需要的事实:
      - 这条排队消息原本是不是直说(direct)
      - 它是否被平台确认为“冲 bot 说的”(寻址与直说是两个事实,不互相派生:
        synth 事件可以 direct 而不寻址，私聊每条都 direct 也不寻址)
      - 它的原始 adapter 侧 message_id(用于失败时贴 emoji notice)
      - 它自己的 ephemeral 无窗判定(接力链按条目读,不再透传发包 turn 的值)
    """

    msg: BufferedMessage
    is_direct: bool
    original_msg_id: str | int | None = None
    # 默认 False 是安全方向:漏传只会让模型自己判归属,不会错误断言“这条冲你说的”。
    addressed_to_bot: bool = False
    # 条目自带无窗判定——冷窗关键词 turn
    # 运行中排队的 addressed 委托此前会被以 ephemeral=True 接力跑掉(不读钉锚 +
    # 二次 trigger 窗口)。默认 False 同样是安全方向:漏传按“有窗”跑,
    # 至多被 _run_reactive_turn 入口的 get_if_trigger_alive 挡下,不会错误开新窗。
    ephemeral: bool = False
    # 拆批 fragments 序列(alive/103 §14.2;alive/104 起恒为列表):本条目覆盖的
    # 有序真实碎片(各自插件 m:id/发送者/媒体),接力时呈递拆回真实消息序列。
    # 恒为 list 且长度 ≥1:缺序列=只有这一条消息,构造时以 msg 的独立呈递副本
    # 播种,不再有 None 语义,也没有“一侧缺序列整批回退首条身份”的分支。
    # 聚合 msg 入队时剥掉表情包,碎片仍保留原文与媒体清单供按号召回。
    # 碎片不得与聚合 msg 共用可变对象,否则合并会改写首条碎片的身份与正文。
    fragments: list[BufferedMessage] = field(default_factory=list)
    route: PendingRoute | None = None
    # 在维护闸（/clear、/compact 等）关闭期间排入的条目；/clear 换代时可随新代保留。
    held_during_maintenance: bool = False

    def __post_init__(self) -> None:
        # 播种:调用方没给序列(含沿用旧 None 形参)时本条目就是单条消息。
        # 复制一层列表,并把任何与聚合 msg 同对象的行改成独立副本:后续
        # _merge_pending_message 会原地更新 msg 的批级来源/正文,绝不能污染成分。
        fragments = [replace(row) if row is self.msg else row for row in (self.fragments or ())]
        self.fragments = fragments or [replace(self.msg)]


def _merge_fragments(
    old_frags: list[BufferedMessage],
    new_frags: list[BufferedMessage],
) -> list[BufferedMessage]:
    """按序追加两侧碎片序列。

    两侧序列恒非空(构造时播种),因此没有“缺序列回退 None”分支;
    也不做去重或同人相邻折叠——逐段时序与来路原样保留。
    """
    return [*old_frags, *new_frags]


@dataclass
class InflightSlot:
    started_at: int
    delivery_generation: int | None = None
    reply_batch_busy: bool = False
    maintenance_depth: int = 0
    turn_active: bool = True
    live_user_id: str | None = None
    live_bot_self_id: str | None = None
    # 非委托旁观触发:只留最新一条,turn 结束后补一次跟进即可。
    followup: PendingEntry | None = None
    # 委托触发:按到达顺序 FIFO;同一委托人重复触发合并进已排队条目。
    commissions: deque[PendingEntry] = field(default_factory=deque)


def _strip_stickers_for_queue(msg: BufferedMessage) -> BufferedMessage:
    """入队前剥掉表情包:sticker_urls 置空,文本补一个 [表情包] 占位。

    队列不承载表情包:表情包的生命周期止步于 perception
    层——到达时已入库留字节、buffer 留占位,模型可经 get_message_images 召回;
    聚合条目只携带“有表情包”的文本占位;原始媒体仍可按碎片的消息号召回。
    """
    if not msg.sticker_urls:
        return msg
    return replace(msg, sticker_urls=[], content=(msg.content + " [表情包]").strip())


def _merge_pending_message(old: BufferedMessage, new: BufferedMessage) -> None:
    """排队消息并入旧条目:只更新批级事实,不再表达身份。

    聚合正文里同一来源的碎片按序拼接,
    保证跨条文本不丢;一旦这次合并产生混合来源,正文保留首条原文、不再拼接——
    混合批的逐段身份由 fragments 逐行呈递；若需回退单行聚合正文，才在内部附带必要标识，不额外构造手工分段标签
    之类手写分界(它们是昵称轨与字段轨的混血,表达不了三段以上混合)。

    图片 URL 追加去重;ts 取最新(批级时间，不是委托出队水位);original_msg_id 由
    调用方保留首个非空(与 msg.id 首条同源)。reply_to_ts 目前全空,
    仍取最新值,避免未来启用后旧 None 盖掉新值。

    表情包不并入(队列不承载表情包):new 带的 sticker 只折算成一个 [表情包]
    文本占位拼进内容,URL 不并入聚合条目。

    归属不被后到者覆盖——旧实现无条件 old.nickname = new.nickname,跨发送者
    合并(followup 槽)会渲染出“昵称是B id是A”的错配发言者。现在 nickname 只在
    同发送者合并时刷新,跨发送者的逐段归属由 fragments 各自承担,批级留首条。
    """
    same_user = new.user_id == old.user_id
    new_text = (new.content or "").strip()
    if new.sticker_urls:
        new_text = (new_text + " [表情包]").strip()
    merged_origin = MessageOrigin.merge(old.origin, new.origin)
    if new_text and merged_origin.source is not MessageSource.MIXED:
        old_text = (old.content or "").strip()
        # 聚合正文标注后到者;模型当前行由 fragments 保留各自身份。
        speaker_prefix = "" if same_user else f"{new.nickname or new.user_id}: "
        incoming_text = f"{speaker_prefix}{new_text}"
        old.content = f"{old_text}\n{incoming_text}" if old_text else incoming_text
    # 只合并普通图片:委托带图接力后仍要看图是真实需求,sticker 见上方说明。
    for field_name in ("image_urls",):
        incoming = list(getattr(new, field_name) or [])
        if incoming:
            merged = list(getattr(old, field_name) or [])
            merged.extend(u for u in incoming if u not in merged)
            setattr(old, field_name, merged)
    old.ts = new.ts
    if same_user:
        old.nickname = new.nickname
    old.reply_to_ts = new.reply_to_ts
    # 来源只在值对象中合并;混合/系统聚合体不再借用首条消息的寻址身份(无号律)。
    old.origin = merged_origin
    if old.origin.id_required_none:
        old.id = None
        old.qq_message_id = None


class InflightRegistry:
    """per-target 非阻塞 busy 标记 + 排队单元。

    Key 约定(构造统一走 make_inflight_key,勿手拼):
      - 群: (adapter, "group:<group_id>")
      - 私聊: (adapter, "private:<user_id>")

    入队规则:
      - 空 slot → 占位,返回 'entered'
      - commission=True(委托):同一 user_id 已在队 → 拼接内容,返回 'queued';
        新委托人且队列未满 → 追加,返回 'queued';队列满 → 不丢旧委托,丢本条,
        返回 'queue_full'
      - commission=False(旁观/闲聊):合并到 followup 槽,返回 'queued'
      - 表情包不入队:sticker_urls 入队即剥,
        折算成 [表情包] 文本占位;字节在 perception 层已入库,召回不受影响

    不持有任何 asyncio.Task 引用 —— 重燃由 caller 用 create_task 自己接手,
    registry 只负责“现在有没有人在跑”+“跑完后下一发是谁”两个状态。
    """

    def __init__(self) -> None:
        self._slots: dict[tuple[str, str], InflightSlot] = {}

    def peek_followup(self, key: tuple[str, str]) -> PendingEntry | None:
        """非破坏性读 followup 槽条目（无则 None），steer 注入期间条目留在槽里防丢。"""
        slot = self._slots.get(key)
        return slot.followup if slot is not None else None

    def set_reply_batch_busy(self, key: tuple[str, str], busy: bool) -> None:
        """复用执行槽挡住当前发送批期间的 steer；不另建输入队列。"""
        slot = self._slots.get(key)
        if slot is not None:
            slot.reply_batch_busy = busy

    def reply_batch_busy(self, key: tuple[str, str]) -> bool:
        slot = self._slots.get(key)
        return slot is not None and (slot.reply_batch_busy or slot.maintenance_depth > 0)

    def enter_maintenance_gate(
        self,
        key: tuple[str, str],
        *,
        now_ms: int,
        retire_pending: bool = False,
    ) -> None:
        """在维护窗口（/clear、/compact、自动压缩／清理前记忆收集）期间闭闸，阻止新轮与 steer。"""
        slot = self._slots.get(key)
        if slot is None:
            slot = InflightSlot(
                started_at=now_ms,
                maintenance_depth=1,
                turn_active=False,
            )
            self._slots[key] = slot
        else:
            slot.maintenance_depth += 1
        if retire_pending:
            slot.commissions.clear()
            slot.followup = None

    def is_maintenance_locked(self, key: tuple[str, str]) -> bool:
        slot = self._slots.get(key)
        return slot is not None and slot.maintenance_depth > 0

    def exit_maintenance_gate(self, key: tuple[str, str]) -> PendingEntry | None:
        """解除维护闸：若无在跑 turn 且队列非空，返回下一条待接力条目并移交 turn 占位。"""
        slot = self._slots.get(key)
        if slot is None:
            return None
        slot.maintenance_depth = max(0, slot.maintenance_depth - 1)
        if slot.maintenance_depth > 0:
            return None
        if slot.turn_active:
            return None
        pending = self.pop_next_pending(key, after_ts=0)
        if pending is None:
            self._slots.pop(key, None)
            return None
        slot.turn_active = True
        return pending

    def live_user_id(self, key: tuple[str, str]) -> str | None:
        slot = self._slots.get(key)
        return slot.live_user_id if slot is not None else None

    def live_bot_self_id(self, key: tuple[str, str]) -> str | None:
        slot = self._slots.get(key)
        return slot.live_bot_self_id if slot is not None else None

    def set_live_turn(
        self,
        key: tuple[str, str],
        *,
        user_id: str | None = None,
        bot_self_id: str | None = None,
    ) -> None:
        slot = self._slots.get(key)
        if slot is None:
            return
        if user_id is not None:
            slot.live_user_id = user_id
        if bot_self_id is not None:
            slot.live_bot_self_id = bot_self_id

    def steer_pending(self, key: tuple[str, str]) -> list[PendingEntry]:
        """当前槽快照；排空发送批时按委托 FIFO → followup 顺序尝试释放。"""
        slot = self._slots.get(key)
        if slot is None:
            return []
        return [*slot.commissions, *([slot.followup] if slot.followup is not None else [])]

    def contains_pending(self, key: tuple[str, str], entry: PendingEntry) -> bool:
        return any(item is entry for item in self.steer_pending(key))

    def settle_pending(self, key: tuple[str, str], entry: PendingEntry) -> None:
        """按对象身份结算已呈递条目，绝不碰后来并入的行或别的条目。"""
        slot = self._slots.get(key)
        if slot is not None:
            slot.commissions = deque(item for item in slot.commissions if item is not entry)
            self.settle_followup(key, entry)

    def settle_followup(self, key: tuple[str, str], entry: PendingEntry) -> None:
        """steer 注入成功后结算：仅当槽里是同一个条目（identity）才摘除。"""
        slot = self._slots.get(key)
        if slot is not None and slot.followup is entry:
            slot.followup = None

    @staticmethod
    def _merge_into_followup(
        slot: InflightSlot,
        entry: PendingEntry,
        current_msg: BufferedMessage,
        *,
        is_direct: bool,
        addressed_to_bot: bool,
        ephemeral: bool,
        original_msg_id: str | int | None,
        route: PendingRoute | None,
    ) -> None:
        if slot.followup is not None:
            merged_fragments = _merge_fragments(slot.followup.fragments, entry.fragments)
            _merge_pending_message(slot.followup.msg, current_msg)
            slot.followup.is_direct = slot.followup.is_direct or is_direct
            slot.followup.addressed_to_bot = slot.followup.addressed_to_bot or addressed_to_bot
            slot.followup.ephemeral = slot.followup.ephemeral and ephemeral
            if slot.followup.original_msg_id is None and (
                (route is None and slot.followup.route is None)
                or (route is not None and route.same_destination(slot.followup.route))
            ):
                slot.followup.original_msg_id = original_msg_id
            slot.followup.fragments = merged_fragments
        else:
            slot.followup = entry

    def advance_delivery_generation(
        self,
        key: tuple[str, str],
        generation: int,
        *,
        promote_maintenance: bool = False,
    ) -> None:
        """Retire pending work without releasing the slot owned by the running turn."""
        slot = self._slots.get(key)
        if slot is None or (slot.delivery_generation is not None and generation <= slot.delivery_generation):
            return
        slot.delivery_generation = generation

        def current(entry: PendingEntry) -> bool:
            if promote_maintenance and entry.held_during_maintenance:
                entry.msg.delivery_generation = generation
                for frag in entry.fragments:
                    frag.delivery_generation = generation
                entry.held_during_maintenance = False
                return True
            stamp = entry.msg.delivery_generation
            return stamp is not None and stamp >= generation

        slot.commissions = deque(entry for entry in slot.commissions if current(entry))
        if slot.followup is not None and not current(slot.followup):
            slot.followup = None

    def try_enter(
        self,
        key: tuple[str, str],
        current_msg: BufferedMessage,
        *,
        is_direct: bool,
        original_msg_id: str | int | None,
        now_ms: int,
        addressed_to_bot: bool = False,
        ephemeral: bool = False,
        commission: bool = False,
        fragments: list[BufferedMessage] | None = None,
        route: PendingRoute | None = None,
    ) -> Literal["entered", "queued", "queue_full"]:
        """无 slot → 占位 started_at=now_ms,返回 'entered';否则按规则入队。

        fragments 缺省(None)由 PendingEntry 播种成 [本条];调用方仍可沿用
        None 形参,但队列条目恒持有非空列表。
        """
        slot = self._slots.get(key)
        generation = current_msg.delivery_generation
        if slot is None:
            raw_self_id = getattr(route.bot, "self_id", None) if route is not None else None
            bot_self_id = str(raw_self_id) if isinstance(raw_self_id, (str, int)) and str(raw_self_id) else None
            self._slots[key] = InflightSlot(
                started_at=now_ms,
                delivery_generation=generation,
                live_user_id=getattr(current_msg, "user_id", None),
                live_bot_self_id=bot_self_id,
            )
            return "entered"
        if generation is not None:
            if slot.delivery_generation is not None and generation < slot.delivery_generation:
                # Not admitted; the caller must not start a turn for this retired input.
                return "queued"
            self.advance_delivery_generation(key, generation)

        # 队列不承载表情包:入队即剥,占位文本保留语义。
        # 注意只影响排队路径——entered 分支不落 current_msg,当轮 turn 的
        # sticker vision 走 dispatch 直传的函数参数,不受本剥离影响。
        current_msg = _strip_stickers_for_queue(current_msg)
        entry = PendingEntry(
            msg=current_msg,
            is_direct=is_direct,
            original_msg_id=original_msg_id,
            addressed_to_bot=addressed_to_bot,
            ephemeral=ephemeral,
            fragments=list(fragments) if fragments else [],
            route=route,
            held_during_maintenance=slot.maintenance_depth > 0,
        )

        if not commission:
            # 旁观闲聊也不 latest-wins 了(“正常任务会被打趣驱逐”):
            # 已在队则把内容拼进同一跟进单,触发归属保留首条,文本/媒体不丢;
            # 它只承诺补一次跟进判断，真正的控制取舍由该轮 submit_control 登记。
            self._merge_into_followup(
                slot,
                entry,
                current_msg,
                is_direct=is_direct,
                addressed_to_bot=addressed_to_bot,
                ephemeral=ephemeral,
                original_msg_id=original_msg_id,
                route=route,
            )
            return "queued"

        for queued in slot.commissions:
            if (
                queued.msg.user_id == current_msg.user_id
                and queued.held_during_maintenance == entry.held_during_maintenance
                and ((route is None and queued.route is None) or (route is not None and route.same_destination(queued.route)))
            ):
                merged_fragments = _merge_fragments(queued.fragments, entry.fragments)
                _merge_pending_message(queued.msg, current_msg)
                queued.is_direct = queued.is_direct or is_direct
                queued.addressed_to_bot = queued.addressed_to_bot or addressed_to_bot
                # 同上:ephemeral 取与,防“一条有窗片段被无窗语义跑掉”。
                queued.ephemeral = queued.ephemeral and ephemeral
                # 同 followup 槽：来源保留首条，与 msg.id 首条同源（alive/103）。
                if queued.original_msg_id is None:
                    queued.original_msg_id = original_msg_id
                queued.fragments = merged_fragments
                return "queued"
        if len(slot.commissions) >= MAX_PENDING_COMMISSIONS:
            if slot.reply_batch_busy:
                # 发送批期间暂存进已有 followup 合并槽，不因原委托上限丢掉可 steer 的消息；
                # 逐行身份与媒体由 fragments 保留。
                self._merge_into_followup(
                    slot,
                    entry,
                    current_msg,
                    is_direct=is_direct,
                    addressed_to_bot=addressed_to_bot,
                    ephemeral=ephemeral,
                    original_msg_id=original_msg_id,
                    route=route,
                )
                return "queued"
            # queue_full 静默丢弃是设计定案(勿“修”成贴表情/报错):
            # 反馈表情用户看不明白、还可能被刺激反复 @ 刷屏;委托被丢用户自己会察觉
            # 再找 bot。代价不对称,静默是对的。
            # 补同因节流观测:丢弃方此前无任何对账/观测通道,排障时无法定位。
            throttled_info(
                f"gate.queue_full:{key[0]}:{key[1]}",
                f"[ACP inflight] 委托队列已满丢弃新委托 key={key}(已在队 {len(slot.commissions)} 条)",
            )
            return "queue_full"
        slot.commissions.append(entry)
        return "queued"

    def peek_next_pending(self, key: tuple[str, str], *, after_ts: int) -> PendingEntry | None:
        """非破坏读“下一发是谁”——与 pop_next_pending 同判据,但不摘除。

        用途:turn 收尾要先知道槽里还有没有
        下一发,才能决定要不要等聚合窗;而 pop 会把条目取走,判据只能是非破坏读。
        委托按入队顺序；仅旁观跟帖按 after_ts 跳过陈旧项。返回非 None 只表示
        “有货”;真正的取队仍必须走 pop_next_pending。
        """
        slot = self._slots.get(key)
        if slot is None:
            return None
        if slot.commissions:
            return slot.commissions[0]
        if slot.followup is not None and slot.followup.msg.ts > after_ts:
            return slot.followup
        return None

    def pop_next_pending(self, key: tuple[str, str], *, after_ts: int) -> PendingEntry | None:
        """取下一发接力。委托 FIFO 优先;没有委托才轮到闲聊跟进槽。

        合批不改变委托的入队位置；当前 turn 只拿走自己的条目及 fragments。
        A1→B1→A2 合成 A1+A2 后，A2 的时间不能证明 B1 也被覆盖。
        after_ts 仅用于旁观跟帖的既有时序门控。
        返回 None 不代表必须 exit——调用方确认没有下一发后才 exit。
        """
        slot = self._slots.get(key)
        if slot is None:
            return None
        if slot.commissions:
            return slot.commissions.popleft()
        if slot.followup is not None:
            entry = slot.followup
            slot.followup = None
            if entry.msg.ts > after_ts:
                return entry
            logger.info(f"[ACP inflight] 丢弃 1 条陈旧跟帖 key={key}(已被当前 turn 覆盖)")
        return None

    def exit(self, key: tuple[str, str]) -> None:
        """释放 slot。维护闸持有期间只结束 turn 占位，不拆除槽体。"""
        slot = self._slots.get(key)
        if slot is None:
            return
        if slot.maintenance_depth > 0:
            slot.turn_active = False
            return
        self._slots.pop(key, None)

    def is_inflight(self, key: tuple[str, str]) -> bool:
        """该 key 上是否有正在跑的 turn。T1 空闲重置的“执行中绝不清”判据。"""
        return key in self._slots
