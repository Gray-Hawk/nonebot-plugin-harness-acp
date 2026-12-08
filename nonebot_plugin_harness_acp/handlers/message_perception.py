"""
感知入库域:priority=1 perception matcher、消息入库 MessageBuffer + BotRegistry、
event→db id 挂号/领号传递桥、防抖碎片载荷合并。
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from weakref import ReferenceType, ref

import nonebot_plugin_alconna as alconna
from nonebot import logger, on_message
from nonebot.adapters import Bot, Event

from .. import mcp as _mcp
from ..core import platform_compat, qqtpc_api
from ..core.group_profile import sync_buddy_to_group
from ..core.message_buffer import BufferedMessage
from ..core.message_origin import MessageOrigin
from ..core.misc_config import load_misc_config
from ..utils import get_adapter_name

from .message_ingress import _extract_sender_nickname, _now_ms, _resolve_local_reply_id
from .message_media import (
    ForwardDisplay,
    _collect_at_placeholders,
    _collect_at_targets,
    _collect_file_placeholders,
    _collect_nontext_placeholders,
    _collect_video_placeholders,
    _compose_quote_prefix,
    _extract_file_entries,
    _extract_forward_full,
    _extract_image_urls,
    _extract_replied_media,
    _extract_sticker_urls,
    _file_registration_cap,
    _forward_full_for_store,
    _remaining_file_slots,
    _summarize_forward,
)


perception_message = on_message(priority=1, block=False)


@dataclass(frozen=True)
class _CommittedMedia:
    """The exact media index accepted by MessageBuffer, in its original order."""

    image_urls: tuple[str, ...]
    sticker_urls: tuple[str, ...]
    quote_image_urls: tuple[str, ...]
    quote_sticker_urls: tuple[str, ...]
    forward_image_urls: tuple[str, ...]
    file_entries: tuple[Mapping[str, object], ...]
    own_file_count: int
    unregistered_video_labels: tuple[str, ...]
    forward: ForwardDisplay | None


# perception → 主 handler 的 db id 传递桥(定案,B 方案)。
# 两 matcher(priority=1 perception / priority=98 主 handler)state 隔离,
# 有平台投递身份时按接收 bot / 会话交接 db id；持久附件拒绝回执仍绑定 Event。
# 合并/剥皮/接力全程 id 跟随条目,渲染贴号直接读条目,不再“偷看 buffer 尾部”
# (旧桥 _peek_current_message_row 已拆:接力场景 db 尾部≠当前消息,必错标)。
_EVENT_DB_ID_TTL_S = 60.0
_event_db_id_cache: dict[tuple[str, object], tuple[int, float, ReferenceType[Event] | None, _CommittedMedia | None]] = {}
_DUPLICATE_FILE_EVENT = 0  # SQLite message ids are positive.
# Omitted legacy trigger argument differs from an admitted event with no row.
UNSPECIFIED_TRIGGER = object()


def _event_db_key(adapter_name: str, event_msg_id) -> tuple[str, object] | None:
    return qqtpc_api.event_receipt_key(adapter_name, event_msg_id)


def _register_event_db_id(adapter_name: str, event_msg_id, db_id: int | None,
                          media: _CommittedMedia | None = None) -> None:
    key = _event_db_key(adapter_name, event_msg_id)
    if key is None or db_id is None:
        return
    _event_db_id_cache[key] = (
        db_id,
        time.monotonic() + _EVENT_DB_ID_TTL_S,
        ref(event_msg_id) if isinstance(event_msg_id, Event) and key[1] == id(event_msg_id) else None,
        media,
    )
    if len(_event_db_id_cache) > 256:
        now_mono = time.monotonic()
        for k, (_, exp, receipt, _) in list(_event_db_id_cache.items()):
            if exp > now_mono and (receipt is None or receipt() is not None):
                continue
            _event_db_id_cache.pop(k, None)



def _peek_event_db_id(adapter_name: str, event_msg_id) -> int | None:
    """读取本事件的真实 db id 但不领走；占位渲染与后续条目构造可共用。"""
    return _read_event_db_id(adapter_name, event_msg_id, claim=False)


def _claim_event_db_id(adapter_name: str, event_msg_id) -> int | None:
    """领号；领不到(合成消息/缓存 miss)返 None。"""
    return _read_event_db_id(adapter_name, event_msg_id, claim=True)


def _read_event_receipt(adapter_name: str, event_msg_id, *, claim: bool = False):
    key = _event_db_key(adapter_name, event_msg_id)
    if key is None:
        return None
    hit = _event_db_id_cache.get(key)
    if hit is None:
        return None
    _, exp, receipt, _ = hit
    # Object addresses can be reused after GC; the weak reference proves identity.
    if exp <= time.monotonic() or (receipt is not None and receipt() is not event_msg_id):
        return None
    if claim:
        _event_db_id_cache.pop(key, None)
    return hit


def _read_event_db_id(adapter_name: str, event_msg_id, *, claim: bool) -> int | None:
    hit = _read_event_receipt(adapter_name, event_msg_id, claim=claim)
    return hit[0] if hit else None


def _platform_receipt_id(adapter_name, bot, target, message_id):
    return qqtpc_api.platform_receipt_id(adapter_name, bot, target, message_id)


@dataclass(frozen=True)
class InboundReplay:
    adapter: str
    receipt_id: object | None
    delivery_id: object | None = None
    exact_event: Event | None = None
    message_id: str | int | None = None

    def _claim(self, stage: str, *, check_only: bool = False) -> bool:
        # A confirmed persistent replay never reaches business logic. A
        # missing row is not proof of a replay; claim delivery independently.
        if self.exact_event is not None and _peek_event_db_id(self.adapter, self.exact_event) == _DUPLICATE_FILE_EVENT:
            return False
        return platform_compat.claim_delivery(
            stage, self.adapter, self.delivery_id, check_only=check_only,
        )

    def claim_perception(self) -> bool:
        return self._claim("perception")

    def begin_chat(self) -> bool:
        # Keep the early same-route claim: even a non-triggering group message
        # must not later dispatch as chat just because the window has opened.
        return self.claim_interaction(check_only=True) and self._claim("chat-attempt")

    def claim_interaction(self, *, check_only: bool = False) -> bool:
        # Command and chat share one business claim, independent of storage.
        return self._claim("interaction", check_only=check_only)

    def claim_row(self) -> int | None:
        return _claim_event_db_id(self.adapter, self.receipt_id) or None

    def peek_committed_row(self) -> tuple[int | None, _CommittedMedia | None]:
        hit = _read_event_receipt(self.adapter, self.receipt_id)
        return (hit[0], hit[3]) if hit is not None and hit[0] > 0 else (None, None)

    def reject_persistent_replay(self) -> None:
        # Keep the first delivery's positive receipt on the very same Event.
        if self.exact_event is not None and _peek_event_db_id(self.adapter, self.exact_event) is None:
            _register_event_db_id(self.adapter, self.exact_event, _DUPLICATE_FILE_EVENT)

    def record_committed_row(self, db_id: int, media: _CommittedMedia) -> None:
        _register_event_db_id(self.adapter, self.receipt_id, db_id, media)
        if self.exact_event is not None and self.exact_event is not self.receipt_id:
            _register_event_db_id(self.adapter, self.exact_event, db_id, media)


def inbound_replay(bot: Bot, event: Event, target=None) -> InboundReplay:
    adapter = get_adapter_name(target if target is not None else bot)
    identity = qqtpc_api.delivery_identity(bot, event, target, adapter_name=adapter)
    return InboundReplay(
        identity.adapter, identity.receipt_id, identity.delivery_id, identity.exact_event, identity.message_id,
    )


@perception_message.handle()
async def handle_perception(bot: Bot, event: Event):
    """记录消息到 MessageBuffer + 维护 BotRegistry。"""
    if _mcp.message_buffer is None or _mcp.bot_registry is None:
        return

    try:
        target = alconna.get_target()
        adapter_name = get_adapter_name(target)
        user_id = event.get_user_id()
    except Exception:
        return

    if user_id == str(bot.self_id):
        return

    try:
        uni_msg = alconna.UniMessage.generate_without_reply(event=event, bot=bot)
    except Exception:
        return

    msg_text = uni_msg.extract_plain_text().strip()
    image_urls = await _extract_image_urls(uni_msg, bot, adapter_name)
    # 收藏表情也入库(kind='sticker'):看过即焚会让历史里的 [表情包] 占位
    # 永远无法召回字节。是否当轮喂模型仍由 media_config.sticker_vision_enabled 门控,
    # 入库与内联是两件独立的事。
    sticker_urls = await _extract_sticker_urls(uni_msg, bot, adapter_name)
    # 引用图也入库(kind='quote',规划书 §8):提取路径与触发 handler 同源。
    # 此前 perception 不取引用——引用图只进触发轮临时载荷、不落库,历史行/召回拿不到
    # (事故根因之一:图文混合的引用只呈递文字)。
    replied = await _extract_replied_media(event, bot, adapter_name=adapter_name)
    quote_image_urls = list(replied.image_urls)
    # 引用里的 QQ 大表情与引用图分开入库(kind='quote_sticker'):纯表情引用此前
    # 在 content 里只剩空前缀,历史行/召回看不到“引用了哪个表情”。
    quote_sticker_urls = list(replied.sticker_urls)
    nickname = _extract_sender_nickname(event, adapter_name) or user_id

    # 文本太长截断(入库与渲染共用 history_text_max_chars,取消“入库 200、渲染 800”双层口径)
    max_len = load_misc_config().history_text_max_chars
    if msg_text and len(msg_text) > max_len:
        msg_text = msg_text[:max_len] + "..."

    if image_urls:
        placeholder = " [图片]"
        msg_text = (msg_text + placeholder) if msg_text else placeholder.strip()

    file_cap = _file_registration_cap()
    file_entries = _extract_file_entries(uni_msg, cap=file_cap)
    own_file_count = len(file_entries)

    # B-0: 非文本段占位；文件/视频标签等入库拿到真实 db id 后单独补写。
    # 视频占位与文件 ref 同一编号组，压到落库后一起追加，保持“ref → 未登记占位”次序。
    nontext_placeholders = _collect_nontext_placeholders(
        uni_msg, file_entries=file_entries, include_files=False, include_videos=False
    )
    video_placeholders = _collect_video_placeholders(uni_msg, file_entries)
    if nontext_placeholders:
        suffix = " ".join(nontext_placeholders)
        msg_text = (msg_text + " " + suffix) if msg_text else suffix

    # At 段回填:plain_text 默认丢 At,补回让历史里 "@C 你看" 这类指向可读
    # 传 event + bot_self_id 让 helper 检测“OneBot v11 _check_at_me 剥走的 @bot”并补回
    at_placeholders = _collect_at_placeholders(uni_msg, event=event, bot_self_id=str(bot.self_id))
    # 结构化 @ 目标与上面同一批 At 段:落库的事实用它,渲染端的“有人@我”
    # 只查这份集合,不解析 content(正文手打 @ / 引用转述不会误标)。
    at_user_ids = _collect_at_targets(uni_msg, event=event, bot_self_id=str(bot.self_id))
    if at_placeholders:
        suffix = " ".join(at_placeholders)
        msg_text = (msg_text + " " + suffix) if msg_text else suffix

    # B-1.1: 合并转发提取 (perception 入站存 summary 版,避免 buffer 膨胀)。
    # 同一次 get_forward_msg 响应内兼收 image 段 URL(kind='forward_image',只注册发号、
    # 不内联);base = own + sticker + quote,号即该图在本条 message_images 的 idx。
    forward_base = len(image_urls) + len(sticker_urls) + len(quote_image_urls) + len(quote_sticker_urls)
    displays: list[ForwardDisplay] = []
    forward_full, forward_image_urls, forward_video_entries = await _extract_forward_full(
        uni_msg, bot, adapter_name=adapter_name, number_base=forward_base,
        file_idx_base=own_file_count,
        file_slots=_remaining_file_slots(own_file_count, file_cap),
        capture_display=displays,
    )
    # 合并转发里的视频与文件/普通视频共用 m:<mid>#f<idx> 编号：落库前先接在
    # 本条消息已有引用行之后，落库后由 _collect_file_placeholders 统一补占位。
    if forward_video_entries:
        file_entries.extend(dict(entry, source='forward') for entry in forward_video_entries)
    if forward_full is not None:
        summary = _summarize_forward(forward_full)
        msg_text = f"{msg_text}\n{summary}" if msg_text else summary

    if not msg_text and not image_urls and not quote_image_urls and not quote_sticker_urls and not forward_image_urls and not file_entries and not video_placeholders:
        return

    # 引用前缀与主 handler 同源调
    # _compose_quote_prefix——历史行/换窗口后“谁引用了谁、引文是什么”不再只活在当轮。
    # 拼在文本截断与空内容闸门之后:前缀绝不被 history_text_max_chars 截掉,
    # 也不改变“本条有无自身内容”的入库判定(纯引用空体消息维持不落库)。
    quote_prefix = _compose_quote_prefix(replied, len(image_urls) + len(sticker_urls))
    if quote_prefix:
        msg_text = f"{quote_prefix} {msg_text}".strip()
    # 被引消息的插件 m:id：平台号在本会话范围内反查；查不到 None（渲染期保守回退）。
    # 前缀长度一并记下，渲染期按这个精确边界替换成精简引用，绝不动用户手打正文。
    reply_to_msg_id = _resolve_local_reply_id(
        _mcp.message_store, adapter_name,
        None if target.private else target.id, replied.msg_id,
        owner_user_id=user_id if target.private else None,
    )
    quote_prefix_len = len(quote_prefix) if quote_prefix else None

    now = _now_ms()
    group_id = None if target.private else target.id
    replay = inbound_replay(bot, event, target)
    # The native message number is stored separately from the delivery fingerprint.
    qq_message_id = qqtpc_api.extract_message_id(replay.message_id)
    attachment_identity = None
    for entry in file_entries:
        bound = qqtpc_api.bind_attachment(entry, bot=bot, message_id=qq_message_id)
        if attachment_identity is None:
            attachment_identity = bound
    store = _mcp.message_store
    # No await between this lookup and append; perception writers share the NB loop.
    if attachment_identity is not None and store is not None and attachment_identity.already_stored(
        store, group_id=group_id, user_id=user_id,
    ):
        replay.reject_persistent_replay()
        return

    if not replay.claim_perception():
        return

    # 写 MessageBuffer(perception 固定开启,恒入库)
    buffered = BufferedMessage(
        ts=now,
        adapter=adapter_name,
        group_id=group_id,
        user_id=user_id,
        nickname=nickname,
        content=msg_text,
        origin=MessageOrigin.human(),
        image_urls=image_urls,
        sticker_urls=sticker_urls,
        file_entries=file_entries,
        quote_image_urls=quote_image_urls,
        quote_sticker_urls=quote_sticker_urls,
        forward_image_urls=forward_image_urls,
        at_user_ids=at_user_ids,
        is_bot=False,
        forward_content=_forward_full_for_store(forward_full),
        qq_message_id=qq_message_id,
        reply_to_msg_id=reply_to_msg_id,
        quote_prefix_len=quote_prefix_len,
    )
    _mcp.message_buffer.append(buffered)
    if buffered.id is not None:
        suffix_parts: list[str] = []
        if file_entries:
            suffix_parts.extend(_collect_file_placeholders(file_entries, buffered.id))
        suffix_parts.extend(video_placeholders)
        if suffix_parts:
            suffix = " ".join(suffix_parts)
            buffered.content = f"{buffered.content} {suffix}".strip() if buffered.content else suffix
            _mcp.message_buffer.update_content(buffered.id, buffered.content)
        replay.record_committed_row(buffered.id, _CommittedMedia(
            image_urls=tuple(buffered.image_urls),
            sticker_urls=tuple(buffered.sticker_urls),
            quote_image_urls=tuple(buffered.quote_image_urls),
            quote_sticker_urls=tuple(buffered.quote_sticker_urls),
            forward_image_urls=tuple(buffered.forward_image_urls),
            file_entries=tuple(MappingProxyType(dict(entry)) for entry in buffered.file_entries),
            own_file_count=own_file_count,
            unregistered_video_labels=tuple(video_placeholders),
            forward=displays[0] if displays else None,
        ))

    # 本部署补丁:发言者已有画像但不在群友行时，自动补进群友行
    if group_id:
        sync_buddy_to_group(adapter_name, group_id, user_id)

    # 写 BotRegistry
    scope = "private" if target.private else "group"
    scope_id = user_id if target.private else (group_id or "")
    if scope_id:
        _mcp.bot_registry.upsert(
            adapter=adapter_name,
            scope=scope,
            scope_id=scope_id,
            bot_self_id=str(bot.self_id),
            target=target,
            ts=now,
        )

    logger.debug(
        f"[ACP perception] {adapter_name}/{scope}/{scope_id} user={user_id} "
        f"text_len={len(msg_text)} imgs={len(image_urls)}"
    )


def _merge_fragment_payload(old: dict, new: dict) -> None:
    """同一个人的防抖碎片并入在窗载荷(替换改拼接——“如果是替换还要防抖干嘛”)。
    文本换行拼接;图片/表情包 URL 追加去重;
    direct/addressed 取并集(任一碎片被点名，合并触发即被点名);
    ephemeral 两者皆真才真；now_ms 取最新(触发时序以最后一条为准);
    event 保留首条供下游必要字段读取。
    有序 fragments 序列是唯一身份轨：每条碎片的完整 BufferedMessage 按序追加、
    不替换不取末条——steer/current 逐行呈递、媒体寻址与钉锚来源都从这份序列派生。
    """

    new_text = (new.get("msg_text") or "").strip()
    if new_text:
        old_text = (old.get("msg_text") or "").strip()
        old["msg_text"] = f"{old_text}\n{new_text}" if old_text else new_text
    for field in ("image_urls", "sticker_urls"):
        incoming = list(new.get(field) or [])
        if incoming:
            merged = list(old.get(field) or [])
            merged.extend(u for u in incoming if u not in merged)
            old[field] = merged
    # 拆批 fragments 序列:每条碎片的完整 BufferedMessage 按序暂存,current/steer
    # 渲染拆回真实消息序列逐行贴真号,不查库。
    incoming_frags = list(new.get("fragments") or [])
    if incoming_frags:
        old_frags = list(old.get("fragments") or [])
        old_frags.extend(incoming_frags)
        old["fragments"] = old_frags
    old["is_direct"] = old["is_direct"] or new["is_direct"]
    old["addressed_to_bot"] = old["addressed_to_bot"] or new["addressed_to_bot"]
    old["ephemeral"] = old["ephemeral"] and new["ephemeral"]
    if new.get("context_limit") is not None:
        old["context_limit"] = new["context_limit"]
    # Text can join the canonical batch; a native quote cannot cross its route.
    if (old.get("adapter_name") == new.get("adapter_name")
            and getattr(old.get("bot"), "self_id", None) == getattr(new.get("bot"), "self_id", None)
            and old.get("replied_msg_id") is None and new.get("replied_msg_id") is not None):
        old["replied_msg_id"] = new["replied_msg_id"]
    old["now_ms"] = new["now_ms"]
