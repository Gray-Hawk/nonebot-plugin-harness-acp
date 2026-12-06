"""QQTPC native ingress decoding; no matcher or turn policy lives here."""
from __future__ import annotations

from dataclasses import dataclass

from nonebot.adapters import Event

from . import platform_compat


@dataclass(frozen=True)
class DeliveryIdentity:
    adapter: str
    message_id: str | int | None
    receipt_id: object | None
    delivery_id: object | None = None
    exact_event: Event | None = None


def delivery_identity(bot, event, target=None, *, adapter_name: str | None = None) -> DeliveryIdentity:
    """Separate native message number, physical delivery key and exact Event."""
    adapter = adapter_name if adapter_name is not None else platform_compat.adapter_name_of(
        target if target is not None else bot
    )
    message_id = platform_compat.platform_message_id(event, adapter_name=adapter)
    if adapter == platform_compat.MILKY_ADAPTER:
        delivery_id = platform_compat.milky_delivery_id(bot.self_id, event)
        exact_event = event if isinstance(event, Event) else None
        return DeliveryIdentity(adapter, message_id, delivery_id or exact_event, delivery_id, exact_event)
    if adapter == platform_compat.ONEBOT_V11_ADAPTER:
        if target is None:
            from nonebot_plugin_alconna import get_target

            target = get_target()
        receipt_id = platform_receipt_id(adapter, bot, target, message_id)
        return DeliveryIdentity(adapter, message_id, receipt_id, receipt_id)
    return DeliveryIdentity(adapter, message_id, message_id)


def platform_receipt_id(adapter_name, bot, target, message_id):
    """Legacy non-Event lookup token; event_receipt_key rejects bare Milky sequences."""
    if adapter_name == platform_compat.ONEBOT_V11_ADAPTER:
        return platform_compat.onebot_v11_delivery_id(bot.self_id, target, message_id)
    return message_id


def event_receipt_key(adapter_name: str, receipt_id) -> tuple[str, object] | None:
    """Retain legacy key formats without treating a bare sequence as an Event."""
    if isinstance(receipt_id, tuple):
        return (adapter_name, receipt_id)
    if adapter_name == platform_compat.MILKY_ADAPTER:
        return (adapter_name, id(receipt_id)) if isinstance(receipt_id, Event) else None
    return (adapter_name, str(receipt_id)) if receipt_id is not None else None


@dataclass(frozen=True)
class PersistentAttachment:
    bot_id: str
    file_id: str
    message_id: str

    def already_stored(self, store, *, group_id: str | None, user_id: str) -> bool:
        return store.has_milky_file_event(
            bot_id=self.bot_id, file_id=self.file_id, group_id=group_id,
            user_id=user_id, message_seq=self.message_id,
        )


def bind_attachment(entry: dict, *, bot, message_id: str | int | None) -> PersistentAttachment | None:
    """Fill existing entry fields and return the optional durable replay identity."""
    native_id = str(message_id).strip() if message_id not in (None, "") else None
    entry["qq_message_id"] = native_id
    # This existing storage discriminator is present even when the hash is not.
    if "milky_file_hash" not in entry:
        return None
    bot_id = str(bot.self_id)
    entry["milky_bot_id"] = bot_id
    if native_id is not None and (file_id := entry.get("file_id")):
        return PersistentAttachment(bot_id, file_id, native_id)
    return None


@dataclass(frozen=True)
class PokeNotice:
    user_id: str
    group_id: str | None


@dataclass(frozen=True)
class MemberJoinNotice:
    user_id: str
    group_id: str


@dataclass(frozen=True)
class AttachmentNotice:
    bot_id: str
    user_id: str
    file_id: str
    size: int
    file_hash: str


def decode_notice(bot, event) -> PokeNotice | MemberJoinNotice | AttachmentNotice | None:
    """Recognize only incoming QQTPC notices with implemented semantics."""
    adapter = platform_compat.adapter_name_of(bot)
    self_id = str(bot.self_id)
    if adapter == platform_compat.ONEBOT_V11_ADAPTER:
        try:
            from nonebot.adapters.onebot.v11 import GroupIncreaseNoticeEvent, PokeNotifyEvent
        except ImportError:
            return None
        if isinstance(event, PokeNotifyEvent) and str(event.target_id) == self_id:
            return PokeNotice(str(event.user_id), str(event.group_id) if event.group_id else None)
        if isinstance(event, GroupIncreaseNoticeEvent):
            return MemberJoinNotice(str(event.user_id), str(event.group_id))
    elif adapter == platform_compat.MILKY_ADAPTER:
        try:
            from nonebot.adapters.milky.event import FriendNudgeEvent, GroupNudgeEvent
        except ImportError:
            return None
        if isinstance(event, FriendNudgeEvent):
            data = event.data
            if data.is_self_receive and not data.is_self_send:
                return PokeNotice(str(data.user_id), None)
        elif isinstance(event, GroupNudgeEvent):
            data = event.data
            if str(data.receiver_id) == self_id:
                return PokeNotice(str(data.sender_id), str(data.group_id))
        else:
            # Do not make nudge decoding depend on the optional file notice type.
            try:
                from nonebot.adapters.milky.event import FriendFileUploadEvent
            except ImportError:
                return None
            if isinstance(event, FriendFileUploadEvent):
                data = event.data
                if not data.is_self and data.file_id and (file_hash := data.file_hash.strip()):
                    return AttachmentNotice(self_id, str(data.user_id), data.file_id, data.file_size, file_hash)
    return None


def record_attachment_notice(store, notice: AttachmentNotice) -> None:
    """Enrich a persisted attachment using the historical storage API."""
    store.record_milky_file_notice(
        bot_id=notice.bot_id, user_id=notice.user_id, file_id=notice.file_id,
        size=notice.size, file_hash=notice.file_hash,
    )
