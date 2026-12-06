"""Native QQTPC attachment lookups; no storage, authorization or downloads."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from nonebot import logger
from nonebot.adapters import Bot

from ..adapter_norm import normalize_adapter_name
from .platform_compat import native_route_matches

_ONEBOT = "onebotv11"
_MILKY = "milky"


def _adapter_tag(name: str) -> str:
    tag = normalize_adapter_name(name)
    return _ONEBOT if tag == "ob11" else tag


def _matches_route(bot: Bot | None, tag: str) -> bool:
    # Historical duck-typed clients need not carry adapter metadata. Milky's
    # receiving connection must always positively prove its transport.
    return native_route_matches(bot, tag, require_identity=tag == _MILKY)


@dataclass(frozen=True)
class AttachmentLocator:
    transport: str
    group_id: str | None
    user_id: str
    message_id: str | None
    bot: Bot | None
    kind: str | None
    file_hash: str | None = None
    route_error: str | None = None


def attachment_locator(
    target: tuple[str, str | None, str],
    row: dict[str, Any],
    *,
    bot_resolver: Callable[[str, str | None, str], Bot | None],
    receiving_bot_resolver: Callable[[str], Bot | None] | None,
) -> AttachmentLocator:
    """Pin the connection for native lookups, using persisted routing evidence."""
    adapter, group_id, user_id = target
    tag = _adapter_tag(adapter)
    kind = row.get("kind")
    # Historical Milky receiving-bot metadata was only written for native files.
    if kind is None and tag == _MILKY and row.get("milky_bot_id"):
        kind = "file"
    message_id = row["qq_message_id"]
    onebot_readback = tag == _ONEBOT and kind in (None, "video") and message_id and row["file_id"]
    if kind != "file" and not onebot_readback:
        return AttachmentLocator(tag, group_id, user_id, message_id, None, kind)
    bot = None
    route_error = None
    if tag == _MILKY:
        bot_id = row.get("milky_bot_id")
        try:
            bot = receiving_bot_resolver(bot_id) if bot_id and receiving_bot_resolver else None
        except LookupError:
            pass  # NoneBot get_bot raises KeyError when the connection is offline.
        if not _matches_route(bot, tag) or bot.self_id != bot_id:
            bot = None
            route_error = "Milky file bot route unavailable"
    else:
        try:
            bot = bot_resolver(adapter, group_id, user_id)
        except Exception as exc:
            logger.warning(f"[ACP MCP] file bot resolver failed ({type(exc).__name__})")
        if not _matches_route(bot, tag):
            bot = None
            route_error = "OneBot file bot route unavailable" if tag == _ONEBOT else "File bot route unavailable"
    return AttachmentLocator(
        tag, group_id, user_id, message_id, bot, kind, row.get("milky_file_hash"), route_error,
    )


def _attachment_segments(segments, kind: str):
    for segment in segments:
        if isinstance(segment, dict) and segment.get("type") == kind:
            data = segment.get("data")
            if isinstance(data, dict):
                yield data


def _url(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _get(raw, key):
    return raw.get(key) if isinstance(raw, dict) else getattr(raw, key, None)


async def _group_file_url(
    bot, tag: str, group_id: int | str, file_id: str, *, busid: int | None = None,
) -> str | None:
    if tag == _MILKY:
        raw = await bot.get_group_file_download_url(group_id=int(group_id), file_id=file_id)
        return _url(raw if isinstance(raw, str) else _get(raw, "download_url"))
    params: dict[str, Any] = {"group_id": group_id, "file_id": file_id}
    if busid is not None:
        params["busid"] = busid
    raw = await bot.call_api("get_group_file_url", **params)
    return _url(_get(raw, "url"))


async def _milky_attachment_url(source: AttachmentLocator, file_id: str) -> tuple[str | None, str | None]:
    bot = source.bot
    try:
        if source.group_id:
            url = await _group_file_url(bot, source.transport, source.group_id, file_id)
        else:
            file_hash = source.file_hash
            user_id = int(source.user_id)
            if not file_hash and source.message_id:
                seq = int(source.message_id)
                message = await bot.get_message(message_scene="friend", peer_id=user_id, message_seq=seq)
                if (message.message_scene, message.peer_id, message.sender_id, message.message_seq) != (
                    "friend", user_id, user_id, seq,
                ):
                    return None, "Milky private file message did not match its stored owner and sequence"
                for data in _attachment_segments(message.segments, "file"):
                    candidate = data.get("file_hash")
                    if data.get("file_id") == file_id and isinstance(candidate, str) and candidate.strip():
                        file_hash = candidate.strip()
                        break
            if not file_hash:
                return None, "Milky private file hash unavailable"
            url = await bot.get_private_file_download_url(
                user_id=user_id, file_id=file_id, file_hash=file_hash, is_self_send=False,
            )
    except Exception as exc:
        # Don't leak signed URLs or raw protocol responses in tool errors.
        return None, f"Milky file URL lookup failed ({type(exc).__name__})"
    if isinstance(url, str) and url.startswith(("https://", "http://")):
        return url, None
    return None, "Milky file URL unavailable"


@dataclass(frozen=True)
class AttachmentGrant:
    url: str | None = None
    error: str | None = None


async def resolve_attachment_url(
    source: AttachmentLocator, file_id: str, *, previous_url: str | None = None,
) -> AttachmentGrant:
    """Return a retry candidate from the pinned route, with a safe optional error."""
    if source.kind != "file":
        return AttachmentGrant()
    if source.bot is None:
        return AttachmentGrant(error=source.route_error)
    if source.transport == _MILKY:
        # Milky's fresh grant can make the same URL usable again.
        return AttachmentGrant(*await _milky_attachment_url(source, file_id))
    try:
        if source.group_id:
            group_id = int(source.group_id) if source.transport == _ONEBOT else source.group_id
            url = await _group_file_url(source.bot, source.transport, group_id, file_id)
        else:
            response = await source.bot.get_private_file_url(file_id=file_id)
            url = _url(_get(response, "url"))
    except Exception as exc:
        logger.warning(f"[ACP MCP] attachment URL lookup failed ({type(exc).__name__})")
        return AttachmentGrant()
    return AttachmentGrant(url if url != previous_url else None)


@dataclass(frozen=True)
class AttachmentReference:
    kind: str
    file_id: str | None
    url: str | None


def _matches_readback(source: AttachmentLocator, response, *, require_scope: bool = False) -> bool:
    """Pin the native message, rejecting contradictory scene, group, or sender."""
    message_id = _get(response, "message_id")
    if message_id is None:
        return False
    scene = "group" if source.group_id is not None else "private"
    message_type = _get(response, "message_type")
    group_id = _get(response, "group_id")
    sender_id = _get(_get(response, "sender"), "user_id")
    user_id = _get(response, "user_id")
    if require_scope and (message_type is None or (source.group_id is not None and group_id is None)
                          or (sender_id is None and user_id is None)):
        return False
    fields = (
        (message_id, source.message_id),
        (message_type, scene), (group_id, source.group_id),
        (sender_id, source.user_id), (user_id, source.user_id),
    )
    return all(value is None or str(value) == expected for value, expected in fields)


def _file_id(data) -> str | None:
    value = data.get("file_id") or data.get("file") or data.get("id")
    return value if isinstance(value, str) and value else None


async def recover_attachment_reference(
    source: AttachmentLocator, *, file_id: str | None,
) -> AttachmentReference | None:
    """Re-read an expired reference where supported; Milky hashes are resolved above."""
    if (source.bot is None or not source.message_id or not file_id or source.transport == _MILKY
            or source.kind not in (None, "file", "video")):
        return None
    if source.kind in (None, "video") and source.transport != _ONEBOT:
        return None
    try:
        message_id = int(source.message_id) if source.transport == _ONEBOT else source.message_id
        response = await source.bot.get_msg(message_id=message_id)
    except Exception as exc:
        logger.warning(f"[ACP MCP] attachment message lookup failed ({type(exc).__name__})")
        return None
    if source.transport == _ONEBOT and not _matches_readback(source, response, require_scope=source.kind is None):
        return None
    message = _get(response, "message")
    if not isinstance(message, list):
        return None
    if source.kind == "video":
        segments = _attachment_segments(message, "video")
        matches = [data for data in segments if data.get("file") == file_id]
        if len(matches) != 1:
            return None
        url = _url(matches[0].get("url"))
        return AttachmentReference("video", file_id, url) if url and url.startswith(("http://", "https://")) else None

    matches = [data for data in _attachment_segments(message, "file") if _file_id(data) == file_id]
    if len(matches) != 1:
        return None
    # Older rows don't identify the segment type. Don't take an ambiguous ID
    # shared with a video as proof that the original reference was a file.
    if source.kind is None and any(_file_id(data) == file_id for data in _attachment_segments(message, "video")):
        return None
    return AttachmentReference("file", file_id, _url(matches[0].get("url")))


class GroupLibraryLookupError(RuntimeError):
    """A group-library operation failed; its message is safe to show callers."""


_FILE_FIELDS = {
    "file_size": ("size",),
    "busid": (),
    "upload_time": ("uploaded_time",),
    "dead_time": ("expire_time",),
    "modify_time": (),
    "download_times": ("downloaded_times",),
    "uploader": ("uploader_id",),
    "uploader_name": (),
}
_FOLDER_FIELDS = {
    "total_file_count": ("file_count",),
    "create_time": ("created_time",),
    "creator": ("creator_id",),
    "creator_name": (),
}
_CAPACITY_FIELDS = ("file_count", "limit_count", "used_space", "total_space")


def _library_rows(listing, kind: str, fields: dict[str, tuple[str, ...]]) -> list[dict[str, Any]]:
    id_key, name_key = f"{kind}_id", f"{kind}_name"
    rows = []
    for raw in _get(listing, f"{kind}s") or ():
        item_id, name = _get(raw, id_key), _get(raw, name_key)
        if item_id is None:
            continue
        row = {id_key: str(item_id), name_key: str(name) if name is not None else ""}
        for key, aliases in fields.items():
            value = _get(raw, key)
            for alias in aliases:
                if value is None:
                    value = _get(raw, alias)
            row[key] = value
        rows.append(row)
    return rows


@dataclass(frozen=True)
class GroupLibraryListing:
    folders: list[dict[str, Any]]
    files: list[dict[str, Any]]
    capacity: dict[str, Any]


def _require_library_route(bot, adapter: str) -> str:
    tag = _adapter_tag(adapter)
    if not _matches_route(bot, tag):
        raise GroupLibraryLookupError("Bot route unavailable")
    return tag


def _lookup_error(operation: str, exc: Exception, message: str) -> GroupLibraryLookupError:
    logger.warning(f"[MCP group_files] {operation} failed ({type(exc).__name__})")
    return GroupLibraryLookupError(message)


async def list_group_library(bot, *, adapter: str, group_id: str, folder_id: str | None) -> GroupLibraryListing:
    tag = _require_library_route(bot, adapter)
    capacity = None
    if tag != _MILKY:
        try:
            capacity = await bot.call_api("get_group_file_system_info", group_id=int(group_id))
        except Exception as exc:
            raise _lookup_error("capacity lookup", exc, "读取群文件系统信息失败(见 bot 日志)") from None
    try:
        if tag == _MILKY:
            listing = await bot.get_group_files(group_id=int(group_id), parent_folder_id=folder_id)
        elif folder_id is None:
            listing = await bot.call_api("get_group_root_files", group_id=int(group_id))
        else:
            listing = await bot.call_api("get_group_files_by_folder", group_id=int(group_id), folder_id=folder_id)
    except Exception as exc:
        raise _lookup_error("listing lookup", exc, "读取群文件列表失败(见 bot 日志)") from None
    return GroupLibraryListing(
        folders=_library_rows(listing, "folder", _FOLDER_FIELDS),
        files=_library_rows(listing, "file", _FILE_FIELDS),
        capacity={key: _get(capacity, key) for key in _CAPACITY_FIELDS},
    )


async def resolve_group_file_url(
    bot, *, adapter: str, group_id: str, file_id: str, busid: int | None = None,
) -> str | None:
    tag = _require_library_route(bot, adapter)
    try:
        return await _group_file_url(bot, tag, int(group_id), file_id, busid=busid)
    except Exception as exc:
        raise _lookup_error("URL lookup", exc, "获取下载链接失败(见 bot 日志)") from None
