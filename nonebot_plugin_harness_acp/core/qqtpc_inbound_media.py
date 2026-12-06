"""Translate inbound adapter media to attachment rows and forward content."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal

import nonebot_plugin_alconna as alconna
from nonebot import logger
from nonebot.adapters import Bot

from ..adapter_norm import normalize_adapter_name
from .platform_compat import native_route_matches


def clean_attachment_name(name) -> str:
    """Keep path separators, control characters and label delimiters out of names."""
    cleaned = re.sub(r"[\x00-\x1f\x7f/\\]+", " ", str(name or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "未命名"
    return cleaned.translate(str.maketrans("()[]:=", "（）［］：＝"))[:160]


def _origin_data(seg) -> dict | None:
    data = getattr(getattr(seg, "origin", None), "data", None)
    return data if isinstance(data, dict) else None


def _attachment_size(seg, data: dict | None) -> int:
    size = data.get("file_size") if data is not None else None
    if size is None:
        size = getattr(seg, "size", None)
    try:
        return max(0, int(size or 0))
    except (TypeError, ValueError):
        return 0


def _http_url(value) -> str | None:
    return value if isinstance(value, str) and value.startswith(("http://", "https://")) else None


def _attachment_row(kind: str, file_id, name, size: int, url: str | None) -> dict:
    return {
        "kind": kind,
        "file_id": str(file_id or ""),
        "name": clean_attachment_name(name),
        "size": size,
        "url": url,
        "qq_message_id": None,
    }


def attachment_from_segment(seg) -> dict | None:
    """Read a File or a retained native file segment; do not resolve or bind it."""
    origin = getattr(seg, "origin", None)
    data = _origin_data(seg)
    # Alconna can retain a Milky File as Other. A lookalike Other from an
    # unrelated adapter is not a file, nor does it have a Milky identity.
    if (
        isinstance(seg, (alconna.Other, alconna.File))
        and getattr(origin, "type", None) == "file"
        and type(origin).__module__.startswith("nonebot.adapters.milky.")
        and data is not None
    ):
        entry = _attachment_row(
            "file", data.get("file_id"), data.get("file_name"), _attachment_size(seg, data), None,
        )
        file_hash = data.get("file_hash")
        entry["milky_file_hash"] = file_hash.strip() if isinstance(file_hash, str) else None
        return entry
    if not isinstance(seg, alconna.File):
        return None
    return _attachment_row(
        "file", seg.id, seg.name, _attachment_size(seg, data), _http_url(seg.url),
    )


def video_attachment(seg) -> dict | None:
    """A Video with a directly downloadable URL shares the file reference lane."""
    url = _http_url(getattr(seg, "url", None))
    if url is None:
        return None
    return _attachment_row(
        "video", getattr(seg, "id", None), getattr(seg, "name", None) or "video.mp4",
        _attachment_size(seg, _origin_data(seg)), url,
    )


@dataclass(frozen=True)
class ForwardSegment:
    kind: Literal["text", "image", "voice", "video", "file", "emoji", "forward"]
    text: str = ""
    name: str | None = None
    url: str | None = None
    attachment: dict | None = None
    count: int | None = None


@dataclass(frozen=True)
class ForwardNode:
    sender: str
    segments: tuple[ForwardSegment, ...]


@dataclass(frozen=True)
class ForwardReference:
    adapter: str
    id: str | None = None
    _inline_nodes: tuple[object, ...] = ()


def find_forward_reference(uni_msg: alconna.UniMessage, adapter_name: str) -> ForwardReference | None:
    """First ID-bearing reference wins; only Milky can supply inline nodes."""
    adapter = normalize_adapter_name(adapter_name)
    if adapter not in {"onebotv11", "milky"} and adapter_name != "onebotv12":
        # Public error contract; the facade re-exports this module.
        from .qqtpc_api import UnsupportedOperation

        raise UnsupportedOperation("current adapter does not support forward expansion")
    refs = uni_msg[alconna.Reference]
    for ref in refs:
        if ref.id:
            return ForwardReference(adapter=adapter, id=ref.id)
    if adapter == "milky" and refs:
        children = next((ref.children for ref in refs if ref.children), ())
        return ForwardReference(adapter=adapter, _inline_nodes=tuple(children))
    return None


async def read_forward_nodes(bot: Bot, reference: ForwardReference) -> tuple[ForwardNode, ...]:
    """Read on the originating transport and return ordered content, not wire fields."""
    if not native_route_matches(bot, reference.adapter):
        return ()
    if reference.id is None:
        return tuple(map(_inline_node, reference._inline_nodes))
    if reference.adapter == "milky":
        messages = await bot.get_forwarded_messages(forward_id=str(reference.id))
        return tuple(_milky_node(node) for node in messages or ())
    response = await bot.call_api("get_forward_msg", id=reference.id)
    messages = response.get("messages") if isinstance(response, dict) else response
    return tuple(map(_onebot_node, messages)) if isinstance(messages, list) else ()


def _onebot_node(node: dict) -> ForwardNode:
    sender = node.get("sender") or {}
    name = sender.get("nickname") or sender.get("card") or node.get("name")
    return _wire_node(name, node.get("content") or node.get("message") or ())


def _milky_node(node) -> ForwardNode:
    if isinstance(node, dict):
        name = node.get("sender_name") or node.get("name")
        segments = node.get("segments") or node.get("content") or ()
    else:
        name = getattr(node, "sender_name", None)
        segments = getattr(node, "segments", None) or ()
    return _wire_node(name, segments, milky=True)


def _wire_node(name, segments, *, milky: bool = False) -> ForwardNode:
    parts = (_wire_segment(seg, milky=milky) for seg in segments if isinstance(seg, dict))
    return ForwardNode(str(name or "Unknown"), tuple(seg for seg in parts if seg is not None))


def _wire_segment(seg: dict, *, milky: bool) -> ForwardSegment | None:
    kind = seg.get("type")
    raw = seg.get("data")
    data = raw if isinstance(raw, dict) else {}
    if kind == "text":
        return ForwardSegment("text", text=str(data.get("text") or ""))
    if milky and kind == "mention_all":
        return ForwardSegment("text", text="@all")
    if kind == ("mention" if milky else "at"):
        target = data.get("user_id" if milky else "qq")
        if target not in (None, ""):
            return ForwardSegment("text", text=f"@{target}")
    if kind in ("image", "video"):
        url = data.get("url") or (data.get("temp_url") if milky else None)
        if kind == "image":
            return ForwardSegment("image", url=str(url) if url else None)
        url = _http_url(url)
        # Retain the existing forwarded-video row contract: missing file ID
        # stays empty (a Milky resource_id is not a downloadable file ID).
        entry = _attachment_row(
            "video", data.get("file_id") or data.get("file"),
            data.get("name") or data.get("file") or "video.mp4", 0, url,
        ) if url is not None else None
        return ForwardSegment("video", attachment=entry)
    if kind == "file":
        name = data.get("name") or (data.get("file_name") if milky else None) or data.get("file")
        return ForwardSegment("file", name=str(name) if name else None)
    if kind == "face":
        name = data.get("name")
        return ForwardSegment("emoji", name=str(name) if name else None)
    if kind == "record":
        return ForwardSegment("voice")
    if kind == "forward":
        content = data.get("content")
        return ForwardSegment("forward", count=len(content) if isinstance(content, list) else None)
    return None


def _inline_node(node) -> ForwardNode:
    content = getattr(node, "content", None)
    if isinstance(content, str):
        parts = [ForwardSegment("text", text=content)]
    else:
        # Inline Alconna nodes retain the existing text/@/image/emoji preview.
        parts = []
        for seg in content or ():
            if isinstance(seg, alconna.Text):
                parts.append(ForwardSegment("text", text=seg.text))
            elif isinstance(seg, alconna.AtAll):
                parts.append(ForwardSegment("text", text="@all"))
            elif isinstance(seg, alconna.At):
                parts.append(ForwardSegment("text", text=f"@{seg.target}"))
            elif isinstance(seg, alconna.Image):
                parts.append(ForwardSegment("image", url=str(seg.url) if seg.url else None))
            elif isinstance(seg, alconna.Emoji):
                parts.append(ForwardSegment("emoji", name=seg.name))
    return ForwardNode(str(getattr(node, "name", None) or "Unknown"), tuple(parts))


async def resolve_image_segment_url(img: alconna.Image, bot: Bot, adapter_name: str) -> str | None:
    """Prefer the Alconna URL; only Telegram resolves an ID with another API call."""
    url = _http_url(getattr(img, "url", None))
    if url:
        return url
    file_id = getattr(img, "id", None)
    if not file_id:
        return None
    adapter = (adapter_name or "").lower()
    if "telegram" in adapter:
        return await _resolve_telegram_file_url(bot, file_id)
    logger.debug(
        f"[image] skipped image segment with no resolvable URL (adapter={adapter} id={file_id[:24]}...)"
    )
    return None


# Perception and the main handler share the short-lived Telegram URL lookup.
_RESOLVED_URL_TTL_S = 60.0
_resolved_url_cache: dict[tuple[str, str], tuple[str, float]] = {}


async def _resolve_telegram_file_url(bot: Bot, file_id: str) -> str | None:
    """This token-bearing URL is for the local fetcher/DB, not the prompt."""
    cache_key = (str(getattr(bot, "self_id", "?")), file_id)
    now = time.monotonic()
    cached = _resolved_url_cache.get(cache_key)
    if cached and cached[1] > now:
        return cached[0]
    try:
        file = await bot.get_file(file_id=file_id)
    except Exception as exc:
        logger.warning(f"[image] telegram get_file failed for file_id={file_id[:24]}...: {exc}")
        return None
    file_path = getattr(file, "file_path", None)
    token = getattr(getattr(bot, "bot_config", None), "token", None)
    if not file_path or not token:
        logger.warning(f"[image] telegram get_file returned no file_path/token (file_id={file_id[:24]}...)")
        return None
    url = f"https://api.telegram.org/file/bot{token}/{file_path}"
    _resolved_url_cache[cache_key] = (url, now + _RESOLVED_URL_TTL_S)
    if len(_resolved_url_cache) > 256:
        expired = [k for k, (_u, exp) in _resolved_url_cache.items() if exp <= now]
        for k in expired:
            _resolved_url_cache.pop(k, None)
    return url
