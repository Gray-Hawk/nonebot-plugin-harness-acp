"""
媒体/转发域:图片/表情包 URL 解析、非文本段与 @ 占位收集、
合并转发块提取(短 TTL 缓存)、被引消息媒体提取与引用前缀拼装、
内联图寻址贴号、缺席媒体标注。
"""
from __future__ import annotations

import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import nonebot_plugin_alconna as alconna
from nonebot import logger
from nonebot.adapters import Bot, Event

from ..core.chat_config import load_chat_config
from ..core.media_config import MediaConfig, load_media_config
from ..core.file_config import load_file_config
from ..core import platform_compat
from ..core import qqtpc_api
from ..core.message_buffer import BufferedMessage, media_kind_word

from .message_ingress import (
    _extract_replied_sender_label,
    _format_quote_prefix,
    _has_at_bot_in_original,
    _rewrite_quoted_ats,
    _rewrite_quoted_literal_ats,
)


async def _extract_image_urls(uni_msg: alconna.UniMessage, bot: Bot, adapter_name: str) -> list[str]:
    """抽出普通图片 URL 列表(可直接 HTTP GET 拿字节的那种)。

    QQ 大表情包(Image.sticker=True)不进本列表,由 _extract_sticker_urls 单独抽;
    是否喂给模型见 media_config.yaml 的 sticker_vision_enabled。
    """
    urls: list[str] = []
    if not uni_msg.has(alconna.Image):
        return urls
    for img in uni_msg[alconna.Image]:
        # B-0: QQ 大表情包不进普通 vision URL list,避免和正常图片混同语义
        if getattr(img, "sticker", False):
            continue
        url = await qqtpc_api.resolve_image_segment_url(img, bot, adapter_name)
        if url:
            urls.append(url)
    return urls


async def _extract_sticker_urls(uni_msg: alconna.UniMessage, bot: Bot, adapter_name: str) -> list[str]:
    """抽出 QQ 大表情包(Image.sticker=True)URL 列表,与普通图片分开。

    本函数只负责解析;是否内联喂模型由调用方按 media_config.sticker_vision_enabled 门控。
    """
    urls: list[str] = []
    if not uni_msg.has(alconna.Image):
        return urls
    for img in uni_msg[alconna.Image]:
        if not getattr(img, "sticker", False):
            continue
        url = await qqtpc_api.resolve_image_segment_url(img, bot, adapter_name)
        if url:
            urls.append(url)
    return urls


# 本部署补丁(图片投送管线三模式): 取代旧版 addressed 单点门控。
# 设计与参数定案见 项目文档库。
def _collect_inline_image_urls(
    media_cfg: MediaConfig,
    *,
    window_msgs: Sequence[BufferedMessage],
    current_image_urls: Sequence[str],
    current_user_id: str,
    addressed_to_bot: bool,
    self_id: str,
) -> list[str]:
    """按三模式收集本轮待内联的图片 URL(旧→新序;URL 级去重在编码入口做)。

    - off: 全占位符,返回 [](例外名单不生效,统统不内联;条目 off/semi 也救不回)。
    - full: window_msgs(**增量窗口**,新→旧序)内所有图 + 当前消息图。
    - semi: 以最新消息为锚的前后窗口(window_msgs 是新→旧序,开头即当前消息
      紧邻段)内**存在 @bot**(当前消息 addressed 即满足;其余消息看 content
      里 `@<self_id>` 字面——self_id 运行时传入,不锚定任何平台账号格式)
      才内联窗口内图 + 当前消息图。

    例外名单(审计修复批 实装,只实装两档):
    - 条目 off:该用户图永不内联(仍可被 get_message_images 拉图);
    - 条目 semi:该用户图按半内联规则收窄——总 full 下不再恒收,只在 semi 窗口
      命中时收,且范围限 2N+1 半窗;总 semi 下与默认一致;
    - 无条目:跟随总模式。总模式 off 仍全灭(优先级最高,前面早退)。
    (full 值不实装:解析层遇 full 按未支持值 WARN 跳过,见 media_config._parse_exemptions。)
    当前消息同理按其发言者的有效模式判定。
    """
    if media_cfg.mode == "off":
        return []

    def _eff_mode(uid: str) -> str:
        """每用户有效模式:条目 semi 覆盖总模式;off 恒 off;无条目跟随总模式。"""
        entry = media_cfg.exemption_for(uid)
        if entry == "off":
            return "off"
        if entry == "semi":
            return "semi"
        return media_cfg.mode

    # semi 窗口命中判定(沿用 addressed/窗口内 @bot 逻辑;总 full 下也现算——
    # semi 条目的用户要按同一判定门收窄)。window_msgs 新→旧序:开头 2N+1 条=当前
    # 消息及其前后窗口(当前消息未入库时为紧邻的前 N 条,多出的后 N 条近似无害)。
    n = media_cfg.semi_window
    window_len = min(len(window_msgs), 2 * n + 1) if n > 0 else 0
    window = list(window_msgs[:window_len])
    semi_hit = addressed_to_bot or any(f"@{self_id}" in (m.content or "") for m in window)

    out: list[str] = []
    # 旧→新序收集:图 parts 按旧→新排,与 recent_messages 渲染序一致。
    # 逐条按该行发言者的有效模式判定:off 跳过;semi 需窗口命中且落在 2N+1 半窗内
    # (semi 语义本身的范围,follow 总模式 semi 时即现状);full(=无条目跟随总 full)
    # 恒收,范围即整个 window_msgs。
    for i in range(len(window_msgs) - 1, -1, -1):
        m = window_msgs[i]
        eff = _eff_mode(m.user_id)
        if eff == "off":
            continue
        if eff == "semi" and (not semi_hit or i >= window_len):
            continue
        out.extend(m.image_urls)
    # 当前消息的图(同样按发言者有效模式):full 恒收;semi 窗口命中时收;
    # off / semi 未命中不收(没让 bot 看,图留占位符——可拉图)。
    eff_cur = _eff_mode(current_user_id)
    if eff_cur == "full" or (eff_cur == "semi" and semi_hit):
        for u in current_image_urls:
            if u not in out:
                out.append(u)
    return out


def _file_registration_cap(cap: int | None = None) -> int | None:
    """本条消息文件引用行的总上限：文件、普通视频、转发视频共用一份预算。"""
    return cap if cap is not None else load_file_config().max_files_per_message


def _remaining_file_slots(used: int, cap: int | None = None) -> int | None:
    """已登记 `used` 行后还剩多少登记额度；None = 不限。"""
    limit = _file_registration_cap(cap)
    return None if limit is None else max(0, limit - used)


def _extract_file_entries(uni_msg: alconna.UniMessage, *, cap: int | None = None) -> list[dict]:
    """提取普通 File 段元数据；接收阶段只登记，不发起下载。

    视频段复用同一条文件引用通道：能拿到可下载 url 的 video 段也登记成一行
    (kind="video")，编号与文件共用 `m:<mid>#f<idx>`，并与文件共用
    max_files_per_message 这一份总预算（文件先占，视频只用剩余额度）；拿不到 url
    或超出预算的视频不登记，占位退回普通 `[视频]`。不下载、不抽帧。
    """
    entries: list[dict] = []
    limit = _file_registration_cap(cap)
    if limit is None or limit > 0:
        for seg in uni_msg:
            entry = qqtpc_api.attachment_from_segment(seg)
            if entry is None:
                continue
            if limit is not None and len(entries) >= limit:
                logger.warning(f"[file] 单消息文件数超过 {limit}，其余仅保留消息到达事实")
                break
            entries.append(entry)
    entries.extend(_extract_video_entries(uni_msg, slots=_remaining_file_slots(len(entries), cap)))
    return entries


_VIDEO_ENTRY_KIND = "video"


def _video_file_entry(seg) -> dict | None:
    """单个 video 段 → 文件引用行；拿不到可下载 url 时返回 None（退回 [视频]）。"""
    return qqtpc_api.video_attachment(seg)


def _extract_video_entries(uni_msg: alconna.UniMessage, *, slots: int | None) -> list[dict]:
    """普通消息里的 video 段 → 文件引用行，只登记元数据。

    slots = 本条消息文件总预算扣除文件后剩下的额度（None = 不限）；超出的视频
    段不登记，由占位侧保留普通 `[视频]`。
    """
    if not uni_msg.has(alconna.Video) or (slots is not None and slots <= 0):
        return []
    entries: list[dict] = []
    for seg in uni_msg[alconna.Video]:
        if slots is not None and len(entries) >= slots:
            logger.warning(f"[file] 单消息视频数超过剩余额度 {slots}，其余仅保留消息到达事实")
            break
        entry = _video_file_entry(seg)
        if entry is not None:
            entries.append(entry)
    return entries


def _collect_file_placeholders(
    file_entries: list[dict], message_id: int | None = None, *, idx_base: int = 0
) -> list[str]:
    """文件/视频引用行 → 可寻址占位；idx_base 供合并转发接排在本条消息之后。"""
    labels: list[str] = []
    for offset, entry in enumerate(file_entries):
        idx = idx_base + offset
        if entry.get("kind") == _VIDEO_ENTRY_KIND:
            labels.append(f"[视频 m:{message_id}#f{idx}]" if message_id is not None else "[视频]")
            continue
        name = qqtpc_api.clean_attachment_name(entry.get("name"))
        if message_id is None:
            labels.append(f"[文件:{name}]")
        else:
            labels.append(f"[文件 m:{message_id}#f{idx}:{name}]")
    return labels


def _collect_video_placeholders(
    uni_msg: alconna.UniMessage, file_entries: list[dict]
) -> list[str]:
    """未登记（无 url 或超出文件预算）的 video 段 → 普通 `[视频]`，按段序。

    已登记的段由 _collect_file_placeholders 出 `[视频 m:<mid>#f<idx>]`；这里只负责
    剩余段的普通占位，调用方把它接在 ref 之后输出，保持“段序 ↔ 占位”一致。
    """
    if not uni_msg.has(alconna.Video):
        return []
    pending = sum(1 for entry in file_entries if entry.get("kind") == _VIDEO_ENTRY_KIND)
    labels: list[str] = []
    for video in uni_msg[alconna.Video]:
        # 登记按段序取前 N 个可下载段（省略无 url 的），与 _extract_video_entries 同口径。
        if pending > 0 and _video_file_entry(video) is not None:
            pending -= 1
            continue
        labels.append("[视频]")
    return labels


def _collect_nontext_placeholders(
    uni_msg: alconna.UniMessage,
    *,
    file_entries: list[dict] | None = None,
    file_message_id: int | None = None,
    include_files: bool = True,
    include_videos: bool = True,
) -> list[str]:
    """扫描非文本/普通图段,返回占位文本列表 (顺序近似按段类型聚合)。

    覆盖:
      - Image.sticker=True (QQ 大表情包) → [表情包]
      - Voice → [语音]
      - Video → [视频]
      - Emoji (QQ face 段) → [表情:<name>] 或 [表情] (name 缺失时)
      - File → [文件:<name>] 或 [文件:未命名] (name 缺失时)

    与现有 [图片] 占位策略一致——仅追加到 msg_text 末尾,不试图与文本段 interleave。
    普通 (非 sticker) Image 不在本函数处理,沿用 _extract_image_urls + [图片] 占位流。

    file_entries: 本条消息已登记的文件引用行(文件/视频共用编号空间)。视频段按段序
    与登记顺序一致:只有**确实登记成功**的段由 _collect_file_placeholders 出 ref,
    其余(无 url 或超出总预算)在这里保留普通 [视频]——不能按“有 url”抑制占位,
    也不可让占位指向未入库的 idx。
    """
    placeholders: list[str] = []
    video_placeholders: list[str] = []
    entries = file_entries if file_entries is not None else _extract_file_entries(uni_msg)
    if uni_msg.has(alconna.Image):
        for img in uni_msg[alconna.Image]:
            if getattr(img, "sticker", False):
                placeholders.append("[表情包]")
    if uni_msg.has(alconna.Voice):
        for _v in uni_msg[alconna.Voice]:
            placeholders.append("[语音]")
    if uni_msg.has(alconna.Video) and include_videos:
        video_placeholders = _collect_video_placeholders(uni_msg, entries)
    if uni_msg.has(alconna.Emoji):
        for face in uni_msg[alconna.Emoji]:
            name = getattr(face, "name", None)
            placeholders.append(f"[表情:{name}]" if name else "[表情]")
    if include_files:
        # 视频与文件共用同一个 ref 编号组：普通 [视频] 紧跟文件/视频 ref 之后输出，
        # 让“ref ↔ 未登记占位”在同一段里保持先后次序。
        placeholders.extend(_collect_file_placeholders(entries, file_message_id))
    placeholders.extend(video_placeholders)
    return placeholders


def _collect_at_placeholders(
    uni_msg: alconna.UniMessage,
    *,
    event: Event | None = None,
    bot_self_id: str | None = None,
) -> list[str]:
    """扫描 At / AtAll 段,返回 ['@全体', '@<user_id>', ...] 占位列表。

    alconna `extract_plain_text()` 默认丢掉 At 段,Agent 在提示词里看不到
    "当前消息 @ 了谁"。在引用 bot 旧消息 + @ 群友 这类场景下,LLM 只能凭
    引用关系判归属,误判"归你"。把 At 信息按 `@<target>` 回填到 plain text
    末尾,让 decision_protocol 的"@ 了别人 → 不归你"规则有可用证据。

    AtAll 放在 At 之前 — `@全体` 是更强的寻址信号,优先呈现。

    target 一律按字符串输出。bot 自己被 @ 时不特判，模型可通过聊天行里的 [我] 与 [有人@我] 标记识别。

    若同时给出 event + bot_self_id 且 uni_msg 里没 @bot 但 event.original_message 里
    有(OneBot v11 _check_at_me 剥走的情况),把 `@<bot_self_id>` 补到列表开头 ——
    否则 Agent 在多 @ 场景下看到“只 @ 了他人”会按 decision_protocol 抑制回复。
    """
    placeholders: list[str] = []
    if uni_msg.has(alconna.AtAll):
        for _ in uni_msg[alconna.AtAll]:
            placeholders.append("@全体")
    if uni_msg.has(alconna.At):
        for at in uni_msg[alconna.At]:
            placeholders.append(f"@{at.target}")
    if event is not None and bot_self_id is not None:
        bot_at_visible = any(p == f"@{bot_self_id}" for p in placeholders)
        if not bot_at_visible and _has_at_bot_in_original(event, bot_self_id):
            placeholders.insert(0, f"@{bot_self_id}")
    return placeholders


def _collect_at_targets(
    uni_msg: alconna.UniMessage,
    *,
    event: Event | None = None,
    bot_self_id: str | None = None,
) -> tuple[str, ...]:
    """结构化 At 段 → 去重后的目标账号元组(持久化/强提醒的唯一事实)。

    与 ``_collect_at_placeholders`` 扫同一批 At 段,但这里只保留**可寻址目标**:
    - 不含 ``@全体``:AtAll 是广播,不是对当前 BOT 的点名;
    - 不做任何正文解析:手打的 ``@999``、引用前缀里的“提及999”都不会进来;
    - 保留 OneBot v11 ``_check_at_me`` 剥走 @bot 时的 original_message 兜底
      (平台事件确实 @ 了我,只是 adapter 提前把段从 event.message 删了)。
    顺序按事件顺序,重复目标只留第一次——渲染端只需要“是否包含我”。
    """
    targets: list[str] = []
    if uni_msg.has(alconna.At):
        for at in uni_msg[alconna.At]:
            target = str(at.target).strip()
            if target and target not in targets:
                targets.append(target)
    if (
        event is not None
        and bot_self_id is not None
        and str(bot_self_id) not in targets
        and _has_at_bot_in_original(event, str(bot_self_id))
    ):
        targets.insert(0, str(bot_self_id))
    return tuple(targets)


# --- Phase B-1: 合并转发消息提取 ---


@dataclass(frozen=True)
class _ForwardLine:
    sender: str
    parts: tuple[str | int, ...]  # Integers are committed file indices, not user text.

    def render(self, message_id: int | None) -> str:
        body = "".join(
            part if isinstance(part, str) else _forward_video_label(message_id, part)
            for part in self.parts
        ).strip()
        return f"{self.sender}: {body}" if body else ""


def _forward_video_label(message_id: int | None, idx: int) -> str:
    return f"[视频 m:{message_id}#f{idx}]" if message_id is not None else "[视频]"


def _forward_line(
    node: qqtpc_api.ForwardNode, image_labels: Iterator[str], video_labels: Iterator[str | int],
) -> _ForwardLine:
    """Keep media annotations in segment order without substituting in user text."""
    parts: list[str | int] = []
    for seg in node.segments:
        if seg.kind == "text":
            parts.append(seg.text)
        elif seg.kind == "image":
            parts.append(next(image_labels, "[图片]"))
        elif seg.kind == "voice":
            parts.append("[语音]")
        elif seg.kind == "video":
            parts.append(next(video_labels, "[视频]"))
        elif seg.kind == "file":
            parts.append(f"[文件:{seg.name or '未命名'}]")
        elif seg.kind == "emoji":
            parts.append(f"[表情:{seg.name}]" if seg.name else "[表情]")
        elif seg.kind == "forward":
            count = seg.count if seg.count is not None else "?"
            parts.append(f"[嵌套合并转发 ({count} 条)]")
    return _ForwardLine(node.sender, tuple(parts))


# Cache native snapshots without delivery-specific labels. The receipt below
# keeps a separate rendering plan for only the lines accepted for that row.
_FORWARD_FULL_TTL_S = 60.0
_forward_full_cache: dict[tuple[str, str, str], tuple[tuple[qqtpc_api.ForwardNode, ...], float]] = {}


_FORWARD_UNSUPPORTED_TAG = '<forwarded_messages count="?" status="unsupported"/>'
_FORWARD_FETCH_FAILED_TAG = '<forwarded_messages count="?" status="fetch_failed"/>'


@dataclass(frozen=True)
class ForwardDisplay:
    node_count: int = 0
    lines: tuple[_ForwardLine | str, ...] = ()
    placeholder: str | None = None

    def render(self, message_id: int | None = None) -> str | None:
        if not self.lines:
            return self.placeholder
        content = "\n".join(line if isinstance(line, str) else line.render(message_id) for line in self.lines)
        return f'<forwarded_messages count="{self.node_count}">\n{content}\n</forwarded_messages>'


@dataclass(frozen=True)
class _ForwardSnapshot:
    nodes: tuple[qqtpc_api.ForwardNode, ...]
    number_base: int | None
    image_cap: int
    file_idx_base: int
    file_slots: int | None
    max_nodes: int
    max_chars: int
    placeholder: str | None = None
    retryable: bool = False


async def _read_forward_snapshot(uni_msg, bot, *, adapter_name, number_base=None,
                                 cap=None, file_idx_base=0, file_slots=None) -> _ForwardSnapshot:
    cfg = load_chat_config()
    effective_cap = (cap if cap is not None else load_media_config().forward_image_cap) if number_base is not None else 0

    def result(nodes=(), placeholder=None, *, retryable=False):
        return _ForwardSnapshot(nodes, number_base, effective_cap, file_idx_base, file_slots,
                                cfg.forward_extract_max_nodes, cfg.forward_extract_max_chars, placeholder, retryable)

    try:
        reference = qqtpc_api.find_forward_reference(uni_msg, adapter_name)
    except qqtpc_api.UnsupportedOperation:
        return result(placeholder=_FORWARD_UNSUPPORTED_TAG)
    if reference is None:
        return result()
    if not platform_compat.native_route_matches(bot, reference.adapter):
        return result(placeholder=_FORWARD_FETCH_FAILED_TAG)

    key = ((reference.adapter, str(getattr(bot, "self_id", "") or id(bot)), reference.id)
           if reference.id is not None else None)
    now = time.monotonic()
    if key is not None and (cached := _forward_full_cache.get(key)) is not None and cached[1] > now:
        return result(cached[0])
    try:
        nodes = await qqtpc_api.read_forward_nodes(bot, reference)
    except Exception as exc:
        logger.warning(f"[ACP forward] 取合并转发失败 adapter={adapter_name}: {type(exc).__name__}")
        return result(placeholder=_FORWARD_FETCH_FAILED_TAG, retryable=True)
    if key is not None and nodes:
        _forward_full_cache.pop(key, None)
        _forward_full_cache[key] = (nodes, now + _FORWARD_FULL_TTL_S)
        while len(_forward_full_cache) > 256:
            _forward_full_cache.pop(next(iter(_forward_full_cache)))
    return result(nodes, None if nodes else _FORWARD_FETCH_FAILED_TAG, retryable=not nodes)


async def _extract_forward_full(
    uni_msg: alconna.UniMessage,
    bot: Bot,
    *,
    adapter_name: str,
    number_base: int | None = None,
    cap: int | None = None,
    file_message_id: int | None = None,
    file_idx_base: int = 0,
    file_slots: int | None = None,
    capture_display: list[ForwardDisplay] | None = None,
) -> tuple[str | None, list[str], list[dict]]:
    """提取合并转发消息,返回 (块文本, 转发图 URL 列表, 转发视频引用行)。

    块文本形如 <forwarded_messages count="N">...</forwarded_messages>。
    不支持展开时保留 unsupported 占位，避免纯转发消息被空内容闸门吞掉；
    取内容失败则保留 fetch_failed 占位。

    number_base: 给定时启用转发图发号——把每个节点内 image 段原位渲染成
    `[转发图#x]`(x = number_base + 本条消息转发图的连续编号),并把注册到的转发图
    URL 按节点顺序返回,供入库 kind='forward_image'(规划书 §8)。同一次展开
    响应内提取,不二次调用 API;跨 matcher 的双调用由 _forward_full_cache 短 TTL
    缓存兜住,不重复打 API。为 None 时不发号、不注册,节点图保持 `[图片]`
    (用于被引消息里的折叠转发:那些图不属本条消息,不占本条消息的 idx)。
    cap: 本消息转发图注册上限;None 时现读 media_config.forward_image_cap。
    超出上限按内容(URL)去重截断 + WARN。

    file_message_id / file_idx_base: 转发里的 video 段同样登记成文件引用行(与文件、
    普通视频共用一个 m:<mid>#f<idx> 编号空间,编号从 file_idx_base 起排)。主路径知道
    本条消息的真实 m:id 时块内直接渲染 `[视频 m:<mid>#f<idx>]`;perception 落库前
    还不知道 m:id(file_message_id=None),块内保留普通 `[视频]`,引用行随消息落库后
    由调用方补占位。拿不到 url 的视频段一律保留 `[视频]`。

    file_slots: 本条消息还剩多少文件引用登记额度(文件/普通视频已占用的部分已扣除;
    None = 不限)。按节点/段序先到先得,用尽后其余视频段保留普通 `[视频]` 且不产生
    指向未入库项的 ref。块内标签始终按原 video 段位置一一对应。
    """
    snapshot = await _read_forward_snapshot(uni_msg, bot, adapter_name=adapter_name,
                                            number_base=number_base, cap=cap,
                                            file_idx_base=file_idx_base, file_slots=file_slots)
    display, images, videos = _select_forward_display(snapshot)
    if capture_display is not None and not snapshot.retryable:
        capture_display.append(display)
    return display.render(file_message_id), images, videos


def _select_forward_display(snapshot: _ForwardSnapshot) -> tuple[ForwardDisplay, list[str], list[dict]]:
    if not snapshot.nodes:
        return ForwardDisplay(placeholder=snapshot.placeholder), [], []
    nodes = snapshot.nodes
    total_nodes = len(nodes)
    number_base = snapshot.number_base
    effective_cap = snapshot.image_cap
    seen_img_urls: set[str] = set()
    registered: list[str] = []
    registered_videos: list[dict] = []
    img_truncated = False

    lines: list[_ForwardLine | str] = []
    total_chars = 0

    for i, node in enumerate(nodes):
        # Stage this node's media and consume budgets only if its line is visible.
        node_seen: set[str] = set()
        node_images: list[str] = []
        node_videos: list[dict] = []
        dropped_images = False
        image_labels: list[str] = []
        video_labels: list[str | int] = []
        if number_base is not None:
            for u in (seg.url for seg in node.segments if seg.kind == "image"):
                if u is None or u in seen_img_urls or u in node_seen:
                    image_labels.append("[图片]")
                    continue
                node_seen.add(u)
                img_idx = len(registered) + len(node_images)
                if img_idx >= effective_cap:
                    dropped_images = True
                    image_labels.append("[图片]")
                else:
                    node_images.append(u)
                    image_labels.append(f"[转发图#{number_base + img_idx}]")
            for candidate in (seg.attachment for seg in node.segments if seg.kind == "video"):
                offset = len(registered_videos) + len(node_videos)
                if candidate is None or (snapshot.file_slots is not None and offset >= snapshot.file_slots):
                    video_labels.append("[视频]")
                    continue
                node_videos.append(dict(candidate))
                video_labels.append(snapshot.file_idx_base + offset)

        line = _forward_line(node, iter(image_labels), iter(video_labels))
        summary = line.render(None)
        if not summary:
            continue
        # Database IDs are display annotations, not part of the truncation budget.
        next_len = total_chars + len(summary) + (1 if lines else 0)
        if next_len > snapshot.max_chars and lines:
            # Char-limit truncation requires at least one line already collected — better to
            # overshoot max_chars with a single huge first node than to emit a content-less
            # wrapper. Rare in practice (a 2KB single node under an 800-char cap), but the
            # policy is "always show something."
            lines.append("[...因字符上限截断]")
            break
        lines.append(line)
        total_chars = next_len
        seen_img_urls.update(node_seen)
        registered.extend(node_images)
        registered_videos.extend(node_videos)
        img_truncated |= dropped_images
        if len(lines) >= snapshot.max_nodes:
            # node truncation: count remaining indices not yet examined
            omitted = total_nodes - (i + 1)
            if omitted > 0:
                lines.append(f"[...另有 {omitted} 条已省略]")
            break

    if img_truncated:
        logger.warning(
            f"[ACP forward] 转发图注册达上限 cap={effective_cap},超出节点图按 [图片] 占位"
            "(只注册不内联,按需可拉)"
        )

    if not lines:
        return ForwardDisplay(placeholder=_FORWARD_FETCH_FAILED_TAG), [], []
    return ForwardDisplay(total_nodes, tuple(lines)), registered, registered_videos


# 自闭合 forwarded_messages 标签(fetch_failed / preview 两种变体共用此形态)。
# _summarize_forward 的透传判断与 _forward_full_for_store 的落库过滤共用。
_FORWARD_SELF_CLOSING_RE = re.compile(r"<forwarded_messages [^>]+/>")


def _summarize_forward(full_block: str, *, max_chars: int = 120) -> str:
    """将 _extract_forward_full 返回的多行块压缩为单行自闭合预览标签。

    用于 MessageBuffer / perception buffer 存储,避免 <recent_messages> 过度膨胀。
    自闭合输入(含 fetch_failed 变体)原样返回。
    """
    # Already self-closing → unchanged
    if _FORWARD_SELF_CLOSING_RE.match(full_block.strip()):
        return full_block.strip()

    # Extract count attribute
    count_match = re.search(r'count="([^"]*)"', full_block)
    count_val = count_match.group(1) if count_match else "?"

    # Extract inner lines (between opening and closing tag)
    inner_match = re.search(r"<forwarded_messages [^>]*>\n(.*?)\n</forwarded_messages>", full_block, re.DOTALL)
    if not inner_match:
        return f'<forwarded_messages count="{count_val}" preview=""/>'

    inner = inner_match.group(1)
    raw_lines = [ln.strip() for ln in inner.splitlines() if ln.strip()]

    # Overhead: '<forwarded_messages count="N" preview=""/>'
    overhead = len(f'<forwarded_messages count="{count_val}" preview=""/>')
    budget = max_chars - overhead

    preview_parts: list[str] = []
    used = 0
    for line in raw_lines:
        compressed = line[:30] + "…" if len(line) > 30 else line
        # separator cost
        sep_cost = len(" / ") if preview_parts else 0
        if used + sep_cost + len(compressed) > budget:
            break
        preview_parts.append(compressed)
        used += sep_cost + len(compressed)

    preview = " / ".join(preview_parts)
    # Escape to keep attribute XML-safe: & first, then < and >, then "
    preview = preview.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "'")

    return f'<forwarded_messages count="{count_val}" preview="{preview}"/>'


def _forward_full_for_store(forward_full: str | None) -> str | None:
    """真实展开块才值得持久化;fetch_failed 自闭合变体无内容,不落库。"""
    if forward_full is None:
        return None
    if _FORWARD_SELF_CLOSING_RE.match(forward_full.strip()):
        return None
    return forward_full


@dataclass
class _RepliedMedia:
    """被引消息的提取产物(perception 与触发 handler 共用同一条提取路径)。"""

    sender_label: str = ""
    text: str = ""
    image_urls: list[str] = field(default_factory=list)
    sticker_urls: list[str] = field(default_factory=list)
    forward_full: str | None = None
    msg_id: object = None


async def _extract_replied_media(
    event: Event, bot: Bot, *, adapter_name: str, resolve_images: bool = True,
) -> _RepliedMedia:
    """抽取被引消息的发送者归属 / 文本 / 图片 / 表情 / @ 占位 / 折叠转发块。

    perception(priority=1)与触发 handler(priority=98)共用:一条消息的引用图必须
    同源提取——此前只有触发轮临时并入载荷、不入库,历史行/召回拿不到(事故根因之一)。
    引用里的 QQ 大表情(Image.sticker=True)与普通图分开抽:纯表情引用若只走
    `_extract_image_urls` 会得到空内容,`_compose_quote_prefix` 于是返回空前缀,
    “引用了哪个表情”整段丢失。异常一律吞没:提取失败只丢引用,不拖垮主流程。
    被引消息若本身是折叠转发,块内节点图不注册发号(不属本条消息 idx),保持 [图片]。
    """
    out = _RepliedMedia()
    if not (hasattr(event, "reply") and event.reply):
        return out
    # 发送者归属独立提取(见 helper docstring):归属提取失败只丢标签,不拖垮引用本体。
    out.sender_label = _extract_replied_sender_label(event)
    # 引用号同源:OneBot=message_id,QQ 官方引用模型=msg_idx。
    out.msg_id = platform_compat.reply_message_id(event.reply)
    # 平台模型型引用(QQ 官方 QQReplyMessage:正文 .content、媒体 .attachments)
    # 没有 `.message`,UniMessage.generate 走不了;按模型字段直接取正文与图片。
    platform_reply = platform_compat.reply_content(event.reply)
    if platform_reply is not None:
        out.text, urls = platform_reply
        if resolve_images:
            out.image_urls = urls
        return out
    try:
        replied_message = await alconna.UniMessage.generate(message=event.reply.message, bot=bot)
        out.text = replied_message.extract_plain_text().strip()
        if resolve_images:
            out.image_urls = await _extract_image_urls(replied_message, bot, adapter_name)
            out.sticker_urls = await _extract_sticker_urls(replied_message, bot, adapter_name)
        replied_at = _collect_at_placeholders(replied_message)
        if replied_at:
            # 引用内历史@改写成“提及”,见 _rewrite_quoted_ats docstring
            suffix = _rewrite_quoted_ats(replied_at)
            out.text = (out.text + " " + suffix).strip() if out.text else suffix
        replied_forward, _replied_fwd_imgs, _replied_fwd_videos = await _extract_forward_full(
            replied_message, bot, adapter_name=adapter_name
        )
        out.forward_full = replied_forward
    except Exception as e:
        logger.warning(f"[ACP] 提取引用消息失败: {e}")
    return out


def _compose_quote_prefix(replied: _RepliedMedia, quote_base: int | None) -> str:
    """(引用 …) 前缀的唯一拼装处:字面@改写 → 转发摘要 → 引用媒体标记 → 归属包装。

    主 handler(当轮 current_message)
    与 perception(入库 content)同源调用,保证“出入站同文本”——历史行里的引用
    前缀与当轮呈递形态一致,换窗口/压缩后“谁引用了谁、引文是什么”不再丢失。
    quote_base = 本条消息 own+sticker 图数;引用图号 (引用图#k) 接排其后,
    引用表情号 (引用表情#k) 再接排在引用图之后
    (kind='quote'/'quote_sticker',与 message_images 的全局 idx 一致,见规划书 §8)。

    纯图/纯表情引用只给对应标记,不再补裸 [图片]:标记自带可寻址号,已足够;
    再补裸占位只会与标记重复且丢号(旧 L1310 [图片] 兜底的语义由标记继承)。
    返回空串 = 无可呈递引用(无文本/转发/媒体),调用方不拼前缀。
    """
    replied_text = replied.text
    if replied_text:
        # 本部署补丁: 前缀带发送者归属,空标签回退旧格式;
        # 引用文本先过一道字面手打 @ 的改写(见 _rewrite_quoted_literal_ats)
        replied_text = _rewrite_quoted_literal_ats(replied_text)
    # 引用折叠消息:引用块里补单行摘要让内容可见,
    # 不做全量内联(省 token)。fetch_failed 自闭合变体同样拼——“有个取不到的折叠”比空白强。
    if replied.forward_full is not None:
        fwd_note = replied.forward_full
        if not _FORWARD_SELF_CLOSING_RE.match(fwd_note.strip()):
            fwd_note = _summarize_forward(fwd_note)
        replied_text = f"{replied_text} {fwd_note}".strip() if replied_text else fwd_note
    # 引用块:引用带图即补图标记(修事故根因——旧条件 [图片] 只在引用纯图(无文字)时才补,
    # 图文混合引用在文本层丢图标记,模型只能按位置猜)。号 = 该引用图在本条
    # message_images 的全局 idx(kind='quote',续排在 own+sticker 之后)。见规划书 §8。
    def mark(kind: str, idx: int) -> str:
        label = media_kind_word(kind)
        return f"({label}#{quote_base + idx})" if quote_base is not None else f"({label})"

    image_marks = [mark('quote', j) for j in range(len(replied.image_urls))]
    # 引用表情:接在引用图之后(枚举序 own→sticker→quote→quote_sticker→forward),
    # 纯表情引用靠这三行才有可呈递内容,不再退化成空前缀。
    sticker_marks = [
        mark('quote_sticker', len(replied.image_urls) + j) for j in range(len(replied.sticker_urls))
    ]
    marks = " ".join([*image_marks, *sticker_marks])
    if marks:
        replied_text = f"{replied_text} {marks}".strip() if replied_text else marks
    if not replied_text:
        return ""
    return _format_quote_prefix(replied_text, replied.sender_label)


def _label_groups(
    label_index: dict[str, tuple[str, int, int]],
    pairs,
) -> list[tuple[tuple[str, int, int] | None, list[str]]]:
    """[(url, frames)] → [((kind, mid, idx)|None, frames)],按 url 反查寻址号。

    去重丢的是重复 url(在 inline_* 内部),号随 url 走,天然不会错位(规划书 §8)。
    """
    return [(label_index.get(url), frames) for url, frames in pairs]


def _absent_media_note(
    label_index: dict[str, tuple[str, int, int]],
    *,
    requested: list[str],
    succeeded: list[str],
) -> str | None:
    """请求内联但整组缺席的媒体条 → `(图#0 加载失败)` 标注串。

    只对反查到库行(有号)的条目标注;无号的缺席交给调用方粗占位兜底(§8)。
    """
    done = set(succeeded)
    notes: list[str] = []
    seen: set[tuple[int, int]] = set()
    for u in requested:
        if u in done:
            continue
        addr = label_index.get(u)
        if addr is None:
            continue
        kind, mid, idx = addr
        if (mid, idx) in seen:
            continue
        seen.add((mid, idx))
        notes.append(f"({media_kind_word(kind, compact=True)}#{idx} 加载失败)")
    return " ".join(notes) if notes else None
