"""Assemble the bridge’s MCP tools for ACP chat and IM."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

import mcp.types as mcp_types
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from fastmcp import FastMCP
from nonebot import get_bot, logger
from starlette.responses import JSONResponse

from ..core.active_session import ActiveSessionManager
from ..core.bot_registry import BotRegistry
from ..core.message_buffer import MessageBuffer
from ..config import acp_backend, plugin_config
from ..core.storage.image_cache import ImageCache
from ..core.storage.file_cache import FileCache, default_file_cache_dir
from ..core.storage.file_downloader import FileDownloader
from ..core.file_config import load_file_config
from ..core.mcp_tools import NBMCP_TOOL_NAMES
from ..core.storage.message_store import MessageStore
from .auth import caller_scope_from_request, resolve_mcp_scope, scope_refusal
from .tools.get_message_images import (
    GetMessageImagesInput,
    get_message_images_impl,
)
from .tools.sticker_library import (
    StickerSearchResult,
    preview_sticker_impl,
    search_sticker_library_impl,
)
from ..core.sticker_library import default_sticker_library, sticker_feature_enabled
from ..core.media_config import load_media_config
from .tools.get_message_files import (
    FileRef,
    GetMessageFilesInput,
    GetMessageFilesResult,
    get_message_files_impl,
)
from .tools.group_files import (
    BrowseGroupFilesInput,
    BrowseGroupFilesResult,
    DownloadGroupFileInput,
    DownloadGroupFileResult,
    browse_group_files_impl,
    download_group_file_impl,
)
from .tools.get_recent_messages import (
    GetRecentMessagesInput,
    GetRecentMessagesResult,
    get_recent_messages_impl,
)
from .tools.background_status import (
    GetBackgroundTasksInput,
    GetBackgroundTasksResult,
    get_background_tasks_impl,
)
from .tools.control import (
    SubmitControlInput,
    SubmitControlResult,
    submit_control_impl,
)
from .tools.list_active_sessions import (
    ListActiveSessionsInput,
    ListActiveSessionsResult,
    list_active_sessions_impl,
)
from .tools.push_message import (
    PushMessageInput,
    PushMessageResult,
    push_message_impl,
)
from .tools.send_file import (
    SendFileInput,
    SendFileResult,
    send_file_impl,
)
from .tools.recall_message import (
    RecallMessageInput,
    RecallMessageResult,
    recall_message_impl,
)
from .tools.poke_user import (
    PokeUserInput,
    PokeUserResult,
    poke_user_impl,
)

# capability 协商里要摘掉的 JSON-RPC 入口。FastMCP 的 _setup_handlers 无条件注册
# list_resources / list_prompts / read_resource / get_prompt /
# list_resource_templates,而 SDK 的 get_capabilities 按 handler 表里有没有这些 key
# 决定声明哪些能力 —— 于是即使我们零个 resource/prompt,这两块能力照样被声明,
# Agent 可能将每个方法作为独立工具暴露给模型（占用工具清单，且模型
# 可能误调)。摘掉后协商结果才准确反映成“我只有 tools”。
# FastMCP 顶层 mcp.list_resources() 等 Python API 不受影响 —— 那是 provider 层的
# 方法,摘的是协议入口。
_SUPPRESSED_REQUEST_TYPES = (
    "ListResourcesRequest",
    "ListResourceTemplatesRequest",
    "ReadResourceRequest",
    "ListPromptsRequest",
    "GetPromptRequest",
)


def _method_literal(req_type: Any) -> str | None:
    """取 request 类型自带的 JSON-RPC 方法名字面量(如 `resources/list`)。

    比硬编码一份方法名表好:字面量由 SDK 自己声明,键的形态换了也不用跟着改。
    """
    try:
        field = req_type.model_fields.get("method")
    except Exception:
        return None
    default = getattr(field, "default", None)
    return default if isinstance(default, str) else None


def _suppress_unused_protocol_handlers(mcp: FastMCP) -> None:
    """摘掉未实现的 resource/prompt 协议入口,让能力协商只声明 tools。

    这是纯粹的 token 优化,**绝不允许拦住启动**:摘不掉的后果只是代理端多看到
    几个空能力,而抛异常的后果是整个 bot 起不来。所以整段兜住异常并告警放行。

    SDK 没有提供公开的移除入口,只能按名字探,而且**两个维度都变过**:
    handler 表本身在 1.x 是公有 `request_handlers`、2.x 改成私有
    `_request_handlers`;表的键在 1.x 是 request 类型、2.x 换成方法名字符串。
    两种键都试着删,并统计实际删掉几个 —— 只按一种形态删会在另一形态下
    静默失效(不抛错、也没关掉任何能力),那比直接报错更难发现。
    """
    try:
        server = getattr(mcp, "_mcp_server", None)
        handlers = None
        for attr in ("request_handlers", "_request_handlers"):
            candidate = getattr(server, attr, None)
            if isinstance(candidate, dict):
                handlers = candidate
                break
        if handlers is None:
            logger.warning(
                "[ACP MCP] 未能定位 MCP SDK 的 request handler 表,"
                "resource/prompt 能力将照常声明(只多占 tool/list 描述,不影响功能)"
            )
            return

        removed = 0
        missing: list[str] = []
        for name in _SUPPRESSED_REQUEST_TYPES:
            req_type = getattr(mcp_types, name, None)
            if req_type is None:
                missing.append(name)
                continue
            keys: list[Any] = [req_type]
            method = _method_literal(req_type)
            if method is not None:
                keys.append(method)
            for key in keys:
                if handlers.pop(key, None) is not None:
                    removed += 1

        if missing:
            logger.warning(f"[ACP MCP] MCP SDK 无以下 request 类型,跳过摘除: {missing}")
        if removed == 0:
            logger.warning(
                "[ACP MCP] 未摘除任何 resource/prompt 协议入口,能力协商可能仍声明这两块"
                "(只多占 tool/list 描述,不影响功能);handler 表的键形态可能又变了"
            )
        else:
            logger.debug(f"[ACP MCP] 已摘除 {removed} 个未用协议入口,能力协商只声明 tools")
    except Exception as exc:
        logger.warning(f"[ACP MCP] 摘除未用协议入口失败,继续启动 ({type(exc).__name__}: {exc})")


def _log_tool_call(name: str, args: str, outcome: str) -> None:
    """反向通道每次被调用留一行痕迹。

    “模型说它拿不到图”与“工具压根没被调用”是两种完全不同的故障,此前 bot 日志
    对二者都是静默的,无从区分。参数只记形状(id / 计数 / 长度),不记消息正文。

    只在调用返回后记一行:参数校验失败由 fastmcp 日志重定向单独报,工具体抛异常由
    FastMCP 自己的 "Error calling tool" 覆盖,两处合起来不留空白。
    """
    logger.info(f"[ACP MCP] tool={name} {args} -> {outcome}")


def _clip(text: str | None, limit: int = 80) -> str:
    """错误文案可能很长(越权那段是给调用方看的完整说明),日志里只留开头。"""
    if not text:
        return ""
    return text if len(text) <= limit else text[:limit] + "…"


def _summarize_image_result(blocks: list) -> str:
    """图片工具的诊断价值全在 `available` / `reason` 上。

    “没拿到图”有四种成因(未入库 / 字节缺失 / 单图超限 / 总量超限),它们的处置
    完全不同 —— 只报一个总数等于没报。
    """
    images = sum(1 for b in blocks if type(b).__name__ == "ImageContent")
    try:
        header = json.loads(blocks[0].text)
        results = header["results"]
    except Exception:
        return f"blocks={len(blocks)} images={images}"
    missing = [
        f"m:{r.get('message_id')}#{r.get('image_idx')}={r.get('reason')}" for r in results if not r.get("available")
    ]
    return f"images={images}" + (f" unavailable=[{', '.join(missing)}]" if missing else "")


def _resolve_registered_bot(bot_registry: BotRegistry, *, adapter: str, group_id: str | None, user_id: str | None):
    """按消息所属群或私聊选择当时在线的 bot，避免多连接时串用。"""
    scope = "group" if group_id else "private"
    scope_id = group_id or user_id
    if not scope_id:
        raise LookupError("file bot route missing scope id")
    entry = bot_registry.get(adapter, scope, scope_id)
    if entry is None:
        raise LookupError("file bot route unavailable")
    return get_bot(entry.bot_self_id)


#: AGY 侧 MCP 自动放行的工具名白名单来自 ``core.mcp_tools``（模块顶部已导入），
#: 只对「来源 server 名精确匹配 + 工具名在白名单内」成立：绝不按裸 ``mcp_`` 前缀
#: 放行第三方 MCP 工具。


def build_mcp_app(
    *,
    message_buffer: MessageBuffer,
    active_sessions: ActiveSessionManager,
    bot_registry: BotRegistry,
    message_store: MessageStore,
    image_cache: ImageCache,
    running_sources: Any = None,
) -> Any:
    """构造 FastMCP 实例并返回 http_app(),由调用者交给 uvicorn。

    fastmcp 3.x: `http_app()` 替代旧版 `streamable_http_app()`。
    返回 Starlette ASGI app,我们在外面再包一层 Bearer 鉴权中间件。
    """
    mcp = FastMCP("nonebot-bridge")
    file_config = load_file_config()
    file_cache = FileCache(
        cache_dir=default_file_cache_dir(), quota_bytes=file_config.cache_quota_bytes
    )
    file_downloader = FileDownloader(
        cache=file_cache,
        timeout_s=file_config.timeout_s,
        max_attempts=file_config.max_attempts,
        max_size_bytes=file_config.max_file_size_bytes,
        concurrency=file_config.max_concurrent_downloads,
        config_loader=load_file_config,
    )

    _suppress_unused_protocol_handlers(mcp)

    # 注:工具签名都是扁平参数(非 Pydantic model 包装)。FastMCP 单 model 入参
    # 会把 schema 暴露成 {properties: {input: {...}}},逼客户端 wrap 一层 input,
    # 调用方传扁平参数会撞上"Missing required argument 'input'"+"Unexpected
    # keyword argument 'adapter/group_id/...'"的混淆错误。扁平签名让 schema 直接
    # 是 {adapter, group_id, ...},LLM 自然写法和 curl 默认形态都对得上。
    # Input 模型保留:它是 impl 层契约 + 单元测试入口。

    @mcp.tool()
    async def push_message(
        adapter: str,
        text: str,
        group_id: str | None = None,
        user_id: str | None = None,
        image_urls: list[str] | None = None,
        reply_to: str | None = None,
        task_id: str | None = None,
    ) -> PushMessageResult:
        """Send a message to a group or a private user via nonebot (ready-made text, no LLM turn).

        Boundaries — read before calling:
          - group pushes: an active reactive session for (adapter, group_id) is required,
            plus a BotRegistry route. Unchanged legacy behavior.
          - private pushes: no session/window requirement; the target must be listed in
            private_allow (user_lists.yaml; falls back to the admin set when absent).
            Rate-limited per target using a per-target token bucket.
          - group_id and user_id are mutually exclusive — give exactly one.
          - task_id is optional and only correlates the send log.
          - reply_to optionally quotes a message by its plugin m:id (for example m:123).
            Mention people inline with `@QQ号` (ASCII digits) — it becomes an At segment
            at that exact position; nicknames, `@all` and other CQ codes stay literal
            text. Poking is a separate action: call poke_user, never write a poke marker
            in the text.
        """
        inp = PushMessageInput(
            adapter=adapter,
            group_id=group_id,
            user_id=user_id,
            text=text,
            image_urls=image_urls or [],
            reply_to=reply_to,
            task_id=task_id,
        )
        result = await push_message_impl(
            inp,
            active_sessions=active_sessions,
            bot_registry=bot_registry,
            message_buffer=message_buffer,
            scope=caller_scope_from_request(),
        )
        _log_tool_call(
            "push_message",
            f"adapter={adapter} group={group_id} user={user_id} text_len={len(text)} imgs={len(image_urls or [])}",
            f"ok={result.ok}"
            + (f" error={_clip(result.error)!r}" if result.error else "")
            + (f" skipped_imgs={len(result.skipped_images)}" if result.skipped_images else ""),
        )
        return result

    @mcp.tool()
    async def send_file(
        adapter: str,
        file_paths: list[str],
        group_id: str | None = None,
        user_id: str | None = None,
    ) -> SendFileResult:
        """Deliver local non-image files to a group or private chat via the platform's native file upload.

        Use this when the user asks you to send a file you generated or found on this
        host (zip / txt / md / json / pdf / exe, ...). It reuses the same native upload
        channel as a `MEDIA:<absolute path>` tag in the reply text, but works both
        in-turn and out-of-turn.

        Boundaries — read before calling:
          - Non-image files only. Images are image messages: put a `MEDIA:<absolute
            path>` tag in your reply text instead (or pass http(s)/data: URLs to
            push_message.image_urls). Image paths here are rejected, never uploaded.
          - Every path must be absolute and inside the bridge's allowlisted roots (the
            plugin scratch directory or media_config.yaml media_allow_dirs). A rejected
            path reports the allowed roots; do not claim delivery without a success item.
          - Give exactly one target: group_id (needs an active reactive session and a
            known route) or user_id (private proactive allowlist). Same guards as
            push_message.
          - Each file is uploaded separately; `ok` is true only when every requested file
            was accepted by the platform upload API. An upload has no chat message id, so
            success means the upload API accepted it; a failure is reported per file.
        """
        inp = SendFileInput(
            adapter=adapter,
            group_id=group_id,
            user_id=user_id,
            file_paths=file_paths,
        )
        result = await send_file_impl(
            inp,
            active_sessions=active_sessions,
            bot_registry=bot_registry,
            scope=caller_scope_from_request(),
        )
        _log_tool_call(
            "send_file",
            f"adapter={adapter} group={group_id} user={user_id} files={len(file_paths)}",
            f"ok={result.ok} sent={result.sent} failed={result.failed}"
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def recall_message(
        adapter: str,
        message_id: str,
        group_id: str | None = None,
        user_id: str | None = None,
    ) -> RecallMessageResult:
        """Withdraw one message previously sent by this bot.

        Use only when the user explicitly requests a recall and a unique target has
        been identified by its reply or described content. Resolve that target to
        its logical m:id first; this tool does not search messages, guess, or
        default to the latest. message_id must be m:<positive integer>.
        Exactly one of group_id (group chat) or user_id (private chat) is required.
        Only the current bot's own message in that same chat can be recalled.
        Missing platform receipts, platform time/permission refusals, and
        unconfirmed network outcomes are reported without automatic retry.
        """
        inp = RecallMessageInput(
            adapter=adapter,
            message_id=message_id,
            group_id=group_id,
            user_id=user_id,
        )
        result = await recall_message_impl(
            inp,
            active_sessions=active_sessions,
            bot_registry=bot_registry,
            message_buffer=message_buffer,
            scope=caller_scope_from_request(),
        )
        _log_tool_call(
            "recall_message",
            f"adapter={adapter} group={group_id} user={user_id} message={message_id}",
            f"ok={result.ok}"
            + (f" kind={result.error_kind}" if result.error_kind else "")
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def poke_user(
        adapter: str,
        user_id: str,
        group_id: str | None = None,
    ) -> PokeUserResult:
        """Poke one user via the active adapter (OneBot ``send_poke`` or Milky nudge) — a standalone action, never chat text.

        Poking is only available through this tool: never put a poke marker in a
        reply body, and never mix a poke with a message. Give the QQ id of the person
        to poke; pass group_id for a group chat and omit it for the private chat with
        that same person. Poking the bot itself is refused. The result reports the
        platform receipt (retcode when available); platform refusals and unconfirmed
        network outcomes are reported without automatic retry.
        """
        inp = PokeUserInput(adapter=adapter, user_id=user_id, group_id=group_id)
        result = await poke_user_impl(
            inp,
            active_sessions=active_sessions,
            bot_registry=bot_registry,
            scope=caller_scope_from_request(),
        )
        _log_tool_call(
            "poke_user",
            f"adapter={adapter} group={group_id} user={user_id}",
            f"ok={result.ok}"
            + (f" kind={result.error_kind}" if result.error_kind else "")
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def list_active_sessions(
        adapter: str | None = None,
    ) -> ListActiveSessionsResult:
        """List active reactive sessions."""
        inp = ListActiveSessionsInput(adapter=adapter)
        result = await list_active_sessions_impl(
            inp, active_sessions=active_sessions, scope=caller_scope_from_request()
        )
        _log_tool_call("list_active_sessions", f"adapter={adapter}", f"sessions={len(result.sessions)}")
        return result

    @mcp.tool()
    async def get_recent_messages(
        adapter: str,
        group_id: str | None = None,
        user_id: str | None = None,
        limit: int = 20,
        before_ts: int | None = None,
        message_ids: list[int] | None = None,
    ) -> GetRecentMessagesResult:
        """Fetch recent messages from a group buffer or a private-chat buffer.

        Group chat: pass group_id only. Private chat: pass user_id only (the owner of
        that private conversation) and omit group_id. Exactly one of group_id / user_id
        must be given. Private reads require an identifiable caller. Use sparingly.

        To re-read specific messages by their plugin id (`m:<id>`), pass
        `message_ids` (1..20): the reply then carries exactly those messages (deduped,
        in time order) and `limit`/`before_ts` are ignored. Ids that do not belong to
        this chat are silently dropped — still exactly one of group_id / user_id.
        """
        inp = GetRecentMessagesInput(
            adapter=adapter,
            group_id=group_id,
            user_id=user_id,
            limit=limit,
            before_ts=before_ts,
            message_ids=message_ids,
        )
        result = await get_recent_messages_impl(inp, message_buffer=message_buffer, scope=caller_scope_from_request())
        _log_tool_call(
            "get_recent_messages",
            f"adapter={adapter} group={group_id} user={user_id} limit={limit}"
            + (f" ids={message_ids}" if message_ids else ""),
            f"messages={len(result.messages)}" + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def get_message_images(
        message_ids: list[int],
        adapter: str,
        idx: list[int] | None = None,
        group_id: str | None = None,
    ) -> list:
        """Fetch image/sticker bytes for specific message ids (max 4 ids per call).

        Returns a content[] array combining a JSON header (per-image metadata,
        including kind='image'|'sticker') with TextContent markers + ImageContent
        blocks for each available image. Stickers (QQ 收藏表情) are recalled the
        same way; their marker reads "[sticker for m:<id> idx=N]".
        Use after get_recent_messages identifies which message_id the user
        is referring to (e.g. '上图' → most recent msg with image_count > 0,
        '表情包' → sticker_count > 0).
        Required adapter: the adapter of the current chat (same value you pass to
        get_recent_messages; see <session_context>). It must match the stored owner
        of each message id, otherwise that id is reported as not_found.
        Optional idx: only fetch those per-message image indexes (applies to all
        message_ids; numbers come from the media manifest like `(图#0 #1)`).
        Omit to fetch every image of the given messages.
        Optional group_id: consistency check against the stored group of each
        message id. When given it must match; private ids have no group, so omit it
        for them. A mismatch is reported as not_found.
        """
        inp = GetMessageImagesInput(
            message_ids=message_ids,
            idx=idx,
            adapter=adapter,
            group_id=group_id,
        )
        blocks = await get_message_images_impl(
            inp, store=message_store, cache=image_cache, scope=caller_scope_from_request()
        )
        _log_tool_call(
            "get_message_images",
            f"ids={message_ids} adapter={adapter} group={group_id}",
            _summarize_image_result(blocks),
        )
        return blocks

    async def search_sticker_library(
        query: str = "",
        limit: int = 20,
    ) -> StickerSearchResult:
        """Search the local sticker library and return a small CSV page.

        query matches stable id, kind and note case-insensitively. Leave it empty
        to browse. limit is clamped to 1..50. Preview a candidate with
        preview_sticker before sending if its content is uncertain.
        """
        result = search_sticker_library_impl(
            query, limit, library=default_sticker_library()
        )
        _log_tool_call(
            "search_sticker_library",
            f"query_len={len(query)} limit={limit}",
            f"ok={result.ok} count={result.count} total={result.total}",
        )
        return result

    async def preview_sticker(sticker_id: str) -> list:
        """Preview one local library sticker by its stable id.

        Uses the same ImageContent and animated-frame extraction path as message
        image recall. The preview may be compressed; sending always uses the
        original library file.
        """
        blocks = await preview_sticker_impl(
            sticker_id,
            library=default_sticker_library(),
            cfg=load_media_config(),
        )
        _log_tool_call(
            "preview_sticker",
            f"id={sticker_id}",
            f"blocks={len(blocks)}",
        )
        return blocks

    if sticker_feature_enabled():
        mcp.tool()(search_sticker_library)
        mcp.tool()(preview_sticker)

    @mcp.tool()
    async def get_message_files(refs: list[FileRef]) -> GetMessageFilesResult:
        """Download selected files from QQ messages on demand (max 4 refs).

        Each ref is {message_id, idx}, copied from a [文件 m:<id>#f<idx>:...] tag.
        Returns local paths, actual sizes and SHA-256 hashes; file bytes are not
        downloaded until this tool is called. Out-of-scope ids are indistinguishable
        from missing ids.
        """
        inp = GetMessageFilesInput(refs=refs)
        result = await get_message_files_impl(
            inp,
            store=message_store,
            cache=file_cache,
            downloader=file_downloader,
            bot_resolver=lambda adapter, group_id, user_id: _resolve_registered_bot(
                bot_registry, adapter=adapter, group_id=group_id, user_id=user_id
            ),
            milky_bot_resolver=get_bot,
            scope=caller_scope_from_request(),
        )
        available = sum(1 for item in result.results if item.available)
        _log_tool_call(
            "get_message_files",
            f"refs={len(refs)}",
            f"available={available} failed={len(result.results) - available}",
        )
        return result

    @mcp.tool()
    async def browse_group_files(
        adapter: str,
        group_id: str,
        folder_id: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> BrowseGroupFilesResult:
        """Browse the QQ group file library without downloading file bytes.

        Omit folder_id for the root. The result includes total file count, folders,
        file names, sizes, upload times and file_id values for download_group_file.
        Use offset/limit to page through folders followed by files.
        """
        inp = BrowseGroupFilesInput(
            adapter=adapter,
            group_id=group_id,
            folder_id=folder_id,
            offset=offset,
            limit=limit,
        )
        scope = caller_scope_from_request()
        refusal = scope_refusal(adapter, group_id, scope)
        if refusal is not None:
            return BrowseGroupFilesResult(ok=False, error=refusal)
        try:
            bot = _resolve_registered_bot(
                bot_registry, adapter=adapter, group_id=group_id, user_id=None
            )
        except Exception:
            result = BrowseGroupFilesResult(ok=False, error="Bot route unavailable")
        else:
            result = await browse_group_files_impl(inp, bot=bot, scope=scope)
        _log_tool_call(
            "browse_group_files",
            f"adapter={adapter} group={group_id} folder={folder_id} offset={offset} limit={limit}",
            f"ok={result.ok} folders={len(result.folders)} files={len(result.files)}"
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def download_group_file(
        adapter: str,
        group_id: str,
        file_id: str,
        file_name: str = "group_file.bin",
        expected_size: int = 0,
        busid: int | None = None,
    ) -> DownloadGroupFileResult:
        """Download one selected QQ group-library file by file_id.

        Use browse_group_files first and copy file_id, file_name and file_size from
        the chosen entry. Only the selected file is downloaded. Returns its local
        path, actual size and SHA-256 hash. Pass busid only if the listing returned it.
        """
        inp = DownloadGroupFileInput(
            adapter=adapter,
            group_id=group_id,
            file_id=file_id,
            file_name=file_name,
            expected_size=expected_size,
            busid=busid,
        )
        scope = caller_scope_from_request()
        refusal = scope_refusal(adapter, group_id, scope)
        if refusal is not None:
            return DownloadGroupFileResult(ok=False, error=refusal)
        try:
            bot = _resolve_registered_bot(
                bot_registry, adapter=adapter, group_id=group_id, user_id=None
            )
        except Exception:
            result = DownloadGroupFileResult(ok=False, error="Bot route unavailable")
        else:
            result = await download_group_file_impl(
                inp, bot=bot, scope=scope, downloader=file_downloader
            )
        _log_tool_call(
            "download_group_file",
            f"adapter={adapter} group={group_id} file_id_len={len(file_id)}",
            f"ok={result.ok} size={result.size}"
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def submit_control(
        adapter: str,
        reply_to: str | None = None,
        should_exit_active: bool | None = None,
        pin_anchor: bool | None = None,
        release_anchor: str | None = None,
        answer_anchor: str | None = None,
        anchor_merge: str | None = None,
        not_final: bool | None = None,
        group_id: str | None = None,
        user_id: str | None = None,
    ) -> SubmitControlResult:
        """Register ONE control for the NEXT reply text of this attached ACP chat.

        Ordinary replies need no control call at all: just write the reply text and the
        defaults apply. Call this only when you actually need one of these:
          - reply_to: quote a message by its plugin m:id (only "m:<positive int>" is accepted);
            use it only when the reply must point at that message
          - should_exit_active: true = leave the active window once your reply is sent
          - pin_anchor: commission judgement turns only; true pins the current request
          - release_anchor / answer_anchor: commissioner user_id or "all" (unpin / mark answered)
          - anchor_merge: starter user_id of a pinned task this message belongs to

        not_final=true marks the NEXT reply text as a receipt rather than the final
        result. After the receipt is sent NB can schedule a follow-up within its relay limit.
        Omit for ordinary replies.

        The four anchor fields above only work when task anchors are enabled
        (chat_config.yaml task_anchor_enabled, default true). When that switch is off they are
        rejected, never applied: the result reports them in ignored_fields, and a call that
        carries only anchor fields returns ok=false. reply_to / should_exit_active stay usable.

        One call returns one control receipt for the current execution. Several fields passed
        together travel as one control, consumed by the next reply text. Call it again only
        to control further replies. For distinct reply sections, begin and end each one with
        a line containing only §. This tool never sends a message,
        never leaves the window and never pins by itself — the reply text still does the
        sending and the existing post-send step still applies the controls. Exactly one of
        group_id / user_id must be given.
        """
        inp = SubmitControlInput(
            adapter=adapter,
            user_id=user_id,
            group_id=group_id,
            reply_to=reply_to,
            should_exit_active=should_exit_active,
            pin_anchor=pin_anchor,
            release_anchor=release_anchor,
            answer_anchor=answer_anchor,
            anchor_merge=anchor_merge,
            not_final=not_final,
        )
        result = submit_control_impl(
            inp,
            scope=caller_scope_from_request(),
            interface=f"acp-{acp_backend(plugin_config)}",
        )
        _log_tool_call(
            "submit_control",
            f"adapter={adapter} group={group_id} user={user_id} fields={','.join(result.fields)}",
            f"ok={result.ok} registered={result.registered} pending={result.pending}"
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    @mcp.tool()
    async def get_background_tasks(
        adapter: str,
        group_id: str | None = None,
        user_id: str | None = None,
    ) -> GetBackgroundTasksResult:
        """Read live background work for this conversation.

        - `running`: background work actually running now, aggregated from real
          registries (Kanban tasks with status=running; background delegations
          still registered). `running_sources` names the sources actually read;
          when it is empty, `running_unknown=true` and an empty `running` list
          does NOT prove that nothing is running.
        This tool is read-only. Exactly one of group_id / user_id must be given.
        """
        inp = GetBackgroundTasksInput(adapter=adapter, user_id=user_id, group_id=group_id)
        result = get_background_tasks_impl(
            inp,
            scope=caller_scope_from_request(),
            running_sources=running_sources,
        )
        _log_tool_call(
            "get_background_tasks",
            f"adapter={adapter} group={group_id} user={user_id}",
            f"ok={result.ok} running={result.running_count}"
            + (f" running_unknown={result.running_unknown}" if result.running_unknown else "")
            + (f" error={_clip(result.error)!r}" if result.error else ""),
        )
        return result

    http_app = mcp.http_app()

    # Bearer 中间件 — 在 ASGI 层裹一层。
    #
    # 这里**只做鉴权**(认不出 → 401),不做授权:调用方能操作哪些群由每个工具用
    # caller_scope_from_request() 逐请求解析。不要改成在这里把 scope 塞进 ContextVar ——
    # stateful streamable HTTP 的工具体跑在 session 创建时 spawn 的 server task 里,
    # ContextVar 会被钉死在建 session 那一次请求上(实测),后续换 token 的调用读到旧值。
    async def bearer_middleware(scope, receive, send):
        if scope["type"] != "http":
            return await http_app(scope, receive, send)
        headers = {k.decode(): v.decode() for k, v in scope.get("headers", [])}
        # Keep the original SDK principal for its own legacy transport DELETE only.
        terminating = scope['method'] == 'DELETE' and bool(headers.get('mcp-session-id'))
        caller = resolve_mcp_scope(headers.get("authorization"), setup=True, closing_transport=terminating)
        if caller is None:
            response = JSONResponse({"error": "token mismatch"}, status_code=401)
            return await response(scope, receive, send)
        if (credential := caller.acp) is not None:
            # Bind a legacy HTTP session through the MCP SDK's existing
            # credential ownership. Modern MCP has no HTTP session ID.
            principal = 'acp-session:' + sha256(credential.token.encode('ascii')).hexdigest()
            scope = {**scope, 'user': AuthenticatedUser(AccessToken(token='', client_id=principal, scopes=[]))}
        return await http_app(scope, receive, send)

    # 注:lifespan 通过上面 `scope["type"] != "http"` 分支自然 passthrough 到 http_app,
    # FastMCP 的启动钩子在 inner app 里被 uvicorn 直接以 lifespan scope 调到。
    # 不需要也不应在这里设置 .lifespan 属性——uvicorn 不读这个属性。
    return bearer_middleware
