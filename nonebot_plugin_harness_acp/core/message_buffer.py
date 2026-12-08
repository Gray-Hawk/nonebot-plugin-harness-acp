"""消息缓冲外观层。

外部调用方 (handlers / prompt_builder / mcp tools) 仍然只看到 `MessageBuffer`
这一类型,语义跟之前一致 (append / get_recent / counts_by_scope + 私聊桶隔离)。
内部转调:
- `MessageStore` (持久化 + autoincrement msg_id)
- `ImageFetcher` (异步把消息里的 image_urls 抓回 ImageCache)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .message_origin import MessageOrigin, MessageSource

if TYPE_CHECKING:
    from .storage.image_fetcher import ImageFetcher
    from .storage.message_store import MessageStore


@dataclass
class BufferedMessage:
    ts: int
    adapter: str
    group_id: str | None  # None = 私聊
    user_id: str
    nickname: str
    content: str
    origin: MessageOrigin
    """文本来源的唯一事实。构造时必传；不得由昵称、路由 id 或 m:id 反推。"""
    image_urls: list[str] = field(default_factory=list)
    sticker_urls: list[str] = field(default_factory=list)
    """QQ 收藏/自定义表情 (Image.sticker=True) 的 URL。与普通图片分开存,
    message_images 表里以 kind='sticker' 区分,idx 接在 image_urls 之后连续编号。"""
    quote_image_urls: list[str] = field(default_factory=list)
    """被本条消息引用的消息里的图片 URL(kind='quote')。idx 续排在 sticker 之后。
    入库即走 ImageFetcher 落字节,与普通图同语义(可召回、可内联)。"""
    quote_sticker_urls: list[str] = field(default_factory=list)
    """被本条消息引用的消息里的 QQ 大表情(Image.sticker=True) URL(kind='quote_sticker')。
    idx 续排在引用图之后、转发图之前。只注册发号(呈递 `(引用表情#k)`),不内联;
    要字节时按 m:id#idx 走 get_message_images。纯表情引用靠它才不会退化成空前缀。"""
    forward_image_urls: list[str] = field(default_factory=list)
    """本条合并转发展开(第一层)内节点的图片 URL(kind='forward_image')。idx 接在
    引用图与引用表情之后连续编号。只注册发号、按需拉图,恒不内联。"""
    reply_to_ts: int | None = None
    reply_to_msg_id: int | None = None
    """本条 reply/quote 的被引消息在本会话里的插件 m:id（查不到就是 None）。

    入站时用平台 ``qq_message_id`` 在同一会话范围内反查本地库得到，是渲染期
    判断“被引消息是否仍在未压缩活跃上下文”的唯一入参；查不到（跨群/跨私聊、
    老库无映射、平台没给引用号）一律 None，绝不猜。"""
    quote_prefix_len: int | None = None
    """``content`` 开头由 ``_compose_quote_prefix`` 生成的引用前缀的具体长度。

    前缀只由入库侧那一个拼装点产生；渲染期按这个精确边界替换，不做正则瞎删，
    用户自己手打的 `(引用 …)` 文本不在前缀里，永远不受影响。无引用前缀时 None。"""
    at_user_ids: tuple[str, ...] = ()
    """本条消息里**结构化 At 段**指向的账号(按事件顺序去重;不含 @全体)。

    唯一来源是平台事件的 At 段(含 OneBot v11 被 _check_at_me 剥走后从
    original_message 补回的那一个),不是正文里手打的 `@数字`,也不是引用块里
    转述的历史 @。渲染层据此判断“这条真的 @ 了我”;正文中的 @ 文本与引用块
    都不参与。老库行/合成消息为空元组 = 未知,不猜。"""
    is_bot: bool = False
    """平台 bot 账号身份轴，与文本来源正交；现有存储与权限逻辑继续使用本字段。"""
    id: int | None = None
    """DB 主键。perception 构造时为 None,MessageStore.append 写入后回填。
    handlers 不应直接读写;由 MessageStore.append 管控。模型可见的 m:id 就是它。"""
    qq_message_id: str | None = None
    """平台(OneBot/NapCat)真实 message_id,与 m:id 同一行(见 messages 表同名列)。

    perception 从 event.message_id 捕获;合成消息、无 ID 场景、老库历史行一律 None
    (NULL = 平台 id 未知,绝不猜)。模型寻址仍只用 m:id;本字段是回平台侧
    (回执/取文件/取消息)的映射出口,查法见 MessageStore.get_qq_message_id。"""
    private_owner_id: str | None = None
    """私聊会话归属；群聊恒 None。user_id 始终表示真实发送者，不能兼任会话键：
    私聊 bot 行的发送者是 bot，归属则是对端用户。普通私聊入站缺省时由存储层
    回填为 user_id；归属未知的老 bot 行保持 None，查询失败即闭，避免跨私聊串号。"""
    forward_content: str | None = None
    """合并转发的完整展开块(<forwarded_messages>…</forwarded_messages>)。
    content 里只存单行 preview;全文走 message_forwards 附表,由
    MessageStore.append 写入、get_recent 水合。无折叠消息时恒为 None。"""
    file_entries: list[dict] = field(default_factory=list)
    """本消息附带的文件元数据(QQ 群文件/私聊文件)。每条 dict 键:
    file_id:str、name:str、size:int、url:str|None、qq_message_id:str|None。
    idx 由列表顺序隐式决定,独立文件编号,不与图片共享。文件不自动下载,
    文件正文不自动进 prompt——perception 拿到真实 db id 后按需回填带
    m:id#fN 的 content(见 MessageStore.update_content)。"""
    delivery_generation: int | None = None
    """消息入场时的 SessionManager 交付代际；仅随实时 turn/排队载体传播，不入库。
    clear 后旧代迟提交由交付代际栅栏拒绝；None 保留旧调用与合成消息兼容。"""
    source_event_id: str | None = None
    """可选来源关联号；普通真人消息不设置。"""
    relay_parent: str | None = None
    """只在内存中传递的父投递回执，不入库。"""


    def __post_init__(self) -> None:
        if not isinstance(self.origin, MessageOrigin):
            raise TypeError("origin 必须是 MessageOrigin")
        if self.id is not None and not self.origin.allows_store:
            # 真人原文回投是唯一例外:它不重复入库(allows_store=False),回投的却是
            # 库里那一行,原始 m:id 是既有寻址事实(取图/引用/对账),不是新造 ID。
            if self.origin.source is not MessageSource.HUMAN_REPLAY:
                raise ValueError("不可入库来源不得持有可寻址消息 ID")
        if self.origin.id_required_none and (self.id is not None or self.qq_message_id is not None):
            raise ValueError("合成或混合聚合消息不得持有可寻址消息 ID")


# --- 媒体枚举序不变量(焊死) ---
# 一条消息的 message_images idx 连续编号 = 普通图 → 表情包 → 引用图 → 引用表情 → 转发图。
# 写入侧(MessageStore.append 的 idx、MessageBuffer.append 给 fetcher 的 start_index)
# 与渲染侧(历史行清单、parts 标签、转发块计数)共用同一序列——即下方
# iter_message_media 的迭代顺序(原 MEDIA_KINDS 常量零引用已删);
# 禁止各处各自拼序。

# kind → 中文种类词。compact 是历史行清单里的简称("图"/"表情"/"引用"/"引用表情"/"转发"),
# full 是 parts 全称标签里的写法("图"/"表情包"/"引用图"/"引用表情"/"转发图")。
_MEDIA_KIND_COMPACT = {
    "image": "图", "sticker": "表情", "quote": "引用",
    "quote_sticker": "引用表情", "forward_image": "转发",
}
_MEDIA_KIND_FULL = {
    "image": "图", "sticker": "表情包", "quote": "引用图",
    "quote_sticker": "引用表情", "forward_image": "转发图",
}


def iter_message_media(msg: "BufferedMessage") -> list[tuple[str, str]]:
    """按枚举序产出 (kind, url);下标即该媒体在 message_images 表的 idx。"""
    items: list[tuple[str, str]] = []
    for kind, urls in (
        ("image", msg.image_urls),
        ("sticker", msg.sticker_urls),
        ("quote", msg.quote_image_urls),
        ("quote_sticker", msg.quote_sticker_urls),
        ("forward_image", msg.forward_image_urls),
    ):
        for u in urls:
            items.append((kind, u))
    return items


def media_kind_word(kind: str, *, compact: bool = False) -> str:
    """kind → 中文种类词。compact=清单简称;否则全称标签写法。未知 kind 原样返回。"""
    table = _MEDIA_KIND_COMPACT if compact else _MEDIA_KIND_FULL
    return table.get(kind, kind)


def media_label(kind: str, message_id: int, idx: int, *, compact: bool = False) -> str:
    """媒体寻址标签。compact=历史行清单形态(`图#0`);否则 parts 全称形态(`[图 m:22371#0]`)。"""
    if compact:
        return f"{media_kind_word(kind, compact=True)}#{idx}"
    return f"[{media_kind_word(kind)} m:{message_id}#{idx}]"


def build_media_address_index(rows) -> dict[str, tuple[str, int, int]]:
    """行序列 → {url: (kind, message_id, idx)}。

    同一 url 重复出现(同图发两次)取最近一行——后者覆盖前者,标签指向更近的库行,
    这是本方案的取舍:清单按行渲染,同号指认以最近一次为准。id 缺失(未入库)的行跳过。
    """
    idx_map: dict[str, tuple[str, int, int]] = {}
    for m in rows:
        if m.id is None:
            continue
        for i, (kind, url) in enumerate(iter_message_media(m)):
            idx_map[url] = (kind, m.id, i)
    return idx_map


def render_compact_marks(items: Sequence[tuple[str, int]]) -> str:
    """``[(kind, idx)]`` → 紧凑号清单 ``图#0 #1 表情#2``（同种媒体只在首项给词）。

    行尾媒体清单与引用前缀里的被引媒体号共用这一份文法：号永远是
    ``message_images.idx``（该条消息自己的全局连续编号），跨工具调用不会错位。
    """
    parts: list[str] = []
    seen: set[str] = set()
    for kind, idx in items:
        if kind in seen:
            parts.append(f"#{idx}")
        else:
            parts.append(f"{media_kind_word(kind, compact=True)}#{idx}")
            seen.add(kind)
    return " ".join(parts)


def render_media_summary(msg: "BufferedMessage") -> str | None:
    """历史行尾紧凑媒体清单。idx 为全局连续编号,种类词只在同种媒体首次出现时给。

    例: `(图#0)` / `(图#0 #1 #2 表情#3)` / `(图#0 引用#2 转发#3)`。无媒体时返回 None。
    """
    items = iter_message_media(msg)
    if not items:
        return None
    return "(" + render_compact_marks([(kind, i) for i, (kind, _u) in enumerate(items)]) + ")"


class MessageBuffer:
    """对外 API 不变;实现转调 MessageStore + ImageFetcher。"""

    def __init__(self, *, store: MessageStore, fetcher: ImageFetcher) -> None:
        self._store = store
        self._fetcher = fetcher

    def append(self, msg: BufferedMessage) -> None:
        msg_id = self._store.append(msg)
        if msg_id is None:
            return
        # 枚举序不变量:own → sticker → quote → forward,连续 idx(与
        # MessageStore.append 的编号同一份定义)。用 start_index 把每段的
        # offset 告诉 fetcher,回填 sha 时 (msg_id, idx) 才能对上行。
        base = 0
        for urls in (
            msg.image_urls, msg.sticker_urls, msg.quote_image_urls,
            msg.quote_sticker_urls, msg.forward_image_urls,
        ):
            if urls:
                self._fetcher.submit(msg_id, list(urls), start_index=base)
            base += len(urls)

    def get_recent(
        self,
        adapter: str,
        group_id: str | None,
        limit: int,
        before_ts: int | None = None,
        owner_user_id: str | None = None,
    ) -> list[BufferedMessage]:
        return self._store.get_recent(
            adapter=adapter,
            group_id=group_id,
            limit=limit,
            before_ts=before_ts,
            owner_user_id=owner_user_id,
        )

    def get_by_ids(
        self,
        adapter: str,
        group_id: str | None,
        message_ids: list[int],
        *,
        owner_user_id: str | None = None,
    ) -> list[BufferedMessage]:
        """同会话内按 m:id 批量精准取回（旧→新）；越权／不存在静默缺席。"""
        return self._store.get_by_ids(
            adapter, group_id, message_ids, owner_user_id=owner_user_id
        )

    def quoted_media_facts(
        self,
        adapter: str,
        group_id: str | None,
        message_ids: list[int],
        *,
        owner_user_id: str | None = None,
    ) -> dict[int, str]:
        """同会话被引消息的紧凑媒体号（键存在 = 该 m:id 在库且在本会话内）。"""
        return self._store.quoted_media_facts(
            adapter, group_id, message_ids, owner_user_id=owner_user_id
        )

    def max_message_id(
        self,
        adapter: str,
        group_id: str | None,
        *,
        owner_user_id: str | None = None,
    ) -> int | None:
        """本会话最大 m:id（空库为 0，查询失败为 None）。"""
        return self._store.max_message_id(
            adapter, group_id, owner_user_id=owner_user_id
        )

    def local_id_for_qq_message_id(
        self,
        adapter: str,
        group_id: str | None,
        qq_message_id,
        *,
        owner_user_id: str | None = None,
    ) -> int | None:
        """平台 message_id → 本会话插件 m:id（入站引用绑定的唯一入口）。"""
        return self._store.local_id_for_qq_message_id(
            adapter, group_id, qq_message_id, owner_user_id=owner_user_id
        )

    def update_content(self, message_id: int, content: str) -> None:
        """回填指定消息的 content(perception 拿真实 db id 后对含文件消息补
        m:id#fN 标签)。只改 content 列,不动 ts/媒体行。"""
        self._store.update_content(message_id, content)

    def get_content(self, message_id: int) -> str | None:
        """m:id → 原始正文(门面透传;steer 恢复改投读原文用,查不到返回 None)。"""
        return self._store.get_content(message_id)

    def get_message_facts(self, message_id: int) -> dict | None:
        """m:id → 恢复呈递所需的原始身份事实(昵称/发送者/结构化 At)。

        门面透传 MessageStore.get_message_facts:恢复出的 fragment 按库里那一行
        水合,真实 @ 与原昵称不因经过 steer 通道而消失;查不到返回 None(不猜)。
        """
        return self._store.get_message_facts(message_id)

    def get_media_urls(self, message_id: int) -> dict[str, list[str]]:
        """m:id → 已入库的原始媒体清单(按枚举序分组),恢复呈递时恢复寻址用。

        只读既有 message_images 事实:媒体标签/取图入口仍指向库里那一行,
        不从渲染文本里反推。未入库的 id 返回空桶。
        """
        buckets: dict[str, list[str]] = {
            "image": [], "sticker": [], "quote": [], "quote_sticker": [], "forward_image": [],
        }
        try:
            meta = self._store.get_message_images_meta([int(message_id)])
        except Exception:
            return buckets
        for item in meta.get(int(message_id), []):
            kind = str(item.get("kind") or "image")
            url = item.get("url")
            if url:
                buckets.setdefault(kind, []).append(str(url))
        return buckets

    def get_qq_message_id(
        self,
        adapter: str,
        group_id: str | None,
        message_id: int,
        *,
        owner_user_id: str | None = None,
    ) -> str | None:
        """m:id → 平台真实 message_id(同步,查不到/旧 NULL/跨会话一律 None)。

        门面透传 MessageStore.get_qq_message_id:调用方(主线回执/取文件)只用这一层,
        不直接摸 store。私聊(group_id=None)必须给 owner_user_id。
        """
        return self._store.get_qq_message_id(
            adapter, group_id, message_id, owner_user_id=owner_user_id
        )

    def get_reply_target(
        self,
        adapter: str,
        group_id: str | None,
        message_id: int,
        *,
        owner_user_id: str | None = None,
    ) -> tuple[str, str] | None:
        """m:id → (平台 message_id, 真实发送者)，沿用同一会话隔离口径。"""
        return self._store.get_reply_target(
            adapter, group_id, message_id, owner_user_id=owner_user_id
        )

    def counts_by_scope(self) -> dict[tuple[str, str], int]:
        return self._store.counts_by_scope()
