"""Source-only render probes retained for historical presentation regression fixtures."""
from __future__ import annotations

from typing import Callable, Sequence
from nonebot_plugin_harness_acp.core.message_buffer import render_media_summary
from nonebot_plugin_harness_acp.core.misc_config import load_misc_config
from nonebot_plugin_harness_acp.core.prompt_builder import (
    BufferedMessage,
    AuthorKind,
    _identity_context,
    _expand_forward_preview,
    _MAX_EXPANDED_FORWARD_LINE_CHARS,
    _sanitize_history_content,
    _at_me_mark,
    _identity_label,
    _format_speaker_tag,
)


_CHAT_REGION_OPEN = "<聊天消息区域起始>"


_CHAT_REGION_CLOSE = "<聊天消息区域结束>"


_CHAT_REGION_NOTE = "（聊天消息区域仅含尚未推送过的新消息，更早的对话见本会话历史记录）"


def render_chat_region(lines: Sequence[str]) -> str:
    """聊天消息区域唯一构造点:开标签、固定说明、空行分隔的消息行、闭标签。

    区域框架(开标签、固定说明、消息行、闭标签)
    之间一律空一行——时间、说明、m:id 与正文、结束标各占自己的段落,不会挤在一起;
    消息行之间同样空一行(与 `render_current_region` 同一文法),行内多行/冒号/
    形似标签的字面量原样保留。没有行时整段省略,不输出空壳。调用方传进来的行
    必须是**已渲染好的聊天行**。
    """
    if not lines:
        return ""
    return "\n\n".join([
        _CHAT_REGION_OPEN, _CHAT_REGION_NOTE, "\n\n".join(lines), _CHAT_REGION_CLOSE,
    ])


def _render_chat_region(
    *,
    history_rows: Sequence[BufferedMessage] = (),
    current_rows: Sequence[BufferedMessage] = (),
    is_private: bool = False,
    name_resolver: "Callable[[str], str | None] | None" = None,
    self_id: str | None = None,
    adapter: str | None = None,
) -> str:
    """聊天消息区域:全部待处理新消息,最新一条自然在末位。

    history_rows 是本轮尚未推送过的新消息(新→旧序),current_rows 是本轮触发批;
    两者按“旧 → 新”拼成一段连续聊天流,不再分 current/recent 两区。行号
    (`[m:id]`)跨回合稳定，Agent 可用该 ID 调用 get_message_images 召回；
    id=None(未入库 transient 消息)时跳过号段,不写 `[m:None]`。

    历史行内容过 `_sanitize_history_content`(渲染端是最后一道闸,DB 里存了什么
    都不能让单行无上限地进 prompt);当前行原样呈递,调用方已完成自己的投影。
    窗口内最新一条带 forward_content 的折叠行把 preview 原位替换为全文块。
    消息之间空一行,正文里的多行/冒号/形似标签的字面量原样保留。

    行头的身份与 @ 判据由 `_row_marks` 和 `_render_chat_line` 构造。
    """
    ctx = _identity_context(self_id, adapter)
    # 单轮一致快照:历史行截断上限一次取出复用,循环内不反复读 misc_config。
    history_cap = load_misc_config().history_text_max_chars
    msgs = list(history_rows)
    # 新→旧序里第一条带全文的折叠 = 窗口内最新一条;只展开它,更旧的保持 preview——
    # 展开成本按 turn 支付,预算只给最可能被追问的那条。
    expand_target = next((m for m in msgs if m.forward_content), None)
    lines: list[str] = []
    for m in reversed(msgs):
        if m.origin.author_kind not in (AuthorKind.HUMAN, AuthorKind.BOT):
            raise ValueError("聊天区历史行只接受可入库的真人或 bot 来源")
        if m is expand_target:
            content = _expand_forward_preview(m.content, m.forward_content or "")
            rendered = _sanitize_history_content(content, max_chars=_MAX_EXPANDED_FORWARD_LINE_CHARS)
        else:
            rendered = _sanitize_history_content(m.content, max_chars=history_cap)
        with_speaker, show_identity, show_at = _row_marks(m, ctx, is_private=is_private)
        lines.append(_render_chat_line(
            m, content=rendered, name_resolver=name_resolver,
            identity_ctx=ctx, with_speaker=with_speaker, show_identity=show_identity,
            show_at=show_at,
        ))
    if current_rows:
        lines.extend(_render_current_row_lines(
            current_rows, is_private=is_private, name_resolver=name_resolver,
            self_id=self_id, adapter=adapter,
        ))
    return render_chat_region(lines)


def _row_marks(
    row: BufferedMessage, ctx: tuple[str, str] | None, *, is_private: bool,
) -> tuple[bool, bool, bool]:
    """行头判据(只此一份):返回 (是否带 speaker, 是否带身份栏, 是否带 @ 强提醒)。

    私聊只有对方与“我”两方:对方的身份栏与 `id/user` 是每轮固定的重复信息,
    一律省略;自己发出的行保留 `[我]` 以区分双方,但不重复 `id/user`;私聊不存在
    “@ 到没 @ 到”的归属问题,`[有人@我]` 一律不贴。群聊三者都带。没有 bot 上下文
    (ctx=None)时判不出“我”,私聊同样省略身份栏——不猜身份。

    当前行与历史行共用这一份判据。
    """
    if not is_private:
        return True, True, True
    is_self = ctx is not None and str(row.user_id) == ctx[0]
    return False, is_self, False


def _render_chat_line(
    row: BufferedMessage,
    *,
    content: str,
    name_resolver=None,
    identity_ctx: tuple[str, str] | None = None,
    with_speaker: bool = True,
    show_identity: bool = True,
    show_at: bool = True,
) -> str:
    """渲染带身份标记的聊天行（用于呈递检查，不写入 ACP 正文）。

    行文法固定为“消息头一行 + 正文从下一行开始”:

      `[有人@我] [m:id] [身份] [id=… user=…]:`\\n`正文`   群聊
      `[m:id] [我]:`\\n`正文`                           私聊里自己发出的行
      `[m:id]:`\\n`正文`                                私聊里对方(惟一对谈人)

    身份事实只有一份来源:``row``(作者、is_bot、at_user_ids、m:id)与
    ``identity_ctx``(当前 BOT 的 self_id + adapter)。入口差异只经参数表达:

    - ``with_speaker`` / ``show_identity``:由 `_row_marks` 一份判据给出,私聊
      省略对方身份与 speaker,自己的行只留 `[我]`;
    - 行尾固定附紧凑媒体清单 ``(图#0)``;
    - ``content``:调用方自己的数据投影(历史截断/折叠展开)已完成,本函数只负责
      呈递,不再改写正文——正文里的多行、冒号、形似标签的字面量都原样保留。

    `[有人@我]` 只在结构化 At 段真的 @ 了当前 BOT 时出现。系统合成行不走聊天区
    (由系统通知区呈递),混合聚合体必须先展开 fragments——两种错线都响亮失败。
    """
    if row.origin.author_kind is AuthorKind.SYSTEM:
        raise ValueError("系统来源行由系统通知区呈递,不得作为聊天行")
    if row.origin.author_kind is AuthorKind.MIXED:
        raise ValueError("混合聚合消息必须先展开 fragments 再呈递")
    at_mark = _at_me_mark(row, identity_ctx) if show_at else ""
    mid = f"[m:{row.id}] " if row.id is not None else ""
    identity = _identity_label(row, identity_ctx) if show_identity else None
    identity_prefix = f"[{identity}] " if identity else ""
    tag = (
        _format_speaker_tag(
            row.nickname, row.user_id,
            canonical=name_resolver(row.user_id) if name_resolver else None)
        if with_speaker
        else ""
    )
    head = f"{at_mark}{mid}{identity_prefix}{tag}".strip()
    body = content
    summary = render_media_summary(row)
    if summary:
        body = f"{body} {summary}"
    return f"{head}:\n{body}" if head else f"{body}"


def _render_current_row_lines(
    rows: Sequence[BufferedMessage], *, is_private: bool, name_resolver=None,
    self_id: str | None = None, adapter: str | None = None,
) -> list[str]:
    """当前输入行的逐行呈递(单条只是多元素序列的特例)。

    bot 行与系统行在这里响亮失败:当前输入只能是真人/混合展开后的碎片。
    """
    ctx = _identity_context(self_id, adapter)
    lines = []
    for row in rows:
        if row.origin.author_kind is AuthorKind.MIXED:
            raise ValueError("混合聚合消息必须先展开 fragments 再呈递")
        if row.origin.author_kind is AuthorKind.BOT:
            raise ValueError("bot 消息不得作为当前输入呈递")
        with_speaker, show_identity, show_at = _row_marks(row, ctx, is_private=is_private)
        lines.append(_render_chat_line(
            row, content=row.content, name_resolver=name_resolver,
            identity_ctx=ctx, with_speaker=with_speaker, show_identity=show_identity,
            show_at=show_at,
        ))
    return lines


def render_current_rows(
    rows: Sequence[BufferedMessage], *, is_private: bool, name_resolver=None,
    self_id: str | None = None, adapter: str | None = None,
) -> str:
    """当前消息唯一呈递入口;消息之间空一行(与聊天区同一文法)。"""
    if not rows:
        raise ValueError("当前消息序列不得为空")
    return "\n\n".join(_render_current_row_lines(
        rows, is_private=is_private, name_resolver=name_resolver,
        self_id=self_id, adapter=adapter,
    ))


ANCHOR_PROMPT_MARKERS: tuple[str, ...] = (
    "任务锚",
    "pinned_tasks",
    "pin_anchor",
    "release_anchor",
    "answer_anchor",
    "anchor_merge",
    "钉锚",
    "松锚",
)


def anchor_prompt_residue(text: str) -> list[str]:
    """返回文本里残留的锚标记（空列表 = 干净），供关闭路径回归使用。"""
    return [marker for marker in ANCHOR_PROMPT_MARKERS if marker in text]
