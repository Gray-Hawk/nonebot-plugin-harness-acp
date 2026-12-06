"""Render the stable Message Context header projected into ACP prompts."""

from __future__ import annotations


def render_message_context_head(
    *, adapter: str, is_private: bool, user_id: str, group_id: str | None
) -> str:
    """渲染 `Message Context:` 头(与历史拼装逐字节一致)。

    - Platform 行:adapter 为空回落 'unknown';
    - Chat Type:Private / Group;
    - User ID 仅非空时输出;Group ID 仅群聊且非空时输出。
    """
    ctx_lines = [f"Platform: {adapter or 'unknown'}"]
    ctx_lines.append("Chat Type: " + ("Private" if is_private else "Group"))
    if user_id:
        ctx_lines.append(f"User ID: {user_id}")
    if not is_private and group_id:
        ctx_lines.append(f"Group ID: {group_id}")
    return "Message Context:\n" + "\n".join(ctx_lines)
