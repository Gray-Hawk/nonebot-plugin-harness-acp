"""Fixed projection of the NB section prompt into ordered ACP text blocks.

These are construction boundaries, not categories inferred from rendered text.
"""
from ...config import section_reply_enabled
from .. import prompt_builder as _builder
from ..chat_config import gemini_strict_mode
from ..prompt_builder import (
    _FILE_TOOL_GUIDANCE, _build_group_profile_routing_note, _build_private_profile_routing_note,
    _private_protocol_block, _reactive_protocol_block, _render_session_context,
    _render_sticker_tool_guidance, render_message_context_head,
)
from ..prompt_protocol import STRICT_FILE_TOOL_GUIDANCE, STRICT_PASSIVE_PROTOCOL

BLOCK_ORDER = ('core', 'guidance')


def _blocks(core, guidance):
    if not section_reply_enabled():
        raise ValueError('ACP prompt projection requires the section reply contract')
    return [{'type': 'text', 'text': text} for _, text in
            zip(BLOCK_ORDER, (core, '\n\n'.join(guidance)), strict=True)]


def _tools():
    return ([_FILE_TOOL_GUIDANCE, _render_sticker_tool_guidance()] if _builder.sticker_feature_enabled()
            else [_FILE_TOOL_GUIDANCE])


def strict_passive():
    """Gemini 严格模式：单用户 passive 提示词（无会话头/身份/群档案/记忆路由）。

    与入站门禁共用 ``chat_config.gemini_strict_mode()`` 启动期快照；普通文件
    说明保留，群文件工具说明与表情库按现有开关裁剪。
    """
    guidance = [STRICT_FILE_TOOL_GUIDANCE]
    if _builder.sticker_feature_enabled():
        guidance.append(_render_sticker_tool_guidance())
    return _blocks(STRICT_PASSIVE_PROTOCOL, guidance)


def reactive(*, profile_block=None, group_profile_enabled=False, memory_root=None,
             adapter=None, group_id=None, self_id=None, self_nickname=None):
    core = _reactive_protocol_block()
    guidance = _tools()
    if adapter and self_id:
        guidance.append(_render_session_context(adapter=adapter, group_id=group_id,
                                                self_id=self_id, self_nickname=self_nickname))
    if profile_block and memory_root:
        guidance.append(_build_group_profile_routing_note(memory_root))
    elif group_profile_enabled and memory_root:
        guidance.append(_build_private_profile_routing_note(memory_root))
    if profile_block:
        guidance.append(profile_block)
    return _blocks(core, guidance)


def passive(*, adapter, is_private, user_id, group_id, private_decision=False,
            profile_block=None, group_profile_enabled=False, memory_root=None):
    if gemini_strict_mode():
        return strict_passive()
    core = render_message_context_head(adapter=adapter, is_private=is_private,
                                       user_id=user_id, group_id=group_id)
    if private_decision:
        core += '\n\n' + _private_protocol_block()
    guidance = [*_tools(), _render_session_context(adapter=adapter, group_id=group_id,
                                                   private_user_id=user_id if is_private else None)]
    if profile_block and memory_root:
        guidance.append(_build_group_profile_routing_note(memory_root))
    if profile_block:
        guidance.append(profile_block)
    elif group_profile_enabled and is_private and memory_root:
        guidance.append(_build_private_profile_routing_note(memory_root))
    return _blocks(core, guidance)
