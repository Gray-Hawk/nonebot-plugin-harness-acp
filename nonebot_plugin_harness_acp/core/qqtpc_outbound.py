"""Native QQTPC actions through the public adapter APIs."""
from __future__ import annotations

import base64
from pathlib import Path
import re

from ..adapter_norm import normalize_adapter_name


def _scope(target):
    scope, id_key = ('private', 'user_id') if target.private else ('group', 'group_id')
    return scope, {id_key: int(target.id)}


async def upload_local_file(bot, *, adapter_name, target, path: Path) -> None:
    """Upload a validated path. The upload receipt is not a message ID."""
    scope, params = _scope(target)
    api = f'upload_{scope}_file'
    if normalize_adapter_name(adapter_name or '') == 'milky':
        await getattr(bot, api)(**params, path=str(path), file_name=path.name)
    else:
        await bot.call_api(api, **params, file=str(path), name=path.name)


async def bot_display_name(bot) -> str | None:
    info = await bot.call_api('get_login_info')
    raw = info.get('nickname') if isinstance(info, dict) else getattr(info, 'nickname', None)
    return (raw.strip() or None) if isinstance(raw, str) else None


def format_reply_id(raw: str | int, *, require_integer: bool) -> str | None:
    text = str(raw).strip()
    if require_integer and re.fullmatch(r'-?[0-9]+', text) is None:
        return None
    return text or None


async def sticker_receipt(bot, *, adapter_name, target, raw: bytes):
    """Send original image bytes once, preserving a successful no-ID ack."""
    tag = normalize_adapter_name(adapter_name or '')
    encoded = base64.b64encode(raw).decode('ascii')
    scope, params = _scope(target)
    if tag == 'milky':
        from nonebot.adapters.milky import MessageSegment

        api = f'send_{scope}_message'
        image = MessageSegment.image(base64=encoded, summary='[表情包]', sub_type='sticker')
        return await getattr(bot, api)(**params, message=image)
    if tag == 'onebotv11':
        image = {'type': 'image', 'data': {'file': 'base64://' + encoded, 'sub_type': 1}}
        return await bot.call_api(f'send_{scope}_msg', **params, message=[image])
    raise ValueError('unsupported sticker adapter')


async def react_to_group_message(bot, *, adapter_name, group_id, message_id, emoji_id) -> bool:
    """A group reaction succeeds only if neither RPC nor platform rejects it."""
    if group_id is None:
        return False
    if normalize_adapter_name(adapter_name or '') == 'milky':
        seq = str(message_id).strip()
        if re.fullmatch(r'[0-9]+', seq) is None:
            return False
        await bot.send_group_message_reaction(
            group_id=int(group_id), message_seq=int(seq), reaction=str(emoji_id),
            reaction_type='face', is_add=True,
        )
        return True  # The public SDK reports explicit rejection by raising.
    result = await bot.call_api('set_msg_emoji_like', message_id=message_id, emoji_id=emoji_id)
    return result is None or (
        isinstance(result, dict) and result.get('result') in (None, 0, '0')
        and not isinstance(result.get('result'), bool) and result.get('errMsg') in (None, '')
    )
