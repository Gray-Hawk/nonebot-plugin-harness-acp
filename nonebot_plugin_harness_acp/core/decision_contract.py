"""NB message-reference validation and field names for feedback classification."""

import re
from typing import Any


ANCHOR_FIELD_NAMES: tuple[str, ...] = (
    'pin_anchor',
    'release_anchor',
    'answer_anchor',
    'anchor_merge',
)
ENVELOPE_FIELD_NAMES = (
    "should_reply", "reply_text", "reply_to", "should_exit_active",
    *ANCHOR_FIELD_NAMES, "not_final",
)


REPLY_TO_PATTERN = re.compile(r"m:([1-9][0-9]*)")


def parse_reply_to(value: Any) -> int | None:
    """信封 reply_to → 本会话消息库 id;不合法返回 None(按没给处理)。

    严格全串匹配,只认 `m:<正整数>`:
      - 裸数字 / int / bool:一律拒(分不清是 QQ message_id 还是 m 号,不给猜);
      - QQ message_id 形态(负数、超长串、带别的前缀):格式不符即拒;
      - 跨格式(`M:1`、`#1`、`reply:1`、`[m:1]`、`m:1:2`、`m: 1`、尾随空白、
        前导零):拒绝,不做 trim/补全。
    归属校验(号是否属于当前 adapter / 会话)由调用方查库,本函数只做形态。
    """
    if not isinstance(value, str):
        return None
    m = REPLY_TO_PATTERN.fullmatch(value)
    if m is None:
        return None
    return int(m.group(1))
