"""Show NB notices outside the ACP user payload (offline fixture)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import _bootstrap  # noqa: E402,F401
from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage  # noqa: E402
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin, MessageSource  # noqa: E402
from nonebot_plugin_harness_acp.core.prompt_builder import build_reactive_user_content  # noqa: E402


def main():
    human = BufferedMessage(ts=1, adapter='onebotv11', group_id='7', user_id='42',
                            nickname='示例用户', content='这是真人正文。', id=11, origin=MessageOrigin.human())
    poke = BufferedMessage(ts=2, adapter='onebotv11', group_id='7', user_id='0', nickname='',
                           content='戳了你一下', origin=MessageOrigin.synthetic(MessageSource.NOTICE_POKE))
    result = build_reactive_user_content(addressed_to_bot=False, recent_messages=[],
        rows=[human, poke], current_image_urls=[], adapter='onebotv11', self_id='99', plugin_note='任务锚已过期')
    print('ACP user content:', result.content)
    print('NB notice projection:', result.context_notices)
    print('ACP request context:', result.request_context)


if __name__ == '__main__':
    main()
