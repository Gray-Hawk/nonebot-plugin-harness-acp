"""Stage bounded inline ACP images into the native attachment admission seam."""
from base64 import b64decode
from binascii import Error
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import mkstemp

from .rpc import invalid

MIMES = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/gif': '.gif', 'image/webp': '.webp'}
MAX_ENCODED_BYTES = 2_621_440


@contextmanager
def stage_images(blocks):
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_ingress_media import sniff_image_mime

    encoded_bytes = 0
    images = []
    for block in blocks:
        if (not isinstance(block, dict) or block.keys() != {'type', 'mimeType', 'data'}
                or block['type'] != 'image' or not isinstance(block['mimeType'], str)
                or block['mimeType'] not in MIMES or not isinstance(block['data'], str)):
            raise invalid('unsupported_prompt_content', field='prompt')
        data, mime = block['data'], block['mimeType']
        encoded_bytes += len(data)
        if encoded_bytes > MAX_ENCODED_BYTES:
            raise invalid('prompt_images_too_large', field='prompt')
        try:
            content = b64decode(data, validate=True)
        except (Error, ValueError):
            raise invalid('invalid_prompt_image', field='prompt') from None
        if sniff_image_mime(content) != mime:
            raise invalid('invalid_prompt_image', field='prompt')
        images.append((mime, content))
    attachments = []
    directory = get_image_cache_dir().resolve()
    try:
        for mime, content in images:
            fd, path = mkstemp(prefix='acp-stage-', suffix=MIMES[mime], dir=directory)
            attachments.append({'path': path, 'mime': mime})
            with os.fdopen(fd, 'wb') as file:
                file.write(content)
        yield attachments
    finally:
        for item in attachments:
            Path(item['path']).unlink(missing_ok=True)
